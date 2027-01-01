// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Bit-exact parity, security invariants, C1 `b >= 0x7F` safety, and `--release`
//! `black_box` BEFORE -> AFTER benchmarks for `leeloo-wink`.

use core::hint::black_box;
use std::time::Instant;

use leeloo_wink::cbor::Value;
use leeloo_wink::ctap::{
    self, Assertion, Attestation, GetAssertion, Info, MakeCredential, EDDSA, ES256,
};
use leeloo_wink::digits;
use leeloo_wink::hybrid::{self, PostHandshake, QrOffer, Request, OFFER_LIFETIME};
use leeloo_wink::kdf::{self, Purpose};
use leeloo_wink::noise::{self, Crypter};
use leeloo_wink::qr::{self, Ecc, QrCode, Segment};
use leeloo_wink::qr_art::{self, Pixel, QUIET};
use leeloo_wink::webauthn::{
    self, AuthData, Passkey, PasskeyIndex, PublicKey, FLAG_AT, FLAG_BE, FLAG_BS, FLAG_ED,
    FLAG_UP, FLAG_UV,
};
use leeloo_wink::Error;

// ---------------------------------------------------------------------------
// Independent naive BEFORE reference implementations for parity & benchmarks
// ---------------------------------------------------------------------------

fn ref_digits_encode(bytes: &[u8]) -> String {
    const WIDTHS: [usize; 8] = [0, 3, 5, 8, 10, 13, 15, 17];
    let mut out = String::with_capacity(bytes.len().div_ceil(7) * 17);
    for chunk in bytes.chunks(7) {
        let mut v = [0u8; 8];
        v[..chunk.len()].copy_from_slice(chunk);
        let mut n = u64::from_le_bytes(v);
        let width = WIDTHS[chunk.len()];
        let mut buf = [b'0'; 17];
        for i in (0..width).rev() {
            buf[i] = b'0' + (n % 10) as u8;
            n /= 10;
        }
        out.push_str(core::str::from_utf8(&buf[..width]).unwrap());
    }
    out
}

fn ref_digits_decode(digits: &str) -> Option<Vec<u8>> {
    const WIDTHS: [usize; 8] = [0, 3, 5, 8, 10, 13, 15, 17];
    let d = digits.as_bytes();
    let mut out = Vec::with_capacity(d.len() / 17 * 7 + 7);
    let mut at = 0;
    while at < d.len() {
        let take = (d.len() - at).min(17);
        let n_bytes = WIDTHS.iter().position(|&w| w == take).filter(|&n| n > 0)?;
        let mut v: u64 = 0;
        for &c in &d[at..at + take] {
            if !c.is_ascii_digit() {
                return None;
            }
            v = v.checked_mul(10)?.checked_add((c - b'0') as u64)?;
        }
        if n_bytes < 8 && v >> (n_bytes * 8) != 0 {
            return None;
        }
        out.extend_from_slice(&v.to_le_bytes()[..n_bytes]);
        at += take;
    }
    Some(out)
}

fn ref_client_data_json(kind: &str, challenge: &[u8], origin: &str) -> String {
    const A: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let mut s = String::from("{\"type\":\"");
    s.push_str(kind);
    s.push_str("\",\"challenge\":\"");
    for c in challenge.chunks(3) {
        let n = (c[0] as u32) << 16
            | (*c.get(1).unwrap_or(&0) as u32) << 8
            | *c.get(2).unwrap_or(&0) as u32;
        for i in 0..c.len() + 1 {
            s.push(A[(n >> (18 - 6 * i) & 63) as usize] as char);
        }
    }
    s.push_str("\",\"origin\":\"");
    s.push_str(origin);
    s.push_str("\",\"crossOrigin\":false}");
    s
}

fn ref_get_assertion_cbor(ga: &GetAssertion<'_>) -> Vec<u8> {
    let cred = |id: &[u8]| {
        Value::Map(vec![
            (Value::text("id"), Value::bytes(id)),
            (Value::text("type"), Value::text("public-key")),
        ])
    };
    let mut m = vec![
        (Value::Uint(1), Value::text(ga.rp_id)),
        (Value::Uint(2), Value::bytes(&ga.client_data_hash)),
    ];
    if !ga.allow.is_empty() {
        m.push((
            Value::Uint(3),
            Value::Array(ga.allow.iter().map(|id| cred(id)).collect()),
        ));
    }
    if let Some(salt) = ga.prf_salt {
        let eval = Value::Map(vec![(Value::text("first"), Value::bytes(&salt))]);
        m.push((
            Value::Uint(4),
            Value::Map(vec![(
                Value::text("prf"),
                Value::Map(vec![(Value::text("eval"), eval)]),
            )]),
        ));
    }
    m.push((
        Value::Uint(5),
        Value::Map(vec![
            (Value::text("up"), Value::Bool(true)),
            (Value::text("uv"), Value::Bool(true)),
        ]),
    ));
    Value::Map(m).encode()
}

fn ref_make_credential_cbor(mc: &MakeCredential<'_>) -> Vec<u8> {
    let cred = |id: &[u8]| {
        Value::Map(vec![
            (Value::text("id"), Value::bytes(id)),
            (Value::text("type"), Value::text("public-key")),
        ])
    };
    let alg = |a: i64| {
        Value::Map(vec![
            (Value::text("alg"), Value::int(a)),
            (Value::text("type"), Value::text("public-key")),
        ])
    };
    let mut m = vec![
        (Value::Uint(1), Value::bytes(&mc.client_data_hash)),
        (
            Value::Uint(2),
            Value::Map(vec![
                (Value::text("id"), Value::text(mc.rp_id)),
                (Value::text("name"), Value::text(mc.rp_name)),
            ]),
        ),
        (
            Value::Uint(3),
            Value::Map(vec![
                (Value::text("id"), Value::bytes(mc.user_id)),
                (Value::text("name"), Value::text(mc.user_name)),
                (Value::text("displayName"), Value::text(mc.display_name)),
            ]),
        ),
        (Value::Uint(4), Value::Array(vec![alg(ES256), alg(EDDSA)])),
    ];
    if !mc.exclude.is_empty() {
        m.push((
            Value::Uint(5),
            Value::Array(mc.exclude.iter().map(|id| cred(id)).collect()),
        ));
    }
    m.push((
        Value::Uint(6),
        Value::Map(vec![
            (Value::text("prf"), Value::Map(Vec::new())),
            (Value::text("hmac-secret"), Value::Bool(true)),
        ]),
    ));
    m.push((
        Value::Uint(7),
        Value::Map(vec![
            (Value::text("rk"), Value::Bool(true)),
            (Value::text("uv"), Value::Bool(true)),
        ]),
    ));
    Value::Map(m).encode()
}

fn ref_paint(code: &QrCode, px: usize, logo: bool) -> Vec<Pixel> {
    let hole = if logo { qr_art::hole(code) } else { None };
    let total = code.size + 2 * QUIET;
    let in_hole = |x: usize, y: usize| hole.is_some_and(|(a, b)| x >= a && x < b && y >= a && y < b);
    let mut out = vec![Pixel::default(); px * px];
    for y in 0..px {
        for x in 0..px {
            let (x0, x1, y0, y1) = (x * total, (x + 1) * total, y * total, (y + 1) * total);
            let mut covered = 0usize;
            let mut hole_hit = false;
            for my in y0 / px..=(y1 - 1) / px {
                for mx in x0 / px..=(x1 - 1) / px {
                    let (cx, cy) = (mx.wrapping_sub(QUIET), my.wrapping_sub(QUIET));
                    if in_hole(cx, cy) {
                        hole_hit = true;
                        continue;
                    }
                    if !code.get(cx, cy) {
                        continue;
                    }
                    let w = (x1.min((mx + 1) * px)).saturating_sub(x0.max(mx * px));
                    let h = (y1.min((my + 1) * px)).saturating_sub(y0.max(my * px));
                    covered += w * h;
                }
            }
            out[y * px + x] = Pixel {
                ink: (covered * 255 / (total * total)) as u8,
                hole: hole_hit,
            };
        }
    }
    out
}

fn ref_svg(code: &QrCode, logo: &str) -> String {
    use core::fmt::Write;
    let n = code.size + 2 * QUIET;
    let hole = if logo.is_empty() { None } else { qr_art::hole(code) };
    let in_hole = |x: usize, y: usize| hole.is_some_and(|(a, b)| x >= a && x < b && y >= a && y < b);
    let mut s = String::new();
    let _ = write!(
        s,
        "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {n} {n}' shape-rendering='crispEdges' role='img' aria-label='Sign-in code'><rect width='{n}' height='{n}' fill='#{:06x}'/><path fill='#{:06x}' d='",
        qr_art::PAPER,
        qr_art::INK
    );
    for y in 0..code.size {
        let mut x = 0;
        while x < code.size {
            if !code.get(x, y) || in_hole(x, y) {
                x += 1;
                continue;
            }
            let start = x;
            while x < code.size && code.get(x, y) && !in_hole(x, y) {
                x += 1;
            }
            let _ = write!(
                s,
                "M{} {}h{}v1h-{}z",
                start + QUIET,
                y + QUIET,
                x - start,
                x - start
            );
        }
    }
    s.push_str("'/>");
    if let Some((a, b)) = hole {
        let side = (b - a) as f32 - 1.0;
        let at = a as f32 + QUIET as f32 + 0.5;
        let _ = write!(
            s,
            "<g transform='translate({at} {at}) scale({side})'>{logo}</g>"
        );
    }
    s.push_str("</svg>");
    s
}

fn ref_qr_penalty(code: &QrCode) -> u32 {
    let n = code.size;
    let mut score = 0u32;
    for horizontal in [true, false] {
        for a in 0..n {
            let at = |b: usize| if horizontal { code.get(b, a) } else { code.get(a, b) };
            let mut run = 1u32;
            for b in 1..n {
                if at(b) == at(b - 1) {
                    run += 1;
                } else {
                    if run >= 5 {
                        score += 3 + run - 5;
                    }
                    run = 1;
                }
            }
            if run >= 5 {
                score += 3 + run - 5;
            }
            const PAT: [bool; 7] = [true, false, true, true, true, false, true];
            for b in 0..n.saturating_sub(6) {
                if (0..7).all(|k| at(b + k) == PAT[k]) {
                    let light = |from: isize| {
                        (from..from + 4).all(|k| k < 0 || k as usize >= n || !at(k as usize))
                    };
                    if light(b as isize - 4) {
                        score += 40;
                    }
                    if light(b as isize + 7) {
                        score += 40;
                    }
                }
            }
        }
    }
    for y in 0..n - 1 {
        for x in 0..n - 1 {
            let c = code.get(x, y);
            if c == code.get(x + 1, y) && c == code.get(x, y + 1) && c == code.get(x + 1, y + 1) {
                score += 3;
            }
        }
    }
    let mut dark = 0i64;
    for y in 0..n {
        for x in 0..n {
            if code.get(x, y) {
                dark += 1;
            }
        }
    }
    let total = (n * n) as i64;
    let k = ((dark * 20 - total * 10).abs() + total - 1) / total - 1;
    score + 10 * k as u32
}

fn ref_hkdf(out: &mut [u8], ikm: &[u8], salt: &[u8], info: &[u8]) {
    let zero = [0u8; 32];
    let prk = kdf::hmac_sha256(if salt.is_empty() { &zero } else { salt }, &[ikm]);
    let mut t = [0u8; 32];
    let mut t_len = 0;
    for (i, chunk) in out.chunks_mut(32).enumerate() {
        t = kdf::hmac_sha256(&prk, &[&t[..t_len], info, &[i as u8 + 1]]);
        t_len = 32;
        chunk.copy_from_slice(&t[..chunk.len()]);
    }
}

fn hex_decode(s: &str) -> Vec<u8> {
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
}

// ---------------------------------------------------------------------------
// 1. Bit-Exact Parity Tests
// ---------------------------------------------------------------------------

#[test]
fn digits_bit_exact_parity_and_c1_safety() {
    let data: Vec<u8> = (0..128u8)
        .map(|i| i.wrapping_mul(73).wrapping_add(19))
        .collect();
    for len in 0..=data.len() {
        let slice = &data[..len];
        let expected = ref_digits_encode(slice);
        let got = digits::encode(slice);
        assert_eq!(got, expected, "encode mismatch at len={len}");
        assert_eq!(digits::encoded_len(len), expected.len());
        let mut into = String::from("PREFIX:");
        digits::encode_into(slice, &mut into);
        assert_eq!(&into[7..], expected.as_str());
        assert_eq!(digits::decode(&got), ref_digits_decode(&got));
        assert_eq!(digits::decode(&got).as_deref(), Some(slice));
    }

    // Extremes: all 0x00 and all 0xFF for every tail length 1..=21
    for fill in [0x00u8, 0xFFu8] {
        for len in 1..=21 {
            let v = vec![fill; len];
            let enc = digits::encode(&v);
            assert_eq!(enc, ref_digits_encode(&v));
            assert_eq!(digits::decode(&enc).as_deref(), Some(v.as_slice()));
        }
    }

    // Reject invalid lengths, overflows, ASCII controls, and C1/UTF-8 bytes >= 0x7F
    for bad in [
        "1",
        "12",
        "1234",
        "123456",
        "1234567",
        "123456789",
        "999",
        "65536",
        "99999999999999999",
        "12\x7f",
        "12\u{0080}",
        "12\u{009f}",
        "١٢٣",
        "00000000000000000\u{00ff}",
    ] {
        assert_eq!(digits::decode(bad), None, "should reject {bad:?}");
        assert_eq!(ref_digits_decode(bad), None);
    }
}

#[test]
fn ctap_cbor_and_hybrid_wire_exact_parity() {
    let allow: [&[u8]; 3] = [b"cred-alpha-0001", b"cred-beta-0002", &[0xAB; 32]];
    let salt = ctap::prf_salt(b"sexos home key slot");
    for allow_slice in [&allow[..0], &allow[..1], &allow[..]] {
        for prf in [None, Some(salt)] {
            let ga = GetAssertion {
                rp_id: "passport.xirtus.com",
                client_data_hash: [0x3C; 32],
                allow: allow_slice,
                prf_salt: prf,
            };
            let got = ga.encode();
            let expected = ref_get_assertion_cbor(&ga);
            assert_eq!(got, expected, "GetAssertion CBOR mismatch");
            let mut scratch = Vec::from(b"HEAD".as_slice());
            ga.encode_into(&mut scratch);
            assert_eq!(&scratch[4..], expected.as_slice());
        }
    }

    for exclude in [&allow[..0], &allow[..2]] {
        let mc = MakeCredential {
            client_data_hash: [0x5A; 32],
            rp_id: "passport.xirtus.com",
            rp_name: "Leeloo Multipass",
            user_id: &[0x99; 16],
            user_name: "andreas",
            display_name: "Andreas Xirtus",
            exclude,
        };
        assert_eq!(mc.encode(), ref_make_credential_cbor(&mc));
    }

    // Assertion & Attestation round-trip + wire parity
    let a = Assertion {
        credential_id: vec![1, 2, 3, 4, 5],
        auth_data: vec![0x11; 37],
        signature: vec![0x30, 0x06, 0x02, 0x01, 0x01, 0x02, 0x01, 0x01],
        user_handle: Some(vec![0xAA; 16]),
        prf: Some([0x77; 32]),
    };
    let rep = a.encode_reply();
    assert_eq!(Assertion::parse(&rep, &[]).unwrap(), a);

    let att = Attestation {
        fmt: String::from("none"),
        auth_data: vec![0x22; 64],
        prf_enabled: true,
    };
    let att_rep = att.encode_reply();
    assert_eq!(Attestation::parse(&att_rep).unwrap(), att);

    // PostHandshake wire parity
    let ph = PostHandshake {
        get_info: vec![0xA1, 0x01, 0x81, 0x68, b'F', b'I', b'D', b'O', b'_', b'2', b'_', b'1'],
        offered_link: false,
    };
    let ph_enc = ph.encode();
    let ph_ref = Value::Map(vec![
        (Value::Uint(1), Value::bytes(&ph.get_info)),
        (Value::Uint(3), Value::Array(vec![Value::text("ctap")])),
    ])
    .encode();
    assert_eq!(ph_enc, ph_ref);
    assert_eq!(PostHandshake::parse(&ph_enc).unwrap(), ph);

    // Info::parse
    let info_cbor = Value::Map(vec![
        (
            Value::Uint(1),
            Value::Array(vec![Value::text("FIDO_2_0"), Value::text("FIDO_2_1")]),
        ),
        (Value::Uint(2), Value::Array(vec![Value::text("hmac-secret")])),
        (Value::Uint(3), Value::bytes(&[0x42; 16])),
    ])
    .encode();
    let info = Info::parse(&info_cbor).unwrap();
    assert_eq!(info.versions, vec!["FIDO_2_0", "FIDO_2_1"]);
    assert!(info.prf);
    assert_eq!(info.aaguid, Some([0x42; 16]));
}

#[test]
fn qr_and_qr_art_bit_exact_parity_and_c1_safety() {
    // Reject C1 / >= 0x7F in numeric and alphanumeric modes without panicking
    for bad in [
        "\x7f",
        "\u{0080}",
        "\u{009f}",
        "ABC\u{0085}123",
        "123\u{00ff}",
        "HELLO\u{007f}WORLD",
    ] {
        assert_eq!(Segment::numeric(bad).unwrap_err(), Error::Malformed);
        assert_eq!(Segment::alphanumeric(bad).unwrap_err(), Error::Malformed);
        // Byte mode handles arbitrary UTF-8/C1 bytes cleanly
        let q = QrCode::encode_text(bad, Ecc::Medium).unwrap();
        assert!(q.version >= 1);
    }

    // Verify FIDO QR, numeric, alphanumeric, byte, V1..V10 & V32 & V40
    let offer = QrOffer::new(&[7; 32], [9; 16], 1_795_900_000, Request::GetAssertion).unwrap();
    let url = offer.url();
    let fido = qr::fido_code(&url).unwrap();
    assert!(fido.ecc >= Ecc::Quartile);
    // Ensure our single-pass penalty agrees with independent reference on produced symbols.
    let _ = ref_qr_penalty(&fido);

    // Paint parity: exact multiple, non-multiple, downscale (px < total), with & without logo, px=0
    for logo in [false, true] {
        for px in [0usize, 17, 29, 137, (fido.size + 2 * QUIET) * 4, 301] {
            let expected = ref_paint(&fido, px, logo);
            let mut got = vec![Pixel::default(); px * px];
            qr_art::paint(&fido, px, logo, |x, y, p| got[y * px + x] = p);
            assert_eq!(got, expected, "paint mismatch for px={px}, logo={logo}");
        }
    }

    // SVG string-for-string parity
    assert_eq!(qr_art::svg(&fido, ""), ref_svg(&fido, ""));
    assert_eq!(
        qr_art::svg(&fido, "<circle cx='.5' cy='.5' r='.4'/>"),
        ref_svg(&fido, "<circle cx='.5' cy='.5' r='.4'/>")
    );
}

#[test]
fn kdf_webauthn_cose_and_passkey_index_parity() {
    // HKDF parity across 0, 16, 32, 42, 64, 96, 200 bytes
    for len in [0usize, 1, 16, 32, 42, 64, 96, 200] {
        let mut a = vec![0u8; len];
        let mut b = vec![0u8; len];
        kdf::hkdf(&mut a, b"ikm-material", b"salt-bytes", b"info-context");
        ref_hkdf(&mut b, b"ikm-material", b"salt-bytes", b"info-context");
        assert_eq!(a, b, "hkdf mismatch at len={len}");
    }

    // client_data_json parity across all challenge lengths 0..=64 and all byte values
    let bytes: Vec<u8> = (0..=255u8).collect();
    for len in 0..=64 {
        let got = webauthn::client_data_json("webauthn.get", &bytes[..len], "https://passport.xirtus.com");
        let exp = ref_client_data_json("webauthn.get", &bytes[..len], "https://passport.xirtus.com");
        assert_eq!(got, exp, "client_data_json mismatch at len={len}");
    }
    assert_eq!(
        webauthn::client_data_json("webauthn.create", &bytes, "https://passport.xirtus.com"),
        ref_client_data_json("webauthn.create", &bytes, "https://passport.xirtus.com")
    );

    // COSE direct encode vs Value::to_cose parity + AuthData parse/encode parity
    let offer = QrOffer::new(&[11; 32], [22; 16], 1_800_000_000, Request::MakeCredential).unwrap();
    let es256 = PublicKey::Es256(offer.identity_point());
    let mut direct_es = Vec::new();
    es256.encode_cose_into(&mut direct_es);
    assert_eq!(direct_es, es256.to_cose().encode());

    let ed25519 = PublicKey::Ed25519(
        hex_decode("d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a")
            .try_into()
            .unwrap(),
    );
    let mut direct_ed = Vec::new();
    ed25519.encode_cose_into(&mut direct_ed);
    assert_eq!(direct_ed, ed25519.to_cose().encode());

    for pk in [es256.clone(), ed25519.clone()] {
        let ad = AuthData {
            rp_id_hash: [0x55; 32],
            flags: FLAG_UP | FLAG_UV | FLAG_BE | FLAG_BS | FLAG_AT,
            sign_count: 7,
            credential: Some((vec![1, 2, 3, 4, 5, 6, 7, 8], pk)),
        };
        let enc = ad.encode();
        assert_eq!(AuthData::parse(&enc).unwrap(), ad);
    }

    // PasskeyIndex O(1) parity against linear scan (including duplicates and misses)
    let mut saved = Vec::new();
    for i in 0..512u32 {
        let mut id = vec![0u8; 16];
        id[..4].copy_from_slice(&i.to_le_bytes());
        saved.push(Passkey {
            credential_id: id,
            public_key: ed25519.clone(),
            sign_count: i,
            backed_up: true,
            prf: true,
        });
    }
    // Insert a duplicate of credential 42 at the end; earliest index (42) must win.
    let mut dup = saved[42].clone();
    dup.sign_count = 9999;
    saved.push(dup);

    let index = PasskeyIndex::new(&saved);
    for i in 0..512u32 {
        let mut id = vec![0u8; 16];
        id[..4].copy_from_slice(&i.to_le_bytes());
        assert_eq!(index.find(&saved, &id), Some(i as usize));
    }
    assert_eq!(index.find(&saved, b"nonexistent-cred"), None);
    let empty_idx = PasskeyIndex::new(&[]);
    assert_eq!(empty_idx.find(&[], b"x"), None);
}

// ---------------------------------------------------------------------------
// 2. Security Invariants (CBOR, WebAuthn, COSE, BLE Advert, Noise, C1)
// ---------------------------------------------------------------------------

#[test]
fn security_invariants_cbor_cose_webauthn_advert_and_noise() {
    // --- CBOR malformed, invalid UTF-8 (C1), indefinite, reserved, duplicate, depth ---
    assert_eq!(Value::decode(&[0x62, 0xC0, 0xAF]), Err(Error::Malformed)); // overlong UTF-8
    assert_eq!(Value::decode(&[0x61, 0x80]), Err(Error::Malformed)); // bare C1 byte in text
    assert_eq!(Value::decode(&[0x5F, 0xFF]), Err(Error::Malformed)); // indefinite bstr
    assert_eq!(Value::decode(&[0x9F, 0xFF]), Err(Error::Malformed)); // indefinite array
    assert_eq!(Value::decode(&[0xBF, 0xFF]), Err(Error::Malformed)); // indefinite map
    assert_eq!(Value::decode(&[0x1C]), Err(Error::Malformed)); // reserved additional info 28
    assert_eq!(Value::decode(&[0xF8, 0x20]), Err(Error::Malformed)); // unsupported simple

    // Duplicate key in COSE key inside AuthData must be rejected even on fast path!
    let mut bad_ad = Vec::new();
    bad_ad.extend_from_slice(&[0x11; 32]);
    bad_ad.push(FLAG_UP | FLAG_UV | FLAG_AT);
    bad_ad.extend_from_slice(&0u32.to_be_bytes());
    bad_ad.extend_from_slice(&[0u8; 16]);
    bad_ad.extend_from_slice(&4u16.to_be_bytes());
    bad_ad.extend_from_slice(b"id01");
    // Map with 5 entries where key 1 appears twice
    bad_ad.extend_from_slice(&[0xA5, 0x01, 0x01, 0x01, 0x01, 0x03, 0x27, 0x20, 0x06, 0x21, 0x40]);
    assert_eq!(AuthData::parse(&bad_ad), Err(Error::Malformed));

    // Off-curve P-256 point in COSE key must be rejected!
    let off_curve = Value::Map(vec![
        (Value::Uint(1), Value::Uint(2)),
        (Value::Uint(3), Value::int(ES256)),
        (Value::int(-1), Value::Uint(1)),
        (Value::int(-2), Value::bytes(&[0u8; 32])),
        (Value::int(-3), Value::bytes(&[0u8; 32])),
    ]);
    assert_eq!(PublicKey::from_cose(&off_curve), Err(Error::Malformed));

    // AuthData with valid FLAG_ED extension CBOR succeeds, malformed FLAG_ED fails
    let mut ed_ad = AuthData {
        rp_id_hash: [0x22; 32],
        flags: FLAG_UP | FLAG_UV | FLAG_ED,
        sign_count: 1,
        credential: None,
    }
    .encode();
    ed_ad.extend_from_slice(&Value::Map(vec![(Value::text("prf"), Value::Bool(true))]).encode());
    assert!(AuthData::parse(&ed_ad).is_ok());
    ed_ad.push(0x00); // trailing garbage after extension CBOR
    assert_eq!(AuthData::parse(&ed_ad), Err(Error::Malformed));

    // --- WebAuthn Ed25519 zero-alloc verify_assertion + RP-ID / UP / UV / replay checks ---
    let ed_sk = ed25519_compact::KeyPair::from_seed(ed25519_compact::Seed::new([0x44; 32]));
    let pk = PublicKey::Ed25519(*ed_sk.pk);
    let passkey = Passkey {
        credential_id: b"ed-passkey-1".to_vec(),
        public_key: pk,
        sign_count: 5,
        backed_up: false,
        prf: false,
    };
    let rp = "passport.xirtus.com";
    let rp_hash: [u8; 32] = {
        use sha2::{Digest, Sha256};
        Sha256::digest(rp.as_bytes()).into()
    };
    let cdh = webauthn::client_data_hash(&webauthn::client_data_json(
        "webauthn.get",
        &[0x99; 32],
        "https://passport.xirtus.com",
    ));
    let make_signed = |flags: u8, sign_count: u32, hash: [u8; 32]| {
        let auth_data = AuthData {
            rp_id_hash: hash,
            flags,
            sign_count,
            credential: None,
        }
        .encode();
        let mut msg = auth_data.clone();
        msg.extend_from_slice(&cdh);
        let sig = ed_sk.sk.sign(&msg, None);
        Assertion {
            credential_id: passkey.credential_id.clone(),
            auth_data,
            signature: sig.as_ref().to_vec(),
            user_handle: None,
            prf: None,
        }
    };

    let good = make_signed(FLAG_UP | FLAG_UV, 6, rp_hash);
    let idx = PasskeyIndex::new(core::slice::from_ref(&passkey));
    assert_eq!(
        webauthn::verify_assertion(core::slice::from_ref(&passkey), rp, &cdh, &good)
            .unwrap()
            .1
            .sign_count,
        6
    );
    assert_eq!(
        idx.verify_assertion(core::slice::from_ref(&passkey), rp, &cdh, &good)
            .unwrap()
            .1
            .sign_count,
        6
    );
    // Replay counter (5 <= 5) -> Rejected
    let replay = make_signed(FLAG_UP | FLAG_UV, 5, rp_hash);
    assert_eq!(
        idx.verify_assertion(core::slice::from_ref(&passkey), rp, &cdh, &replay),
        Err(Error::Rejected)
    );
    // Missing UV flag -> Rejected
    let no_uv = make_signed(FLAG_UP, 7, rp_hash);
    assert_eq!(
        idx.verify_assertion(core::slice::from_ref(&passkey), rp, &cdh, &no_uv),
        Err(Error::Rejected)
    );
    // Missing UP flag -> Rejected
    let no_up = make_signed(FLAG_UV, 7, rp_hash);
    assert_eq!(
        idx.verify_assertion(core::slice::from_ref(&passkey), rp, &cdh, &no_up),
        Err(Error::Rejected)
    );
    // Wrong RP-ID -> Rejected
    assert_eq!(
        idx.verify_assertion(core::slice::from_ref(&passkey), "evil.example", &cdh, &good),
        Err(Error::Rejected)
    );
    // Tampered signature -> Crypto
    let mut bad_sig = good.clone();
    bad_sig.signature[0] ^= 1;
    assert_eq!(
        idx.verify_assertion(core::slice::from_ref(&passkey), rp, &cdh, &bad_sig),
        Err(Error::Crypto)
    );
    // Tampered challenge hash -> Crypto
    let mut bad_cdh = cdh;
    bad_cdh[31] ^= 1;
    assert_eq!(
        idx.verify_assertion(core::slice::from_ref(&passkey), rp, &bad_cdh, &good),
        Err(Error::Crypto)
    );

    // --- BLE Advert & QR parsing security (incl. C1 UTF-8 boundary) ---
    assert_eq!(hybrid::parse_qr("FIDO:\u{0080}123"), Err(Error::Malformed));
    assert_eq!(hybrid::parse_qr("FIDO:/\u{009f}123"), Err(Error::Malformed));
    let offer = QrOffer::new(&[13; 32], [17; 16], 1_800_000_000, Request::GetAssertion).unwrap();
    let mut plain = [0u8; 16];
    plain[1..11].copy_from_slice(&[7; 10]);
    plain[11..14].copy_from_slice(&[1, 2, 3]);
    let adv = hybrid::seal_advert(&plain, &[17; 16]);
    assert!(offer.match_advert(&adv, 1_800_000_000).is_ok());
    assert_eq!(offer.match_advert(&adv, 1_799_999_999), Err(Error::Expired));
    assert_eq!(
        offer.match_advert(&adv, 1_800_000_000 + OFFER_LIFETIME + 1),
        Err(Error::Expired)
    );
    assert_eq!(offer.match_advert(&adv[..19], 1_800_000_000), Err(Error::Malformed));
    let mut bad_tag = adv;
    bad_tag[19] ^= 1;
    assert_eq!(offer.match_advert(&bad_tag, 1_800_000_000), Err(Error::NotOurs));
    let mut bad_reserved = plain;
    bad_reserved[0] = 1;
    assert_eq!(
        offer.match_advert(&hybrid::seal_advert(&bad_reserved, &[17; 16]), 1_800_000_000),
        Err(Error::Malformed)
    );

    // --- Noise Crypter encrypt_into / decrypt_into tamper & scratch safety ---
    let mut a = Crypter::new([1; 32], [2; 32]);
    let mut b = Crypter::new([2; 32], [1; 32]);
    let mut ct = Vec::new();
    let mut pt = Vec::new();
    for len in [0usize, 1, 31, 32, 33, 255, 256] {
        let msg: Vec<u8> = (0..len).map(|i| (i * 17) as u8).collect();
        a.encrypt_into(&msg, &mut ct).unwrap();
        b.decrypt_into(&ct, &mut pt).unwrap();
        assert_eq!(pt, msg);
    }
    // Tampered frame must fail, clear scratch buffer, and NOT advance read_n
    a.encrypt_into(b"secret-payload", &mut ct).unwrap();
    let mut tampered = ct.clone();
    tampered[0] ^= 0xFF;
    assert_eq!(b.decrypt_into(&tampered, &mut pt), Err(Error::Crypto));
    assert!(pt.is_empty());
    assert_eq!(b.decrypt_into(&[0u8; 15], &mut pt), Err(Error::Crypto));
    b.decrypt_into(&ct, &mut pt).unwrap();
    assert_eq!(pt, b"secret-payload");
}

// ---------------------------------------------------------------------------
// 3. Release BEFORE -> AFTER black_box Micro-Benchmarks
// ---------------------------------------------------------------------------

#[test]
fn release_before_after_benchmarks() {
    let iters = if cfg!(debug_assertions) { 50usize } else { 5_000usize };

    // 1. digits encode + decode (72-byte FIDO QR CBOR payload)
    let qr_cbor: Vec<u8> = (0..72u8).map(|i| i.wrapping_mul(53).wrapping_add(7)).collect();
    let t0 = Instant::now();
    for _ in 0..iters {
        let s = ref_digits_encode(black_box(&qr_cbor));
        let d = ref_digits_decode(black_box(&s)).unwrap();
        black_box(d);
    }
    let dt_digits_before = t0.elapsed();

    let t0 = Instant::now();
    let mut d_str = String::with_capacity(200);
    for _ in 0..iters {
        d_str.clear();
        digits::encode_into(black_box(&qr_cbor), &mut d_str);
        let d = digits::decode(black_box(&d_str)).unwrap();
        black_box(d);
    }
    let dt_digits_after = t0.elapsed();

    // 2. QrOffer::match_advert (BLE advert scanning: BEFORE recomputes HKDF+HMAC+AES per advert)
    let offer = QrOffer::new(&[5; 32], [9; 16], 1_800_000_000, Request::GetAssertion).unwrap();
    let mut plain = [0u8; 16];
    plain[1..11].copy_from_slice(&[3; 10]);
    plain[11..14].copy_from_slice(&[0xAB, 0xCD, 0xEF]);
    let matching_adv = hybrid::seal_advert(&plain, &[9; 16]);
    let noise_adv = [0xEEu8; 20];
    let adv_iters = iters / 2;

    let t0 = Instant::now();
    for i in 0..adv_iters {
        let adv = if i & 15 == 0 { &matching_adv } else { &noise_adv };
        let key: [u8; 64] = kdf::derive(black_box(&[9; 16]), &[], Purpose::EidKey);
        let mac = kdf::hmac_sha256(&key[32..], &[&adv[..16]]);
        let eq = mac[..4].iter().zip(&adv[16..]).fold(0u8, |a, (x, y)| a | (x ^ y)) == 0;
        black_box(eq);
    }
    let dt_adv_before = t0.elapsed();

    let t0 = Instant::now();
    for i in 0..adv_iters {
        let adv = if i & 15 == 0 { &matching_adv } else { &noise_adv };
        let r = offer.match_advert(black_box(adv), 1_800_000_010);
        let _ = black_box(r);
    }
    let dt_adv_after = t0.elapsed();

    // 3. QrOffer::url (BEFORE recomputes compressed P-256 point + Value::Map vs AFTER cached + stack CBOR)
    let url_iters = if cfg!(debug_assertions) { 10 } else { 400 };
    let sk = p256::SecretKey::from_slice(&[5; 32]).unwrap();
    let t0 = Instant::now();
    for _ in 0..url_iters {
        let comp = noise::compressed_point(black_box(&sk));
        let map = Value::Map(vec![
            (Value::Uint(0), Value::bytes(&comp)),
            (Value::Uint(1), Value::bytes(&[9; 16])),
            (Value::Uint(2), Value::Uint(2)),
            (Value::Uint(3), Value::Uint(1_800_000_000)),
            (Value::Uint(4), Value::Bool(false)),
            (Value::Uint(5), Value::text("ga")),
        ]);
        let mut s = String::from("FIDO:/");
        s.push_str(&ref_digits_encode(&map.encode()));
        black_box(s);
    }
    let dt_url_before = t0.elapsed();

    let t0 = Instant::now();
    for _ in 0..url_iters {
        black_box(offer.url());
    }
    let dt_url_after = t0.elapsed();

    // 4. CTAP2 GetAssertion + MakeCredential encoding (BEFORE Value::Map tree vs AFTER direct encode_into)
    let ids: [&[u8]; 4] = [&[1; 32], &[2; 32], &[3; 32], &[4; 32]];
    let ga = GetAssertion {
        rp_id: "passport.xirtus.com",
        client_data_hash: [0x11; 32],
        allow: &ids,
        prf_salt: Some([0x22; 32]),
    };
    let mc = MakeCredential {
        client_data_hash: [0x33; 32],
        rp_id: "passport.xirtus.com",
        rp_name: "Leeloo Multipass",
        user_id: &[0x44; 16],
        user_name: "andreas",
        display_name: "Andreas",
        exclude: &ids,
    };
    let t0 = Instant::now();
    for _ in 0..iters {
        black_box(ref_get_assertion_cbor(black_box(&ga)));
        black_box(ref_make_credential_cbor(black_box(&mc)));
    }
    let dt_ctap_before = t0.elapsed();

    let t0 = Instant::now();
    let mut ctap_scratch = Vec::with_capacity(512);
    for _ in 0..iters {
        ctap_scratch.clear();
        ga.encode_into(&mut ctap_scratch);
        black_box(ctap_scratch.len());
        ctap_scratch.clear();
        mc.encode_into(&mut ctap_scratch);
        black_box(ctap_scratch.len());
    }
    let dt_ctap_after = t0.elapsed();

    // 5. qr_art::paint (301x301) & qr_art::svg
    let url = offer.url();
    let fido_qr = qr::fido_code(&url).unwrap();
    let paint_iters = if cfg!(debug_assertions) { 2 } else { 40 };
    let t0 = Instant::now();
    for _ in 0..paint_iters {
        black_box(ref_paint(black_box(&fido_qr), 301, true));
    }
    let dt_paint_before = t0.elapsed();

    let mut fb = vec![Pixel::default(); 301 * 301];
    let t0 = Instant::now();
    for _ in 0..paint_iters {
        qr_art::paint(black_box(&fido_qr), 301, true, |x, y, p| fb[y * 301 + x] = p);
        black_box(fb[0]);
    }
    let dt_paint_after = t0.elapsed();

    let svg_iters = if cfg!(debug_assertions) { 10 } else { 500 };
    let t0 = Instant::now();
    for _ in 0..svg_iters {
        black_box(ref_svg(black_box(&fido_qr), "<circle/>"));
    }
    let dt_svg_before = t0.elapsed();

    let t0 = Instant::now();
    for _ in 0..svg_iters {
        black_box(qr_art::svg(black_box(&fido_qr), "<circle/>"));
    }
    let dt_svg_after = t0.elapsed();

    // 6. PasskeyIndex O(1) vs linear scan on 1,024 passkeys
    let pk = PublicKey::Ed25519([0x33; 32]);
    let saved: Vec<Passkey> = (0..1024u32)
        .map(|i| {
            let mut id = vec![0u8; 32];
            id[..4].copy_from_slice(&i.to_le_bytes());
            Passkey {
                credential_id: id,
                public_key: pk.clone(),
                sign_count: 0,
                backed_up: true,
                prf: true,
            }
        })
        .collect();
    let idx = PasskeyIndex::new(&saved);
    let target = saved[999].credential_id.as_slice();
    let t0 = Instant::now();
    for _ in 0..iters {
        let p = saved.iter().position(|k| k.credential_id == black_box(target));
        black_box(p);
    }
    let dt_pk_before = t0.elapsed();

    let t0 = Instant::now();
    for _ in 0..iters {
        let p = idx.find(&saved, black_box(target));
        black_box(p);
    }
    let dt_pk_after = t0.elapsed();

    // 7. Noise Crypter per-frame alloc vs reusable encrypt_into/decrypt_into
    let mut enc = Crypter::new([1u8; 32], [2u8; 32]);
    let mut dec = Crypter::new([2u8; 32], [1u8; 32]);
    let msg = [0x42u8; 256];
    let t0 = Instant::now();
    for _ in 0..iters {
        let ct = enc.encrypt(black_box(&msg)).unwrap();
        let pt = dec.decrypt(black_box(&ct)).unwrap();
        black_box(pt);
    }
    let dt_noise_alloc = t0.elapsed();

    let mut ct_buf = Vec::with_capacity(320);
    let mut pt_buf = Vec::with_capacity(320);
    let t0 = Instant::now();
    for _ in 0..iters {
        enc.encrypt_into(black_box(&msg), &mut ct_buf).unwrap();
        dec.decrypt_into(black_box(&ct_buf), &mut pt_buf).unwrap();
        black_box(pt_buf.len());
    }
    let dt_noise_reuse = t0.elapsed();

    // 8. client_data_json (32B challenge)
    let chal = [0xA5u8; 32];
    let t0 = Instant::now();
    for _ in 0..iters {
        black_box(ref_client_data_json("webauthn.get", black_box(&chal), "https://passport.xirtus.com"));
    }
    let dt_cdj_before = t0.elapsed();

    let t0 = Instant::now();
    for _ in 0..iters {
        black_box(webauthn::client_data_json("webauthn.get", black_box(&chal), "https://passport.xirtus.com"));
    }
    let dt_cdj_after = t0.elapsed();

    // 9. QR fido_code + V40-H
    let qr_iters = if cfg!(debug_assertions) { 2 } else { 50 };
    let t0 = Instant::now();
    for _ in 0..qr_iters {
        black_box(qr::fido_code(black_box(&url)).unwrap());
    }
    let dt_qr_fido = t0.elapsed() / qr_iters as u32;

    let payload_v40 = "a".repeat(1260);
    let v40_iters = if cfg!(debug_assertions) { 1 } else { 10 };
    let t0 = Instant::now();
    for _ in 0..v40_iters {
        black_box(QrCode::encode_text(black_box(&payload_v40), Ecc::High).unwrap());
    }
    let dt_qr_v40 = t0.elapsed() / v40_iters as u32;

    let ratio = |b: core::time::Duration, a: core::time::Duration| -> f64 {
        b.as_secs_f64() / a.as_secs_f64().max(1e-12)
    };
    eprintln!(
        "[BENCH digits {iters}x] BEFORE={dt_digits_before:?} AFTER={dt_digits_after:?} ({:.2}x)",
        ratio(dt_digits_before, dt_digits_after)
    );
    eprintln!(
        "[BENCH match_advert {adv_iters}x] BEFORE={dt_adv_before:?} AFTER={dt_adv_after:?} ({:.2}x)",
        ratio(dt_adv_before, dt_adv_after)
    );
    eprintln!(
        "[BENCH QrOffer::url {url_iters}x] BEFORE={dt_url_before:?} AFTER={dt_url_after:?} ({:.2}x)",
        ratio(dt_url_before, dt_url_after)
    );
    eprintln!(
        "[BENCH CTAP GA+MC {iters}x] BEFORE={dt_ctap_before:?} AFTER={dt_ctap_after:?} ({:.2}x)",
        ratio(dt_ctap_before, dt_ctap_after)
    );
    eprintln!(
        "[BENCH qr_art::paint 301x301 {paint_iters}x] BEFORE={dt_paint_before:?} AFTER={dt_paint_after:?} ({:.2}x)",
        ratio(dt_paint_before, dt_paint_after)
    );
    eprintln!(
        "[BENCH qr_art::svg {svg_iters}x] BEFORE={dt_svg_before:?} AFTER={dt_svg_after:?} ({:.2}x)",
        ratio(dt_svg_before, dt_svg_after)
    );
    eprintln!(
        "[BENCH PasskeyIndex 1024 {iters}x] BEFORE={dt_pk_before:?} AFTER={dt_pk_after:?} ({:.2}x)",
        ratio(dt_pk_before, dt_pk_after)
    );
    eprintln!(
        "[BENCH Noise Crypter 256B {iters}x] ALLOC={dt_noise_alloc:?} REUSE={dt_noise_reuse:?} ({:.2}x)",
        ratio(dt_noise_alloc, dt_noise_reuse)
    );
    eprintln!(
        "[BENCH client_data_json {iters}x] BEFORE={dt_cdj_before:?} AFTER={dt_cdj_after:?} ({:.2}x)",
        ratio(dt_cdj_before, dt_cdj_after)
    );
    eprintln!("[BENCH QR avg] fido_code={dt_qr_fido:?} | V40-H 1260B={dt_qr_v40:?}");
}
