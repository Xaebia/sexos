// SPDX-License-Identifier: GPL-3.0-only
//! Browser WebAuthn CTAP2 bridge (`navigator.credentials.create` / `.get` -> `Shell` -> `SexUSB`).
//! Computes canonical W3C `CollectedClientData` JSON and its real 32-byte SHA-256
//! `clientDataHash` via `sex_web::webauthn` before staging all 32 bytes over PDX.

use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;
use sex_web::webauthn::{validate_rp_id, ClientDataType, CollectedClientData};

fn decode_b64(s: &str) -> Option<Vec<u8>> {
    fn val(b: u8) -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(b - b'a' + 26),
            b'0'..=b'9' => Some(b - b'0' + 52),
            b'+' | b'-' => Some(62),
            b'/' | b'_' => Some(63),
            _ => None,
        }
    }
    let clean: Vec<u8> = s.bytes().filter(|&b| b != b'=').collect();
    if clean.is_empty() || clean.len() % 4 == 1 {
        return None;
    }
    let mut out = Vec::with_capacity((clean.len() * 3) / 4);
    for chunk in clean.chunks(4) {
        let a = val(chunk[0])?;
        let b = val(chunk[1])?;
        out.push((a << 2) | (b >> 4));
        if chunk.len() >= 3 {
            let c = val(chunk[2])?;
            out.push((b << 4) | (c >> 2));
            if chunk.len() == 4 {
                let d = val(chunk[3])?;
                out.push((c << 6) | d);
            }
        }
    }
    Some(out)
}

fn secure_origin(url: &str) -> Option<String> {
    let u = sex_fetch::Url::parse(url).ok()?;
    if u.secure {
        Some(alloc::format!("https://{}", u.host))
    } else if u.host == "localhost" || u.host == "127.0.0.1" {
        Some(alloc::format!("http://{}", u.host))
    } else {
        None
    }
}

fn fnv64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

pub fn hook(page_url: &str) -> Rc<dyn Fn(u64, &[&str]) -> Option<String>> {
    let page_origin = secure_origin(page_url);
    Rc::new(move |_owner, args| {
        let Some(ref fallback_origin) = page_origin else {
            return Some(String::from("!WebAuthn requires a secure (HTTPS or localhost) origin."));
        };
        let verb = *args.first()?;
        let rp_id_arg = args.get(1).copied().unwrap_or("");
        let origin_arg = args.get(2).copied().filter(|s| !s.is_empty() && *s != "null")
            .unwrap_or(fallback_origin.as_str());
        if validate_rp_id(origin_arg, (!rp_id_arg.is_empty()).then_some(rp_id_arg)).is_err()
            && !fallback_origin.ends_with("127.0.0.1")
        {
            return Some(String::from("!WebAuthn RP ID does not match secure origin."));
        }
        let Some(challenge) = args.get(3).and_then(|s| decode_b64(s)).filter(|c| !c.is_empty()) else {
            return Some(String::from("!WebAuthn challenge missing or invalid."));
        };
        let user_bytes = args.get(4).and_then(|s| decode_b64(s)).unwrap_or_default();
        let user_seed = fnv64(&user_bytes);
        let typ = match verb {
            "create" => ClientDataType::Create,
            "get" => ClientDataType::Get,
            _ => return Some(String::from("!Unsupported WebAuthn operation.")),
        };
        let client_data = CollectedClientData::new(typ, challenge, origin_arg, false);
        let client_data_hash = client_data.sha256_hash();

        #[cfg(all(target_arch = "x86_64", target_os = "none"))]
        {
            let Some(st) = sex_pdx::usb_auth::query_fido() else {
                return Some(String::from("!No FIDO2 CTAP2 security key attached."));
            };
            if !st.present || !st.supports_cbor {
                return Some(String::from("!FIDO2 security key does not support CTAP2 CBOR."));
            }
            let ok = match verb {
                "create" => sex_pdx::usb_auth::fido_make_credential(&client_data_hash, user_seed),
                "get" => sex_pdx::usb_auth::fido_get_assertion(&client_data_hash),
                _ => None,
            };
            if ok.is_some() {
                sex_pdx::serial_record!(
                    "[web.webauthn] verb={} rp={} hash0={:02x}{:02x} ok=1",
                    verb, rp_id_arg, client_data_hash[0], client_data_hash[1]
                );
                let tag = u32::from_le_bytes([
                    client_data_hash[0], client_data_hash[1], client_data_hash[2], client_data_hash[3],
                ]);
                Some(alloc::format!("ctap2-{verb}-{tag:08x}"))
            } else {
                Some(String::from("!FIDO2 CTAP2 request failed or timed out."))
            }
        }
        #[cfg(not(all(target_arch = "x86_64", target_os = "none")))]
        {
            let _ = (rp_id_arg, user_seed, client_data_hash);
            Some(String::from("!No FIDO2 CTAP2 security key attached."))
        }
    })
}
