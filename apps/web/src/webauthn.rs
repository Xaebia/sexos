// SPDX-License-Identifier: GPL-3.0-only
//! Browser WebAuthn CTAP2 bridge (`navigator.credentials.create` / `.get` -> `Shell` -> `SexUSB`).

use alloc::rc::Rc;
use alloc::string::String;

fn secure_origin(url: &str) -> bool {
    let Ok(u) = sex_fetch::Url::parse(url) else { return false };
    u.secure || u.host == "localhost" || u.host == "127.0.0.1"
}

fn hash_str(s: &str) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in s.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

pub fn hook(page_url: &str) -> Rc<dyn Fn(u64, &[&str]) -> Option<String>> {
    let secure = secure_origin(page_url);
    Rc::new(move |_owner, args| {
        if !secure {
            return Some(String::from("!WebAuthn requires a secure (HTTPS or localhost) origin."));
        }
        let verb = *args.first()?;
        let rp_id = args.get(1).copied().unwrap_or("");
        let challenge_seed = hash_str(args.get(2).copied().unwrap_or("0")) ^ hash_str(rp_id);
        let user_seed = hash_str(args.get(3).copied().unwrap_or("0"));

        #[cfg(all(target_arch = "x86_64", target_os = "none"))]
        {
            let Some(st) = sex_pdx::usb_auth::query_fido() else {
                return Some(String::from("!No FIDO2 CTAP2 security key attached."));
            };
            if !st.present || !st.supports_cbor {
                return Some(String::from("!FIDO2 security key does not support CTAP2 CBOR."));
            }
            let sub = match verb {
                "create" => sex_pdx::usb_auth::FIDO_MAKE_CREDENTIAL,
                "get" => sex_pdx::usb_auth::FIDO_GET_ASSERTION,
                _ => return Some(String::from("!Unsupported WebAuthn operation.")),
            };
            if sex_pdx::usb_auth::fido_request(sub, challenge_seed, user_seed).is_some() {
                sex_pdx::serial_record!(
                    "[web.webauthn] verb={} rp={} ok=1",
                    verb, rp_id
                );
                Some(alloc::format!("ctap2-{verb}-{:08x}", challenge_seed as u32))
            } else {
                Some(String::from("!FIDO2 CTAP2 request failed or timed out."))
            }
        }
        #[cfg(not(all(target_arch = "x86_64", target_os = "none")))]
        {
            let _ = (verb, rp_id, challenge_seed, user_seed);
            Some(String::from("!No FIDO2 CTAP2 security key attached."))
        }
    })
}
