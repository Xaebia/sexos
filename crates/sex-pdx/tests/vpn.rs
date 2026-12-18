// SPDX-License-Identifier: GPL-3.0-only
//! `sex_pdx::vpn` words and key parsing (megawave 6 lane P4).
use sex_pdx::vpn::*;

#[test]
fn keys_and_words() {
    let k = key_from_base64(b"AAECAwQFBgcICQoLDA0ODxAREhMUFRYXGBkaGxwdHh8=").unwrap();
    assert_eq!(k, core::array::from_fn::<u8, 32, _>(|i| i as u8));
    assert!(key_from_base64(b"AAECAwQFBgcICQoLDA0ODxAREhMUFRYXGBkaGxwdHh8").is_none());
    assert!(key_from_base64(b"AAECAwQFBgcICQoLDA0ODxAREhMUFRYXGBkaGxwdHh!=").is_none());
    // A real wg genkey output round-trips through 7-byte parts.
    let k = key_from_base64(b"yAnz5TF+lXXJte14tji3zlMNq+hd2rYUIgJBgB3fBmk=").unwrap();
    let mut back = [0u8; 32];
    for p in 0..KEY_PARTS as usize { let to = (p * 7 + 7).min(32); let w = bytes_word(&k[p * 7..to]); let mut b = [0u8; 7]; word_bytes(w, &mut b); back[p * 7..to].copy_from_slice(&b[..to - p * 7]); }
    assert_eq!(back, k);
    let s = State { phase: CONNECTED, held: 3, handshakes: 9, given: GIVEN_NEEDED };
    assert_eq!(State::of(s.word()), s);
    assert_eq!(endpoint_word([203, 0, 113, 7], 51820) >> 32, 51820);
    assert_eq!(address_words([10, 66, 0, 2], Some([10, 66, 0, 1])).1 >> 32, 1);
    assert!(BASE > 10, "VPN actions stay above Wi-Fi's");
}
