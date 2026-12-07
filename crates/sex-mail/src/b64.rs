// SPDX-License-Identifier: GPL-3.0-only
//! Standard padded base64 (SASL, MIME).
use alloc::string::String;
use alloc::vec::Vec;

pub fn encode(data: &[u8]) -> String {
    use base64::Engine;
    base64::engine::general_purpose::STANDARD.encode(data)
}

/// Decodes, skipping whitespace (MIME bodies are wrapped at 76 columns).
pub fn decode(s: &[u8]) -> Option<Vec<u8>> {
    use base64::engine::{DecodePaddingMode, GeneralPurpose, GeneralPurposeConfig};
    use base64::{alphabet::STANDARD, Engine};
    const ENGINE: GeneralPurpose = GeneralPurpose::new(
        &STANDARD,
        GeneralPurposeConfig::new()
            .with_decode_padding_mode(DecodePaddingMode::Indifferent)
            .with_decode_allow_trailing_bits(true),
    );
    let cleaned: Vec<u8> = s
        .iter()
        .copied()
        .filter(|c| !c.is_ascii_whitespace())
        .take_while(|&c| c != b'=')
        .collect();
    ENGINE.decode(&cleaned).ok()
}

#[cfg(test)]
mod tests {
    #[test]
    fn vectors() {
        assert_eq!(super::encode(b"foobar"), "Zm9vYmFy");
        assert_eq!(super::encode(b"fo"), "Zm8=");
        assert_eq!(super::decode(b"Zm9v\r\nYmE=").unwrap(), b"fooba");
    }
}
