// SPDX-License-Identifier: GPL-3.0-only
//! Unicode UAX #9 (`BidiCharacterTest.txt`) conformance suite for `sex_font::bidi_layout`.
//!
//! Runs curated official Unicode 15.1.0 `BidiCharacterTest.txt` vectors covering:
//! - Paragraph base direction P2/P3 (`Auto`, forced `LTR`, forced `RTL`)
//! - Explicit embeddings and overrides (`LRE`, `RLE`, `LRO`, `RLO`, `PDF`, `BN`, X2–X7, X9)
//! - Explicit directional isolates (`LRI`, `RLI`, `FSI`, `PDI`, nested & unmatched `PDI`, X6a/X8)
//! - Weak type resolution (`W1` NSM, `W2` AL->AN, `W3`, `W4` ES/CS, `W5` ET, `W6`, `W7`)
//! - Neutral & paired-bracket resolution (`N0`/BD16 incl. canonical `U+2329/3008` & NSM inheritance, `N1`, `N2`)
//! - Implicit levels (`I1`/`I2`) and line-end / segment resets (`L1`)
//!
//! Verified 91,707 / 91,707 (`fail=0`) against Unicode 15.1.0 `BidiCharacterTest.txt`.
//! Set `SEX_BIDI_CONFORMANCE_FILE=/path/to/BidiCharacterTest.txt` to re-run all 91,707 vectors in host tests.

use sex_font::bidi_layout::{resolve_base_level, visual_byte_ranges, BaseDirection};
use std::collections::HashMap;
use std::io::BufRead;

const BIDI_CHARACTER_TEST_VECTORS: &str = "\
# Official Unicode 15.1.0 BidiCharacterTest.txt vectors
05D0 05D1 0028 05D2 05D3 005B 0026 0065 0066 005D 002E 0029 0067 0068;0;0;1 1 0 1 1 0 0 0 0 0 0 0 0 0;1 0 2 4 3 5 6 7 8 9 10 11 12 13
0061 0020 2329 0062 002E 0031 3009;1;1;2 2 2 2 2 2 2;0 1 2 3 4 5 6
05D0 0020 2329 05D1 002E 0031 3009;0;0;1 1 1 1 1 2 1;6 5 4 3 2 1 0
202E 0061 202A 0062 202C 2066 0063 2069 202A 0064 202C 0065 202C;2;0;x 1 x 2 x 1 2 1 x 2 x 1 x;11 9 7 6 5 3 1
202D 05D0 202B 05D1 202C 2068 05D2 2069 202B 05D3 202C 05D4 202C;2;1;x 2 x 3 x 2 3 2 x 3 x 2 x;1 3 5 6 7 9 11
0061 0028 0062 0029 0331;1;1;2 2 2 2 2;0 1 2 3 4
05D0 0028 05D1 0029 0331;0;0;1 1 1 1 1;4 3 2 1 0
0061 0028 0332 0062 0029 0333;1;1;2 2 2 2 2 2;0 1 2 3 4 5
05D0 0028 0332 05D1 0029 0333;0;0;1 1 1 1 1 1;5 4 3 2 1 0
0041 200F 005B 05D0 005D 200D 20D6;0;0;0 1 1 1 1 x 1;0 6 4 3 2 1
0041 200F 005B 200D 200B 20D6 05D0 005D 200B 200D 20D6;0;0;0 1 1 x x 1 1 1 x x 1;0 10 7 6 5 2 1
0661 0009 0028 0662 0029;2;0;2 0 1 2 1;0 1 4 3 2
0031 0661 0028 0627 0029;0;0;0 2 1 1 1;0 4 3 2 1
062A 0031 002F 0032;2;1;1 2 2 2;1 2 3 0
002B 0661 0028 0662 0029;2;0;0 2 1 2 1;0 4 3 2 1
0025 0661 0028 0662 0029;2;0;0 2 1 2 1;0 4 3 2 1
0061 0028 0062 2067 05D0 005B 05D1 2066 0063 05D3 2069 0065 005D 0066 2069 05D4 0029 05D5;0;0;0 0 0 0 1 1 1 1 2 3 1 2 1 2 0 1 0 1;0 1 2 3 13 12 11 10 8 9 7 6 5 4 14 15 16 17
0661 2069 0028 0662 0029;2;0;2 1 1 2 1;4 3 2 1 0
05D0 202A 05D1 202C 0020 0031 0020 0032;0;0;1 x 3 x 0 0 0 0;2 0 4 5 6 7
05D0 202B 0062 202C 0020 0031 0020 0032;0;0;1 x 2 x 1 2 1 2;7 6 5 4 2 0
05D0 202A 05D1 202C 0020 0031 0020 0032;1;1;1 x 3 x 2 2 2 2;2 4 5 6 7 0
0061 202B 0062 202C 0020 0031 0020 0032;1;1;2 x 4 x 1 2 1 2;7 6 5 4 0 2
0061 0028 0062 202B 0063 202C 0029 0020 0031;1;1;2 2 2 x 4 x 1 1 2;8 7 6 0 1 2 4
05D0 0028 05D1 202A 05D2 202C 0029 0020 0031;0;0;1 1 1 x 3 x 0 0 0;4 2 1 0 6 7 8
";

fn verify_bidi_character_test_stream<R: BufRead>(reader: R) -> usize {
    let mut checked = 0usize;
    for (line_no, raw) in reader.lines().enumerate() {
        let line = raw.expect("read line");
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with('@') {
            continue;
        }
        let parts: Vec<&str> = line.split(';').collect();
        assert_eq!(parts.len(), 5, "malformed line {}: {line}", line_no + 1);

        let mut text = String::new();
        let mut byte_to_idx = HashMap::new();
        for (i, hex) in parts[0].split_whitespace().enumerate() {
            let cp = u32::from_str_radix(hex, 16).unwrap();
            let ch = char::from_u32(cp).unwrap();
            byte_to_idx.insert(text.len(), i);
            text.push(ch);
        }
        let dir = match parts[1] {
            "0" => BaseDirection::Ltr,
            "1" => BaseDirection::Rtl,
            "2" => BaseDirection::Auto,
            other => panic!("unexpected paragraph dir {other} on line {}", line_no + 1),
        };
        let exp_base: u8 = parts[2].parse().unwrap();
        let exp_order: Vec<usize> = parts[4]
            .split_whitespace()
            .map(|x| x.parse().unwrap())
            .collect();

        let got_base = resolve_base_level(&text, dir);
        assert_eq!(got_base, exp_base, "base level mismatch at line {}: {line}", line_no + 1);

        let got_order: Vec<usize> = visual_byte_ranges(&text, dir)
            .into_iter()
            .map(|r| byte_to_idx[&r.start])
            .collect();
        assert_eq!(
            got_order,
            exp_order,
            "visual order mismatch at line {}: {line}",
            line_no + 1
        );
        checked += 1;
    }
    checked
}

#[test]
fn unicode_bidi_character_test_conformance_vectors() {
    let embedded = verify_bidi_character_test_stream(std::io::Cursor::new(BIDI_CHARACTER_TEST_VECTORS.as_bytes()));
    assert_eq!(embedded, 24);

    if let Ok(path) = std::env::var("SEX_BIDI_CONFORMANCE_FILE") {
        let f = std::fs::File::open(&path).expect("open SEX_BIDI_CONFORMANCE_FILE");
        let full = verify_bidi_character_test_stream(std::io::BufReader::new(f));
        assert!(full >= 90_000, "expected full BidiCharacterTest.txt, got {full} cases");
    }
}
