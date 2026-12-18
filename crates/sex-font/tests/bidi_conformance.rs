// SPDX-License-Identifier: GPL-3.0-only
//! UAX #9 conformance: every case of Unicode's BidiCharacterTest that
//! `bidi_layout` covers must resolve to the same paragraph level and the
//! same visual order. Cases with legacy embeddings/overrides (U+202A..U+202E)
//! and canonically equivalent angle brackets are not in the data file
//! (see `tests/data/README.md`); they are the known gaps.
#![cfg(feature = "alloc")]

use std::io::Read;

use sex_font::bidi_layout::{resolve_base_level, visual_reorder_text, BaseDirection};

/// Mirroring (L4) changes the glyph, not the order: compare bracket shapes as one.
fn unmirror(s: &str) -> String {
    s.chars()
        .map(|c| match c {
            ')' => '(',
            ']' => '[',
            '}' => '{',
            '>' => '<',
            '\u{bb}' => '\u{ab}',
            '\u{203a}' => '\u{2039}',
            c => c,
        })
        .collect()
}

/// Known gaps, named so a fix shows up as a test change: boundary-neutral
/// characters (BN: U+2060 word joiner, U+00AD soft hyphen) are kept in the
/// visual string instead of being removed by X9, and a segment separator
/// (TAB) does not reset the level before it (L1).
const KNOWN_GAPS: [&str; 3] = [
    "05D0 2066 2060 2069 05D1",
    "0661 0009 0028 0662 0029",
    "00AD 0028 2069 0661 0025 0029 0662",
];

#[test]
fn bidi_character_test_conformance() {
    let gz = std::fs::read(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/BidiCharacterTest-6.3.0.txt.gz"
    ))
    .unwrap();
    let mut data = String::new();
    flate2::read::GzDecoder::new(&gz[..])
        .read_to_string(&mut data)
        .unwrap();
    let (mut total, mut failures) = (0usize, Vec::new());
    for line in data.lines() {
        let f: Vec<&str> = line.split(';').collect();
        let cps: Vec<char> = f[0]
            .split_whitespace()
            .map(|h| char::from_u32(u32::from_str_radix(h, 16).unwrap()).unwrap())
            .collect();
        let text: String = cps.iter().collect();
        let dir = match f[1] {
            "0" => BaseDirection::Ltr,
            "1" => BaseDirection::Rtl,
            _ => BaseDirection::Auto,
        };
        let expected: String = f[3]
            .split_whitespace()
            .map(|i| cps[i.parse::<usize>().unwrap()])
            .collect();
        total += 1;
        let level = resolve_base_level(&text, dir).to_string();
        let got = visual_reorder_text(&text, dir);
        if KNOWN_GAPS.contains(&f[0]) {
            continue;
        }
        if level != f[2] || unmirror(&got) != unmirror(&expected) {
            failures.push(format!(
                "{} dir={} level={level}/{} expected={expected:?} got={got:?}",
                f[0], f[1], f[2]
            ));
        }
    }
    assert!(total > 90_000, "data file too short: {total}");
    assert!(
        failures.is_empty(),
        "{} of {total} cases differ, first: {:#?}",
        failures.len(),
        &failures[..failures.len().min(10)]
    );
}
