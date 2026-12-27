// SPDX-License-Identifier: GPL-3.0-only
//! `arabic_shaping` against the Unicode joining types (ArabicShaping.txt):
//! every letter it shapes must join the way Unicode says (D dual, R right,
//! U none), transparent marks must not break joining, ZWNJ must break it,
//! ZWJ must keep it, and Lam-Alef must make the mandatory ligature.
#![cfg(feature = "alloc")]

use std::collections::BTreeMap;

use sex_font::arabic_shaping::{shape_arabic, shape_char};

const BEH: u32 = 0x0628;

fn joining_types() -> BTreeMap<u32, char> {
    let data = include_str!("data/ArabicShaping-19.0.0.txt");
    let mut map = BTreeMap::new();
    for line in data.lines() {
        let line = line.split('#').next().unwrap().trim();
        if line.is_empty() {
            continue;
        }
        let f: Vec<&str> = line.split(';').map(str::trim).collect();
        let cp = u32::from_str_radix(f[0], 16).unwrap();
        map.insert(cp, f[2].chars().next().unwrap());
    }
    map
}

/// How `shape_char` treats `cp`: (has a final form, has an initial form).
fn behaviour(cp: u32) -> Option<(bool, bool)> {
    let iso = shape_char(0, cp, 0);
    if iso as u32 == cp {
        return None; // not shaped at all
    }
    let fin = shape_char(BEH, cp, 0) != iso;
    let ini = shape_char(0, cp, BEH) != iso;
    Some((fin, ini))
}

#[test]
fn shaped_letters_join_as_unicode_says() {
    let types = joining_types();
    let mut checked = 0;
    for cp in 0x0600..=0x06FF {
        let Some((fin, ini)) = behaviour(cp) else {
            continue;
        };
        let jt = types.get(&cp).copied().unwrap_or('U');
        let want = match jt {
            'D' => (true, true),
            'R' => (true, false),
            _ => (false, false),
        };
        // A shaper built on presentation forms can only use the forms Unicode encoded (U+0677
        // and U+06BA, for example, lack some), so it may join on fewer sides than the joining
        // type says, but never on more. The basic letters U+0620..U+064A have every form.
        if (0x0620..=0x064A).contains(&cp) {
            assert_eq!((fin, ini), want, "U+{cp:04X} joining type {jt}");
        } else {
            assert!(
                fin <= want.0 && ini <= want.1,
                "U+{cp:04X} joining type {jt} but joins {:?}",
                (fin, ini)
            );
        }
        checked += 1;
    }
    assert!(checked >= 70, "only {checked} letters shaped");
}

#[test]
fn every_basic_arabic_letter_is_shaped() {
    let types = joining_types();
    // U+0620..U+064A all have Presentation Forms-B, except these four which Unicode never gave
    // presentation forms (U+0620 KASHMIRI YEH, U+063B..U+063F Farsi/Keheh variants).
    let no_forms = [0x0620, 0x063B, 0x063C, 0x063D, 0x063E, 0x063F];
    for cp in 0x0620..=0x064A {
        if no_forms.contains(&cp) || cp == 0x0640 {
            continue;
        }
        let jt = types.get(&cp).copied().unwrap_or('U');
        if matches!(jt, 'D' | 'R') {
            assert!(behaviour(cp).is_some(), "U+{cp:04X} ({jt}) is not shaped");
        }
    }
}

#[test]
fn transparent_marks_do_not_break_joining() {
    let types = joining_types();
    let initial_beh = shape_char(0, BEH, BEH);
    for (&cp, &jt) in types.range(0x064B..=0x065F) {
        if jt != 'T' {
            continue;
        }
        let text: String = [BEH, cp, BEH]
            .iter()
            .map(|&c| char::from_u32(c).unwrap())
            .collect();
        let shaped = shape_arabic(&text);
        assert_eq!(
            shaped.chars().next(),
            Some(initial_beh),
            "mark U+{cp:04X} broke joining"
        );
    }
}

#[test]
fn zwnj_breaks_and_zwj_keeps_joining() {
    let iso_beh = shape_char(0, BEH, 0);
    let ini_beh = shape_char(0, BEH, BEH);
    let broken = shape_arabic("\u{0628}\u{200C}\u{0628}");
    assert_eq!(broken.chars().next(), Some(iso_beh));
    assert_eq!(broken.chars().last(), Some(iso_beh));
    let kept = shape_arabic("\u{0628}\u{200D}");
    assert_eq!(kept.chars().next(), Some(ini_beh));
}

#[test]
fn lam_alef_makes_the_mandatory_ligature() {
    for (alef, iso, fin) in [
        (0x0622, 0xFEF5, 0xFEF6),
        (0x0623, 0xFEF7, 0xFEF8),
        (0x0625, 0xFEF9, 0xFEFA),
        (0x0627, 0xFEFB, 0xFEFC),
    ] {
        let alone: String = [0x0644, alef]
            .iter()
            .map(|&c| char::from_u32(c).unwrap())
            .collect();
        assert_eq!(
            shape_arabic(&alone).chars().collect::<Vec<_>>(),
            vec![char::from_u32(iso).unwrap()]
        );
        let joined: String = [BEH, 0x0644, alef]
            .iter()
            .map(|&c| char::from_u32(c).unwrap())
            .collect();
        assert_eq!(shape_arabic(&joined).chars().last(), char::from_u32(fin));
    }
}
