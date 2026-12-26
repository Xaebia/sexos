// SPDX-License-Identifier: GPL-3.0-only
//! Contextual Arabic positional shaping (`U+0600..U+06FF` -> Arabic Presentation
//! Forms-B / A isolated, initial, medial, final forms + mandatory Lam-Alef ligatures).
//!
//! Pure-Rust `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec::Vec;

const TATWEEL: u32 = 0x0640;
const ZWJ: u32 = 0x200D;
const LAM: u32 = 0x0644;

/// `(base, isolated, final, initial, medial)` sorted by `base`; `0` where the form does not exist.
const FORMS: [(u16, u16, u16, u16, u16); 76] = [
    (0x0621, 0xFE80, 0x0000, 0x0000, 0x0000), // HAMZA
    (0x0622, 0xFE81, 0xFE82, 0x0000, 0x0000), // ALEF WITH MADDA ABOVE
    (0x0623, 0xFE83, 0xFE84, 0x0000, 0x0000), // ALEF WITH HAMZA ABOVE
    (0x0624, 0xFE85, 0xFE86, 0x0000, 0x0000), // WAW WITH HAMZA ABOVE
    (0x0625, 0xFE87, 0xFE88, 0x0000, 0x0000), // ALEF WITH HAMZA BELOW
    (0x0626, 0xFE89, 0xFE8A, 0xFE8B, 0xFE8C), // YEH WITH HAMZA ABOVE
    (0x0627, 0xFE8D, 0xFE8E, 0x0000, 0x0000), // ALEF
    (0x0628, 0xFE8F, 0xFE90, 0xFE91, 0xFE92), // BEH
    (0x0629, 0xFE93, 0xFE94, 0x0000, 0x0000), // TEH MARBUTA
    (0x062A, 0xFE95, 0xFE96, 0xFE97, 0xFE98), // TEH
    (0x062B, 0xFE99, 0xFE9A, 0xFE9B, 0xFE9C), // THEH
    (0x062C, 0xFE9D, 0xFE9E, 0xFE9F, 0xFEA0), // JEEM
    (0x062D, 0xFEA1, 0xFEA2, 0xFEA3, 0xFEA4), // HAH
    (0x062E, 0xFEA5, 0xFEA6, 0xFEA7, 0xFEA8), // KHAH
    (0x062F, 0xFEA9, 0xFEAA, 0x0000, 0x0000), // DAL
    (0x0630, 0xFEAB, 0xFEAC, 0x0000, 0x0000), // THAL
    (0x0631, 0xFEAD, 0xFEAE, 0x0000, 0x0000), // REH
    (0x0632, 0xFEAF, 0xFEB0, 0x0000, 0x0000), // ZAIN
    (0x0633, 0xFEB1, 0xFEB2, 0xFEB3, 0xFEB4), // SEEN
    (0x0634, 0xFEB5, 0xFEB6, 0xFEB7, 0xFEB8), // SHEEN
    (0x0635, 0xFEB9, 0xFEBA, 0xFEBB, 0xFEBC), // SAD
    (0x0636, 0xFEBD, 0xFEBE, 0xFEBF, 0xFEC0), // DAD
    (0x0637, 0xFEC1, 0xFEC2, 0xFEC3, 0xFEC4), // TAH
    (0x0638, 0xFEC5, 0xFEC6, 0xFEC7, 0xFEC8), // ZAH
    (0x0639, 0xFEC9, 0xFECA, 0xFECB, 0xFECC), // AIN
    (0x063A, 0xFECD, 0xFECE, 0xFECF, 0xFED0), // GHAIN
    (0x0641, 0xFED1, 0xFED2, 0xFED3, 0xFED4), // FEH
    (0x0642, 0xFED5, 0xFED6, 0xFED7, 0xFED8), // QAF
    (0x0643, 0xFED9, 0xFEDA, 0xFEDB, 0xFEDC), // KAF
    (0x0644, 0xFEDD, 0xFEDE, 0xFEDF, 0xFEE0), // LAM
    (0x0645, 0xFEE1, 0xFEE2, 0xFEE3, 0xFEE4), // MEEM
    (0x0646, 0xFEE5, 0xFEE6, 0xFEE7, 0xFEE8), // NOON
    (0x0647, 0xFEE9, 0xFEEA, 0xFEEB, 0xFEEC), // HEH
    (0x0648, 0xFEED, 0xFEEE, 0x0000, 0x0000), // WAW
    (0x0649, 0xFEEF, 0xFEF0, 0xFBE8, 0xFBE9), // ALEF MAKSURA
    (0x064A, 0xFEF1, 0xFEF2, 0xFEF3, 0xFEF4), // YEH
    (0x0671, 0xFB50, 0xFB51, 0x0000, 0x0000), // ALEF WASLA
    (0x0677, 0xFBDD, 0x0000, 0x0000, 0x0000), // U WITH HAMZA ABOVE
    (0x0679, 0xFB66, 0xFB67, 0xFB68, 0xFB69), // TTEH
    (0x067A, 0xFB5E, 0xFB5F, 0xFB60, 0xFB61), // TTEHEH
    (0x067B, 0xFB52, 0xFB53, 0xFB54, 0xFB55), // BEEH
    (0x067E, 0xFB56, 0xFB57, 0xFB58, 0xFB59), // PEH
    (0x067F, 0xFB62, 0xFB63, 0xFB64, 0xFB65), // TEHEH
    (0x0680, 0xFB5A, 0xFB5B, 0xFB5C, 0xFB5D), // BEHEH
    (0x0683, 0xFB76, 0xFB77, 0xFB78, 0xFB79), // NYEH
    (0x0684, 0xFB72, 0xFB73, 0xFB74, 0xFB75), // DYEH
    (0x0686, 0xFB7A, 0xFB7B, 0xFB7C, 0xFB7D), // TCHEH
    (0x0687, 0xFB7E, 0xFB7F, 0xFB80, 0xFB81), // TCHEHEH
    (0x0688, 0xFB88, 0xFB89, 0x0000, 0x0000), // DDAL
    (0x068C, 0xFB84, 0xFB85, 0x0000, 0x0000), // DAHAL
    (0x068D, 0xFB82, 0xFB83, 0x0000, 0x0000), // DDAHAL
    (0x068E, 0xFB86, 0xFB87, 0x0000, 0x0000), // DUL
    (0x0691, 0xFB8C, 0xFB8D, 0x0000, 0x0000), // RREH
    (0x0698, 0xFB8A, 0xFB8B, 0x0000, 0x0000), // JEH
    (0x06A4, 0xFB6A, 0xFB6B, 0xFB6C, 0xFB6D), // VEH
    (0x06A6, 0xFB6E, 0xFB6F, 0xFB70, 0xFB71), // PEHEH
    (0x06A9, 0xFB8E, 0xFB8F, 0xFB90, 0xFB91), // KEHEH
    (0x06AD, 0xFBD3, 0xFBD4, 0xFBD5, 0xFBD6), // NG
    (0x06AF, 0xFB92, 0xFB93, 0xFB94, 0xFB95), // GAF
    (0x06B1, 0xFB9A, 0xFB9B, 0xFB9C, 0xFB9D), // NGOEH
    (0x06B3, 0xFB96, 0xFB97, 0xFB98, 0xFB99), // GUEH
    (0x06BA, 0xFB9E, 0xFB9F, 0x0000, 0x0000), // NOON GHUNNA
    (0x06BB, 0xFBA0, 0xFBA1, 0xFBA2, 0xFBA3), // RNOON
    (0x06BE, 0xFBAA, 0xFBAB, 0xFBAC, 0xFBAD), // HEH DOACHASHMEE
    (0x06C0, 0xFBA4, 0xFBA5, 0x0000, 0x0000), // HEH WITH YEH ABOVE
    (0x06C1, 0xFBA6, 0xFBA7, 0xFBA8, 0xFBA9), // HEH GOAL
    (0x06C5, 0xFBE0, 0xFBE1, 0x0000, 0x0000), // KIRGHIZ OE
    (0x06C6, 0xFBD9, 0xFBDA, 0x0000, 0x0000), // OE
    (0x06C7, 0xFBD7, 0xFBD8, 0x0000, 0x0000), // U
    (0x06C8, 0xFBDB, 0xFBDC, 0x0000, 0x0000), // YU
    (0x06C9, 0xFBE2, 0xFBE3, 0x0000, 0x0000), // KIRGHIZ YU
    (0x06CB, 0xFBDE, 0xFBDF, 0x0000, 0x0000), // VE
    (0x06CC, 0xFBFC, 0xFBFD, 0xFBFE, 0xFBFF), // FARSI YEH
    (0x06D0, 0xFBE4, 0xFBE5, 0xFBE6, 0xFBE7), // E
    (0x06D2, 0xFBAE, 0xFBAF, 0x0000, 0x0000), // YEH BARREE
    (0x06D3, 0xFBB0, 0xFBB1, 0x0000, 0x0000), // YEH BARREE WITH HAMZA ABOVE
];

#[inline]
fn lookup_forms(cp: u32) -> Option<(u16, u16, u16, u16)> {
    if !(0x0621..=0x06D3).contains(&cp) {
        return None;
    }
    FORMS
        .binary_search_by_key(&(cp as u16), |f| f.0)
        .ok()
        .map(|i| {
            let f = FORMS[i];
            (f.1, f.2, f.3, f.4)
        })
}

/// Returns `true` if `cp` is a transparent combining mark that does not break Arabic joining.
#[inline]
pub const fn is_transparent(cp: u32) -> bool {
    matches!(
        cp,
        0x0610..=0x061A
            | 0x064B..=0x065F
            | 0x0670
            | 0x06D6..=0x06DC
            | 0x06DF..=0x06E4
            | 0x06E7..=0x06E8
            | 0x06EA..=0x06ED
    )
}

/// Returns `true` when `ch` is an Arabic joining letter in the basic/extended Arabic block.
#[inline]
pub fn is_arabic_letter(ch: char) -> bool {
    let cp = ch as u32;
    cp == TATWEEL || lookup_forms(cp).is_some()
}

/// Fast pre-check: returns `true` if `text` contains any Arabic letters that may need contextual shaping.
#[inline]
pub fn needs_arabic_shaping(text: &str) -> bool {
    text.chars().any(is_arabic_letter)
}

#[inline]
fn joins_forward(cp: u32) -> bool {
    cp == TATWEEL || cp == ZWJ || lookup_forms(cp).is_some_and(|f| f.2 != 0)
}

#[inline]
fn joins_backward(cp: u32) -> bool {
    cp == TATWEEL || cp == ZWJ || lookup_forms(cp).is_some_and(|f| f.1 != 0)
}

/// Mandatory Lam-Alef ligature `(isolated, final)` for `alef_cp`.
#[inline]
const fn lam_alef_ligature(alef_cp: u32) -> Option<(u16, u16)> {
    match alef_cp {
        0x0622 => Some((0xFEF5, 0xFEF6)), // LAM WITH ALEF WITH MADDA ABOVE
        0x0623 => Some((0xFEF7, 0xFEF8)), // LAM WITH ALEF WITH HAMZA ABOVE
        0x0625 => Some((0xFEF9, 0xFEFA)), // LAM WITH ALEF WITH HAMZA BELOW
        0x0627 => Some((0xFEFB, 0xFEFC)), // LAM WITH ALEF
        _ => None,
    }
}

/// Shapes a single Arabic letter `cp` given its nearest non-transparent `before` and `after` scalars.
#[inline]
pub fn shape_char(before: u32, cp: u32, after: u32) -> char {
    let Some((iso, fin, ini, med)) = lookup_forms(cp) else {
        return char::from_u32(cp).unwrap_or('\u{FFFD}');
    };
    let back = joins_forward(before) && fin != 0;
    let fwd = joins_backward(after) && ini != 0;
    let pick = match (back, fwd) {
        (true, true) if med != 0 => med,
        (true, _) => fin,
        (false, true) => ini,
        _ => iso,
    };
    let out = if pick != 0 { pick as u32 } else { cp };
    char::from_u32(out).unwrap_or('\u{FFFD}')
}

/// Shapes all Arabic letters in logical `text` into Presentation Forms-B/A contextual forms
/// and Lam-Alef ligatures (`U+FEF5..=U+FEFC`), returning `(shaped_string, logical_byte_offsets)`.
///
/// The returned `Vec<usize>` has one entry per `char` in `shaped_string`, giving the byte offset
/// in `text` from which that shaped character originated (for Lam-Alef ligatures, Lam's offset).
pub fn shape_arabic_with_offsets(text: &str) -> (String, Vec<usize>) {
    if !needs_arabic_shaping(text) {
        let offsets = text.char_indices().map(|(i, _)| i).collect();
        return (String::from(text), offsets);
    }

    let raw: Vec<(usize, char)> = text.char_indices().collect();
    let n = raw.len();
    let mut out = String::with_capacity(text.len());
    let mut offsets = Vec::with_capacity(n);

    // Precompute previous non-transparent codepoint for each index (reset across newlines).
    let mut prev_non_trans = Vec::with_capacity(n);
    let mut prev_cp = 0u32;
    for &(_, ch) in &raw {
        let cp = ch as u32;
        if cp == 0x0A || cp == 0x0D {
            prev_non_trans.push(0);
            prev_cp = 0;
        } else {
            prev_non_trans.push(prev_cp);
            if !is_transparent(cp) {
                prev_cp = cp;
            }
        }
    }

    let mut i = 0;
    while i < n {
        let (byte_off, ch) = raw[i];
        let cp = ch as u32;

        // Check mandatory Lam-Alef ligature (skipping transparent marks between Lam and Alef).
        if cp == LAM {
            let mut j = i + 1;
            while j < n && is_transparent(raw[j].1 as u32) {
                j += 1;
            }
            if j < n {
                if let Some((lig_iso, lig_fin)) = lam_alef_ligature(raw[j].1 as u32) {
                    let lig = if joins_forward(prev_non_trans[i]) {
                        lig_fin
                    } else {
                        lig_iso
                    };
                    if let Some(c) = char::from_u32(lig as u32) {
                        out.push(c);
                        offsets.push(byte_off);
                    }
                    // Keep any transparent harakat that sat between Lam and Alef.
                    for &(m_off, m_ch) in &raw[(i + 1)..j] {
                        out.push(m_ch);
                        offsets.push(m_off);
                    }
                    i = j + 1;
                    continue;
                }
            }
        }

        if lookup_forms(cp).is_some() {
            let mut after = 0u32;
            let mut j = i + 1;
            while j < n {
                let ncp = raw[j].1 as u32;
                if ncp == 0x0A || ncp == 0x0D {
                    break;
                }
                if !is_transparent(ncp) {
                    after = ncp;
                    break;
                }
                j += 1;
            }
            out.push(shape_char(prev_non_trans[i], cp, after));
            offsets.push(byte_off);
        } else {
            out.push(ch);
            offsets.push(byte_off);
        }
        i += 1;
    }

    (out, offsets)
}

/// Shapes all Arabic letters in logical `text` into Presentation Forms-B/A contextual forms
/// and Lam-Alef ligatures (`U+FEF5..=U+FEFC`), keeping logical character order.
pub fn shape_arabic(text: &str) -> String {
    shape_arabic_with_offsets(text).0
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn shapes_arabic_positional_forms_isolated_initial_medial_final() {
        // مرحبا = م (ini) ر (fin) ح (ini) ب (med) ا (fin)
        let shaped = shape_arabic("مرحبا");
        let chars: Vec<char> = shaped.chars().collect();
        assert_eq!(
            chars,
            vec!['\u{FEE3}', '\u{FEAE}', '\u{FEA3}', '\u{FE92}', '\u{FE8E}']
        );

        // ك + ت + ب = كتب (ini, med, fin)
        let ktb = shape_arabic("كتب");
        assert_eq!(
            ktb.chars().collect::<Vec<_>>(),
            vec!['\u{FEDB}', '\u{FE98}', '\u{FE90}']
        );
    }

    #[test]
    fn shapes_lam_alef_ligatures_isolated_and_final() {
        // Isolated لا (Lam + Alef) -> U+FEFB
        assert_eq!(shape_arabic("لا"), "\u{FEFB}");
        // Final سلام (Seen-ini + Lam-Alef-final + Meem-iso) -> U+FEB3 + U+FEFC + U+FEE1
        let salam = shape_arabic("سلام");
        assert_eq!(
            salam.chars().collect::<Vec<_>>(),
            vec!['\u{FEB3}', '\u{FEFC}', '\u{FEE1}']
        );
        // Lam + Hamza-above Alef (لأ) and Hamza-below Alef (لإ) and Madda (لآ)
        assert_eq!(shape_arabic("لأ"), "\u{FEF7}");
        assert_eq!(shape_arabic("لإ"), "\u{FEF9}");
        assert_eq!(shape_arabic("لآ"), "\u{FEF5}");
        // Final forms after joining letter ب: بلا -> ب(ini) + لا(fin)
        assert_eq!(
            shape_arabic("بلا").chars().collect::<Vec<_>>(),
            vec!['\u{FE91}', '\u{FEFC}']
        );
    }

    #[test]
    fn joining_looks_across_harakat_transparent_marks() {
        // بِسْمِ: ب(ini) + kasra + س(med) + sukun + م(fin) + kasra
        let bismi = shape_arabic("بِسْمِ");
        assert_eq!(
            bismi.chars().collect::<Vec<_>>(),
            vec!['\u{FE91}', '\u{0650}', '\u{FEB4}', '\u{0652}', '\u{FEE2}', '\u{0650}']
        );
    }

    #[test]
    fn unicode_arabic_shaping_joining_classes_r_d_u_c_t() {
        // U (Non-joining): Hamza U+0621 stays isolated and never joins neighbours.
        assert_eq!(
            shape_arabic("بءب").chars().collect::<Vec<_>>(),
            vec!['\u{FE8F}', '\u{FE80}', '\u{FE8F}']
        );
        // R (Right-joining): Alef U+0627, Dal U+062F, Reh U+0631, Waw U+0648, Teh Marbuta U+0629
        // join backward only, never forward.
        for r_ch in ['\u{0622}', '\u{0623}', '\u{0624}', '\u{0625}', '\u{0627}', '\u{0629}', '\u{062F}', '\u{0630}', '\u{0631}', '\u{0632}', '\u{0648}'] {
            let mut s = String::from("ب");
            s.push(r_ch);
            s.push('ب');
            let shaped: Vec<char> = shape_arabic(&s).chars().collect();
            assert_eq!(shaped[0], '\u{FE91}', "Beh before {r_ch:?} takes initial");
            assert_ne!(shaped[1], r_ch, "{r_ch:?} takes final Presentation Form");
            assert_eq!(shaped[2], '\u{FE8F}', "Beh after right-joining {r_ch:?} stays isolated");
        }
        // D (Dual-joining): Beh U+0628, Seen U+0633, Ain U+0639, Kaf U+0643, Lam U+0644, Meem U+0645, Yeh U+064A
        assert_eq!(
            shape_arabic("سعك").chars().collect::<Vec<_>>(),
            vec!['\u{FEB3}', '\u{FECC}', '\u{FEDA}']
        );
        // C (Join-causing): Tatweel U+0640 joins both ways without being replaced by a letterform.
        assert_eq!(
            shape_arabic("ب\u{0640}ب").chars().collect::<Vec<_>>(),
            vec!['\u{FE91}', '\u{0640}', '\u{FE90}']
        );
        // T (Transparent): harakat/marks in ArabicShaping.txt never break joining or Lam-Alef.
        for mark in ['\u{0610}', '\u{064B}', '\u{0651}', '\u{0652}', '\u{0670}', '\u{06D6}'] {
            assert!(is_transparent(mark as u32));
            let s = alloc::format!("ل{mark}ا");
            let shaped: Vec<char> = shape_arabic(&s).chars().collect();
            assert_eq!(shaped, vec!['\u{FEFB}', mark], "Lam-Alef across T mark {mark:?}");
        }
    }

    #[test]
    fn zwj_and_zwnj_contextual_joining_and_lam_alef_interaction() {
        // ZWJ (U+200D, Joining_Type=C) forces initial, medial, and final contextual forms.
        assert_eq!(shape_arabic("ب\u{200D}"), "\u{FE91}\u{200D}");
        assert_eq!(shape_arabic("\u{200D}ب\u{200D}"), "\u{200D}\u{FE92}\u{200D}");
        assert_eq!(shape_arabic("\u{200D}ب"), "\u{200D}\u{FE90}");
        // ZWJ between Lam and Alef prevents mandatory ligature (matches HarfBuzz: Lam-ini + ZWJ + Alef-fin).
        assert_eq!(
            shape_arabic("ل\u{200D}ا").chars().collect::<Vec<_>>(),
            vec!['\u{FEDF}', '\u{200D}', '\u{FE8E}']
        );

        // ZWNJ (U+200C, Joining_Type=U) breaks joining on both sides and suppresses Lam-Alef.
        assert_eq!(
            shape_arabic("ب\u{200C}ا").chars().collect::<Vec<_>>(),
            vec!['\u{FE8F}', '\u{200C}', '\u{FE8D}']
        );
        assert_eq!(
            shape_arabic("ب\u{200C}ي").chars().collect::<Vec<_>>(),
            vec!['\u{FE8F}', '\u{200C}', '\u{FEF1}']
        );
        assert_eq!(
            shape_arabic("ل\u{200C}ا").chars().collect::<Vec<_>>(),
            vec!['\u{FEDD}', '\u{200C}', '\u{FE8D}']
        );
    }

    #[test]
    fn all_four_lam_alef_forms_and_harfbuzz_reference_strings() {
        // All 4 Lam-Alef pairs in both isolated and final (post-joining) positions:
        // Verified against `hb-shape --no-positions --no-clusters NotoSansArabic-Regular.ttf`.
        let cases: &[(&str, &[char])] = &[
            ("لا", &['\u{FEFB}']),
            ("بلا", &['\u{FE91}', '\u{FEFC}']),
            ("لأ", &['\u{FEF7}']),
            ("بلأ", &['\u{FE91}', '\u{FEF8}']),
            ("لإ", &['\u{FEF9}']),
            ("بلإ", &['\u{FE91}', '\u{FEFA}']),
            ("لآ", &['\u{FEF5}']),
            ("بلآ", &['\u{FE91}', '\u{FEF6}']),
            // Full HarfBuzz reference words:
            (
                "العربية",
                &['\u{FE8D}', '\u{FEDF}', '\u{FECC}', '\u{FEAE}', '\u{FE91}', '\u{FEF4}', '\u{FE94}'],
            ),
            (
                "الإعدادات",
                &['\u{FE8D}', '\u{FEF9}', '\u{FECB}', '\u{FEAA}', '\u{FE8D}', '\u{FEA9}', '\u{FE8D}', '\u{FE95}'],
            ),
        ];
        for (input, expected_logical) in cases {
            let shaped: Vec<char> = shape_arabic(input).chars().collect();
            assert_eq!(shaped.as_slice(), *expected_logical, "logical shaping for {input}");

            // Visual RTL order matches HarfBuzz left-to-right glyph sequence.
            let visual: Vec<char> = crate::bidi_layout::shape_and_reorder_bidi(
                input,
                crate::bidi_layout::BaseDirection::Rtl,
            )
            .chars()
            .collect();
            let mut expected_visual = expected_logical.to_vec();
            expected_visual.reverse();
            assert_eq!(visual, expected_visual, "HarfBuzz visual order for {input}");
        }
    }
}
