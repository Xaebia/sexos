// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! The layouts, one per country or design, written row by row as on the keyboard.
//!
//! Each row lists its keys left to right, separated by one space. A key lists what
//! it types at each level: plain, Shift, AltGr, Shift+AltGr. A combining mark
//! (U+0300..U+036F) at a level makes that level a dead key: `"\u{301}"` is a dead
//! acute. Positions follow the usual names (TLDE AE01..AE12 / AD01..AD12 /
//! AC01..AC11 BKSL / LSGT AB01..AB10); the key codes are in [`ROW_CODES`].
//! The characters each country expects were checked against its national
//! standard layout; the files are our own data, not copied from any keymap source.

/// Which key codes (PS/2 set 1, as Input delivers them) each row's keys are.
pub const ROW_CODES: [&[u8]; 4] = [
    &[0x29, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0A, 0x0B, 0x0C, 0x0D],
    &[0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18, 0x19, 0x1A, 0x1B],
    &[0x1E, 0x1F, 0x20, 0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28, 0x2B],
    &[0x56, 0x2C, 0x2D, 0x2E, 0x2F, 0x30, 0x31, 0x32, 0x33, 0x34, 0x35],
];

pub struct Def {
    /// Short name, as a person picks it: `de`, `us-dvorak`.
    pub name: &'static str,
    /// Two or three letters for the panel.
    pub label: &'static str,
    pub title: &'static str,
    pub rows: [&'static str; 4],
}

const US_R0: &str = "`~ 1! 2@ 3# 4$ 5% 6^ 7& 8* 9( 0) -_ =+";
const US_R1: &str = "qQ wW eE rR tT yY uU iI oO pP [{ ]}";
const US_R2: &str = "aA sS dD fF gG hH jJ kK lL ;: '\" \\|";
const US_R3: &str = "<> zZ xX cC vV bB nN mM ,< .> /?";
const NORDIC_R3: &str = "<>| zZ xX cC vV bB nN mMµ ,; .: -_";

pub static ALL: [Def; 26] = [
    Def { name: "us", label: "US", title: "English (US)", rows: [US_R0, US_R1, US_R2, US_R3] },
    Def {
        name: "us-intl", label: "USI", title: "English (US, international)",
        rows: [
            "\u{300}\u{303}`~ 1!¡¹ 2@² 3#³ 4$¤£ 5%€ 6\u{302}¼ 7&½ 8*¾ 9(‘ 0)’ -_¥ =+×÷",
            "qQäÄ wWåÅ eEéÉ rR® tTþÞ yYüÜ uUúÚ iIíÍ oOóÓ pPöÖ [{« ]}»",
            "aAáÁ sSß§ dDðÐ fF gG hH jJ kK lLøØ ;:¶° \u{301}\u{308}´¨ \\|¬¦",
            "<>\\| zZæÆ xX cC©¢ vV bB nNñÑ mMµ ,<çÇ .> /?¿",
        ],
    },
    Def {
        name: "gb", label: "GB", title: "English (UK)",
        rows: [
            "`¬¦ 1!¹ 2\"² 3£³ 4$€ 5%½ 6^¾ 7&{ 8*[ 9(] 0)} -_\\ =+",
            "qQ@ wW eEé rR tT yY uUú iIí oOó pP [{ ]}",
            "aAá sS dD fF gG hH jJ kK lL ;: '@ #~",
            "\\| zZ xX cC vV bB nN mM ,< .> /?",
        ],
    },
    Def {
        name: "de", label: "DE", title: "German",
        rows: [
            "\u{302}°′″ 1!¹¡ 2\"²⅛ 3§³£ 4$¼¤ 5%½⅜ 6&¬⅝ 7/{⅞ 8([™ 9)]± 0=}° ß?\\¿ \u{301}\u{300}\u{327}\u{328}",
            "qQ@Ω wWłŁ eE€€ rR¶® tTŧŦ zZ←¥ uU↓↑ iI→ı oOøØ pPþÞ üÜ\u{308}\u{30a} +*~¯",
            "aAæÆ sSſẞ dDðÐ fFđª gGŋŊ hHħĦ jJ\u{323}\u{307} kKĸ& lLłŁ öÖ\u{30b}\u{323} äÄ\u{302}\u{30c} #'’\u{306}",
            "<>| yY»› xX«‹ cC¢© vV„‚ bB“‘ nN”’ mMµº ,;·× .:…÷ -_–—",
        ],
    },
    Def {
        name: "fr", label: "FR", title: "French (AZERTY)",
        rows: [
            "²~¬ &1\u{30c}˛ é2~É \"3#˘ '4{— (5[– -6|„ è7`È _8\\™ ç9^Ç à0@À )°]≠ =+}±",
            "aAæÆ zZâÂ eE€¢ rRêÊ tTþÞ yYÿŸ uUûÛ iIîÎ oOœŒ pPôÔ \u{302}\u{308}\u{303}\u{30a} $£øØ",
            "qQäÄ sSß dDëË fF gG hHðÐ jJ kK lL mM ù%\u{301}Ù *µ\u{300}\u{304}",
            "<>| wW«“ xX»” cC©® vV bB nN¬ ,?¿ ;.× :/÷ !§¡",
        ],
    },
    Def {
        name: "es", label: "ES", title: "Spanish",
        rows: [
            "ºª\\ 1!| 2\"@ 3·# 4$~ 5%½ 6&¬ 7/ 8( 9) 0= '? ¡¿",
            "qQ wW eE€ rR tT yY uU iI oO pP \u{300}\u{302}[ +*]",
            "aA sS dD fF gG hH jJ kK lL ñÑ~ \u{301}\u{308}{ çÇ}",
            "<> zZ xX cC vV bB nN mM ,; .: -_",
        ],
    },
    Def {
        name: "it", label: "IT", title: "Italian",
        rows: [
            "\\|¬ 1!¹ 2\"² 3£³ 4$¼ 5%½ 6&¬ 7/{ 8([ 9)] 0=} '?` ì^~",
            "qQ@ wW eE€ rR tT yY uU iI oO pP èé[{ +*]}",
            "aA sS dD fF gG hH jJ kK lL òç@ à°# ù§",
            "<> zZ xX cC vV bB nN mM ,; .: -_",
        ],
    },
    Def {
        name: "pt", label: "PT", title: "Portuguese",
        rows: [
            "\\| 1! 2\"@ 3#£ 4$§ 5%€ 6& 7/{ 8([ 9)] 0=} '? «»",
            "qQ@ wW eE€ rR tT yY uU iI oO pP +*\u{308} \u{301}\u{300}",
            "aA sS dD fF gG hH jJ kK lL çÇ ºª \u{303}\u{302}",
            "<>\\ zZ xX cC vV bB nN mM ,; .: -_",
        ],
    },
    Def {
        name: "se", label: "SE", title: "Swedish",
        rows: [
            "§½ 1!¡ 2\"@ 3#£ 4¤$ 5%€ 6&¥ 7/{ 8([ 9)] 0=} +?\\ \u{301}\u{300}",
            "qQ wW eE€ rR tT yY uU iI oO pP åÅ \u{308}\u{302}\u{303}",
            "aA sS dD fF gG hH jJ kK lL öÖ äÄ '*",
            NORDIC_R3,
        ],
    },
    Def {
        name: "fi", label: "FI", title: "Finnish",
        rows: [
            "§½ 1!¡ 2\"@ 3#£ 4¤$ 5%€ 6&¥ 7/{ 8([ 9)] 0=} +?\\ \u{301}\u{300}",
            "qQ wW eE€ rR tT yY uU iI oOœŒ pP åÅ \u{308}\u{302}\u{303}",
            "aAəƏ sSšŠ dD fF gG hH jJ kK lL öÖøØ äÄæÆ '*",
            "<>| zZžŽ xX cC vV bB nN mMµ ,; .: -_",
        ],
    },
    Def {
        name: "no", label: "NO", title: "Norwegian",
        rows: [
            "|§ 1!¡ 2\"@ 3#£ 4¤$ 5%€ 6&¥ 7/{ 8([ 9)] 0=} +? \\\u{300}\u{301}",
            "qQ wW eE€ rR tT yY uU iI oO pP åÅ \u{308}\u{302}\u{303}",
            "aA sS dD fF gG hH jJ kK lL øØ æÆ '*",
            NORDIC_R3,
        ],
    },
    Def {
        name: "dk", label: "DK", title: "Danish",
        rows: [
            "½§ 1!¡ 2\"@ 3#£ 4¤$ 5%€ 6&¥ 7/{ 8([ 9)] 0=} +? \u{301}\u{300}|",
            "qQ wW eE€ rR tT yY uU iI oO pP åÅ \u{308}\u{302}\u{303}",
            "aA sS dD fF gG hH jJ kK lL æÆ øØ '*",
            "<>\\ zZ xX cC vV bB nN mMµ ,; .: -_",
        ],
    },
    Def {
        name: "us-dvorak", label: "DV", title: "English (Dvorak)",
        rows: [
            "`~ 1! 2@ 3# 4$ 5% 6^ 7& 8* 9( 0) [{ ]}",
            "'\" ,< .> pP yY fF gG cC rR lL /? =+",
            "aA oO eE uU iI dD hH tT nN sS -_ \\|",
            "<> ;: qQ jJ kK xX bB mM wW vV zZ",
        ],
    },
    Def {
        name: "us-colemak", label: "CM", title: "English (Colemak)",
        rows: [
            US_R0,
            "qQ wW fF pP gG jJ lL uU yY ;: [{ ]}",
            "aA rR sS tT dD hH nN eE iI oO '\" \\|",
            "<> zZ xX cC vV bB kK mM ,< .> /?",
        ],
    },
    // Pinyin: the US keys, with Shell's input method turning letters into Chinese.
    Def { name: "zh-pinyin", label: "PY", title: "Chinese (Pinyin)", rows: [US_R0, US_R1, US_R2, US_R3] },
    Def {
        name: "ru", label: "RU", title: "Russian",
        rows: [
            "ёЁ 1! 2\" 3№ 4; 5% 6: 7? 8* 9( 0) -_ =+",
            "йЙ цЦ уУ кК еЕ нН гГ шШ щЩ зЗ хХ ъЪ",
            "фФ ыЫ вВ аА пП рР оО лЛ дД жЖ эЭ \\/",
            "/| яЯ чЧ сС мМ иИ тТ ьЬ бБ юЮ .,",
        ],
    },
    // The layouts of the languages SexOS speaks (sex-l10n), from each national standard.
    Def {
        name: "ua", label: "UA", title: "Ukrainian",
        rows: [
            "'₴ 1! 2\" 3№ 4; 5% 6: 7? 8* 9( 0) -_ =+",
            "йЙ цЦ уУ кК еЕ нН гГ шШ щЩ зЗ хХ їЇ",
            "фФ іІ вВ аА пП рР оО лЛ дД жЖ єЄ ґҐ",
            "/| яЯ чЧ сС мМ иИ тТ ьЬ бБ юЮ .,",
        ],
    },
    // Polish (programmers): the US keys, AltGr for the Polish letters.
    Def {
        name: "pl", label: "PL", title: "Polish",
        rows: [
            US_R0,
            "qQ wW eEęĘ rR tT yY uU iI oOóÓ pP [{ ]}",
            "aAąĄ sSśŚ dD fF gG hH jJ kK lLłŁ ;: '\" \\|",
            "<> zZżŻ xXźŹ cCćĆ vV bB nNńŃ mM ,< .> /?",
        ],
    },
    Def {
        name: "tr", label: "TR", title: "Turkish (Q)",
        rows: [
            "\"é 1! 2' 3^ 4+ 5% 6& 7/ 8( 9) 0= *? -_",
            "qQ wW eE€ rR tT yY uU ıI oO pP ğĞ üÜ",
            "aA sS dD fF gG hH jJ kK lL şŞ iİ ,;",
            "<> zZ xX cC vV bB nN mM öÖ çÇ .:",
        ],
    },
    // Greek: the tonos and dialytika key is dead (´ then α gives ά).
    Def {
        name: "gr", label: "GR", title: "Greek",
        rows: [
            US_R0,
            ";: ςΣ εΕ ρΡ τΤ υΥ θΘ ιΙ οΟ πΠ [{ ]}",
            "αΑ σΣ δΔ φΦ γΓ ηΗ ξΞ κΚ λΛ \u{301}\u{308} '\" \\|",
            "<> ζΖ χΧ ψΨ ωΩ βΒ νΝ μΜ ,< .> /?",
        ],
    },
    // Hebrew (SI-1452): Shift types the Latin capitals.
    Def {
        name: "il", label: "HE", title: "Hebrew",
        rows: [
            ";~ 1! 2@ 3# 4$ 5% 6^ 7& 8* 9( 0) -_ =+",
            "/Q 'W קE רR אT טY וU ןI םO פP ]} [{",
            "שA דS גD כF עG יH חJ לK ךL ף: ,\" \\|",
            "<> זZ סX בC הV נB מN צM ת> ץ< .?",
        ],
    },
    // Georgian: the letters on their Latin namesakes, Shift for the others.
    Def {
        name: "ge", label: "KA", title: "Georgian",
        rows: [
            US_R0,
            "ქQ წჭ ეE რღ ტთ ყY უU იI ოO პP [{ ]}",
            "აA სშ დD ფF გG ჰH ჯჟ კK ლL ;: '\" \\|",
            "<> ზძ ხX ცჩ ვV ბB ნN მM ,< .> /?",
        ],
    },
    // Korean and Vietnamese: the US keys, with Shell's input methods composing.
    Def { name: "ko-2set", label: "KO", title: "Korean (2-set)", rows: [US_R0, US_R1, US_R2, US_R3] },
    Def { name: "vi-telex", label: "VI", title: "Vietnamese (Telex)", rows: [US_R0, US_R1, US_R2, US_R3] },
    // Arabic (101 standard) and Japanese (Romaji IME).
    Def {
        name: "ara", label: "AR", title: "Arabic",
        rows: [
            "ذ\u{0651} 1! 2@ 3# 4$ 5% 6^ 7& 8* 9( 0) -_ =+",
            "ض\u{064e} ص\u{064b} ث\u{064f} ق\u{064c} ف\u{0652} غإ ع‘ ه÷ خ× ح؛ ج< د>",
            "ش\u{0650} س\u{064d} ي] ب[ لأ اأ ت\u{0640} ن، م/ ك: ط\" \\|",
            "<> ئ~ ء\u{0652} ؤ} ر{ \u{fefb}\u{fef5} ىآ ة' و, ز. ظ؟",
        ],
    },
    Def { name: "jp", label: "JA", title: "Japanese (Romaji)", rows: [US_R0, US_R1, US_R2, US_R3] },
];

/// Maximum scancode populated by any layout (0x56 = LSGT, 0x4E = KP+, 0x39 = Space).
pub(crate) const TABLE_LEN: usize = 0x57;

/// Pre-compiled scancode table for a layout (zero runtime string parsing or copying).
pub(crate) struct CompiledLayout {
    /// Four levels per scancode; level 3 already falls back to level 2 when empty.
    pub(crate) table: [[crate::Sym; 4]; TABLE_LEN],
    /// Pre-resolved US shortcut scancode for every scancode < TABLE_LEN.
    pub(crate) shortcut: [u8; TABLE_LEN],
    /// Bit `c` is 1 iff `table[c][0]` is alphabetic and `table[c][1] != table[c][0]`.
    pub(crate) caps_mask: u128,
    /// True when the layout has no AltGr (level 2) entries, so Right Alt is Compose.
    pub(crate) alt_gr_composes: bool,
}

const fn decode_utf8_at(bytes: &[u8], i: usize) -> (char, usize) {
    let b0 = bytes[i];
    let (cp, len) = if b0 < 0x80 {
        (b0 as u32, 1)
    } else if b0 < 0xE0 {
        let cp = (((b0 & 0x1F) as u32) << 6) | ((bytes[i + 1] & 0x3F) as u32);
        (cp, 2)
    } else if b0 < 0xF0 {
        let cp = (((b0 & 0x0F) as u32) << 12)
            | (((bytes[i + 1] & 0x3F) as u32) << 6)
            | ((bytes[i + 2] & 0x3F) as u32);
        (cp, 3)
    } else {
        let cp = (((b0 & 0x07) as u32) << 18)
            | (((bytes[i + 1] & 0x3F) as u32) << 12)
            | (((bytes[i + 2] & 0x3F) as u32) << 6)
            | ((bytes[i + 3] & 0x3F) as u32);
        (cp, 4)
    };
    match char::from_u32(cp) {
        Some(c) => (c, i + len),
        None => panic!("invalid UTF-8 in layout definition"),
    }
}

/// Const-evaluable Unicode `Alphabetic` classification covering all scripts in `ALL`.
const fn is_alphabetic_const(c: char) -> bool {
    let u = c as u32;
    matches!(
        u,
        0x0041..=0x005A
        | 0x0061..=0x007A
        | 0x00AA
        | 0x00B5
        | 0x00BA
        | 0x00C0..=0x00D6
        | 0x00D8..=0x00F6
        | 0x00F8..=0x024F
        | 0x0370..=0x0373
        | 0x0376..=0x0377
        | 0x037B..=0x037D
        | 0x037F
        | 0x0386
        | 0x0388..=0x038A
        | 0x038C
        | 0x038E..=0x03A1
        | 0x03A3..=0x03F5
        | 0x03F7..=0x0481
        | 0x048A..=0x052F
        | 0x05D0..=0x05EA
        | 0x0620..=0x064A
        | 0x066E..=0x066F
        | 0x0671..=0x06D3
        | 0x10A0..=0x10FA
        | 0x1E00..=0x1EFF
        | 0xFE70..=0xFEFC
    )
}

const fn sym_eq(a: crate::Sym, b: crate::Sym) -> bool {
    match (a, b) {
        (crate::Sym::None, crate::Sym::None) => true,
        (crate::Sym::Char(x), crate::Sym::Char(y)) => x == y,
        (crate::Sym::Dead(x), crate::Sym::Dead(y)) => x == y,
        _ => false,
    }
}

const fn build_us_code_lut() -> [u8; 128] {
    let rows = [US_R0, US_R1, US_R2, US_R3];
    let mut lut = [0u8; 128];
    let mut r = 0;
    while r < 4 {
        let bytes = rows[r].as_bytes();
        let codes = ROW_CODES[r];
        let mut pos = 0;
        let mut k = 0;
        while k < codes.len() {
            assert!(pos < bytes.len(), "US row too short");
            let b = bytes[pos];
            assert!(b < 128, "US plain key must be ASCII");
            assert!(lut[b as usize] == 0, "duplicate US plain key");
            assert!(codes[k] != 0, "US key code cannot be 0");
            lut[b as usize] = codes[k];
            while pos < bytes.len() && bytes[pos] != b' ' {
                pos += 1;
            }
            if pos < bytes.len() {
                pos += 1;
            }
            k += 1;
        }
        assert!(pos == bytes.len(), "US row trailing keys");
        r += 1;
    }
    lut
}

const US_CODE_LUT: [u8; 128] = build_us_code_lut();

const fn compile_one(def: &Def) -> CompiledLayout {
    let mut table = [[crate::Sym::None; 4]; TABLE_LEN];
    let mut r = 0;
    while r < 4 {
        let bytes = def.rows[r].as_bytes();
        let codes = ROW_CODES[r];
        let mut pos = 0;
        let mut k = 0;
        while k < codes.len() {
            assert!(pos < bytes.len(), "layout row missing key");
            let code = codes[k] as usize;
            assert!(code < TABLE_LEN, "scancode exceeds TABLE_LEN");
            let mut key_end = pos;
            while key_end < bytes.len() && bytes[key_end] != b' ' {
                key_end += 1;
            }
            let mut p = pos;
            let mut level = 0;
            while p < key_end {
                assert!(level < 4, "layout key has > 4 levels");
                let (ch, next_p) = decode_utf8_at(bytes, p);
                table[code][level] = crate::decode_level(ch);
                p = next_p;
                level += 1;
            }
            assert!(!sym_eq(table[code][0], crate::Sym::None), "layout key missing level 0");
            pos = if key_end < bytes.len() { key_end + 1 } else { key_end };
            k += 1;
        }
        assert!(pos == bytes.len(), "layout row has extra keys");
        r += 1;
    }

    let mut alt_gr_composes = true;
    let mut c = 0;
    while c < TABLE_LEN {
        if !sym_eq(table[c][2], crate::Sym::None) {
            alt_gr_composes = false;
        }
        c += 1;
    }

    table[crate::code::SPACE as usize] = [
        crate::Sym::Char(' '),
        crate::Sym::Char(' '),
        crate::Sym::Char('\u{a0}'),
        crate::Sym::Char('\u{a0}'),
    ];
    table[crate::code::KEYPAD_STAR as usize] = [crate::Sym::Char('*'); 4];
    table[crate::code::KEYPAD_MINUS as usize] = [crate::Sym::Char('-'); 4];
    table[crate::code::KEYPAD_PLUS as usize] = [crate::Sym::Char('+'); 4];

    let mut shortcut = [0u8; TABLE_LEN];
    let mut caps_mask = 0u128;
    let mut code = 0;
    while code < TABLE_LEN {
        // Pre-resolve Shift+AltGr fallback to AltGr so sym() is branchless.
        if sym_eq(table[code][3], crate::Sym::None) {
            table[code][3] = table[code][2];
        }
        shortcut[code] = code as u8;
        if let crate::Sym::Char(ch) = table[code][0] {
            if is_alphabetic_const(ch) && !sym_eq(table[code][1], table[code][0]) {
                caps_mask |= 1u128 << code;
            }
            if ch.is_ascii_lowercase() {
                let mapped = US_CODE_LUT[ch as usize];
                if mapped != 0 {
                    shortcut[code] = mapped;
                }
            }
        }
        code += 1;
    }

    CompiledLayout { table, shortcut, caps_mask, alt_gr_composes }
}

const fn compile_all() -> [CompiledLayout; ALL.len()] {
    const EMPTY: CompiledLayout = CompiledLayout {
        table: [[crate::Sym::None; 4]; TABLE_LEN],
        shortcut: [0u8; TABLE_LEN],
        caps_mask: 0,
        alt_gr_composes: true,
    };
    let mut out = [EMPTY; ALL.len()];
    let mut i = 0;
    while i < ALL.len() {
        out[i] = compile_one(&ALL[i]);
        i += 1;
    }
    out
}

pub(crate) static COMPILED: [CompiledLayout; ALL.len()] = compile_all();

const fn bytes_lt(a: &[u8], b: &[u8]) -> bool {
    let mut i = 0;
    let min = if a.len() < b.len() { a.len() } else { b.len() };
    while i < min {
        if a[i] != b[i] {
            return a[i] < b[i];
        }
        i += 1;
    }
    a.len() < b.len()
}

const fn build_name_index() -> ([(&'static str, u8); ALL.len()], [(u8, u8); 26]) {
    let mut sorted = [("", 0u8); ALL.len()];
    let mut i = 0;
    while i < ALL.len() {
        let name = ALL[i].name;
        assert!(!name.is_empty() && name.as_bytes()[0].is_ascii_lowercase());
        sorted[i] = (name, i as u8);
        i += 1;
    }
    // Insertion sort by name bytes at compile time.
    let mut a = 1;
    while a < ALL.len() {
        let key = sorted[a];
        let mut b = a;
        while b > 0 && bytes_lt(key.0.as_bytes(), sorted[b - 1].0.as_bytes()) {
            sorted[b] = sorted[b - 1];
            b -= 1;
        }
        sorted[b] = key;
        a += 1;
    }
    let mut buckets = [(0u8, 0u8); 26];
    let mut letter = 0usize;
    while letter < 26 {
        let target = b'a' + letter as u8;
        let mut start = 0usize;
        while start < ALL.len() && sorted[start].0.as_bytes()[0] < target {
            start += 1;
        }
        let mut end = start;
        while end < ALL.len() && sorted[end].0.as_bytes()[0] == target {
            end += 1;
        }
        buckets[letter] = (start as u8, end as u8);
        letter += 1;
    }
    (sorted, buckets)
}

const NAME_INDEX: ([(&'static str, u8); ALL.len()], [(u8, u8); 26]) = build_name_index();

/// The key code that types `letter` (a-z) on a US keyboard.
#[inline]
pub fn us_code(letter: char) -> Option<u8> {
    let u = letter as u32;
    if u < 128 {
        let c = US_CODE_LUT[u as usize];
        if c != 0 {
            return Some(c);
        }
    }
    None
}

#[inline]
pub fn by_name(name: &str) -> Option<usize> {
    let bytes = name.as_bytes();
    let first = *bytes.first()?;
    let bucket_idx = first.wrapping_sub(b'a');
    if bucket_idx >= 26 {
        return None;
    }
    let (lo, hi) = NAME_INDEX.1[bucket_idx as usize];
    let mut i = lo as usize;
    let end = hi as usize;
    while i < end {
        let (cand, idx) = NAME_INDEX.0[i];
        if cand.as_bytes() == bytes {
            return Some(idx as usize);
        }
        i += 1;
    }
    None
}
