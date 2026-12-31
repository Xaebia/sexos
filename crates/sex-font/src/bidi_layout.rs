// SPDX-License-Identifier: GPL-3.0-only
//! Unicode Bidirectional Algorithm (UAX #9) core layout engine.
//!
//! Pure-Rust `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]` implementation
//! supporting:
//! - Character classification into UAX #9 bidirectional classes (`L`, `R`, `AL`,
//!   `EN`, `AN`, `ES`, `ET`, `CS`, `WS`, `ON`, `LRI`, `RLI`, `FSI`, `PDI`).
//! - Automatic (`BaseDirection::Auto`) and forced (`Ltr` / `Rtl`) paragraph
//!   embedding level detection (P2/P3).
//! - Explicit isolate level resolution (`LRI`, `RLI`, `FSI`, `PDI`, X1–X8).
//! - Isolating run sequence construction (BD13 / X10).
//! - Weak type resolution (W2–W7), paired-bracket & neutral resolution
//!   (N0/BD16, N1, N2), and implicit level assignment (I1, I2).
//! - Visual left-to-right reordering (L1, L2) and RTL paired-bracket mirroring
//!   (`()[]{}<>`, `«»`, `‹›`, L4).

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::ops::Range;

/// Maximum explicit embedding/isolate depth permitted by UAX #9.
pub const MAX_BIDI_DEPTH: u8 = 125;

/// Maximum paired-bracket stack depth per UAX #9 BD16.
const MAX_BRACKET_STACK: usize = 63;

/// Core Unicode Bidirectional Algorithm (UAX #9) character classes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BidiClass {
    /// Left-to-Right (Latin, Greek, Cyrillic, CJK, etc.).
    L,
    /// Right-to-Left (Hebrew, NKo, etc.).
    R,
    /// Right-to-Left Arabic.
    AL,
    /// European Number (`0-9`, etc.).
    EN,
    /// Arabic Number (`U+0660..=U+0669`, Arabic decimal/thousands separators).
    AN,
    /// European Number Separator (`+`, `-`, `−`).
    ES,
    /// European Number Terminator (`#`, `$`, `%`, currency symbols, `°`, `±`).
    ET,
    /// Common Number Separator (`,`, `.`, `:`, `/`, NBSP).
    CS,
    /// Nonspacing Mark (`U+0300..=U+036F`, Arabic harakat, Hebrew niqqud, etc.).
    NSM,
    /// Boundary Neutral (`BN`, zero-width joiners/controls removed by X9).
    BN,
    /// Segment Separator (`S`, e.g. `\t` `U+0009`, `U+000B`, `U+001F`).
    S,
    /// Paragraph Separator (`B`, e.g. `\n`, `\r`, `U+2029`).
    B,
    /// Whitespace (` `, `\t` excluded as `S`, etc.).
    WS,
    /// Other Neutral (brackets, punctuation, symbols, emoji).
    ON,
    /// Left-to-Right Embedding (`U+202A`).
    LRE,
    /// Right-to-Left Embedding (`U+202B`).
    RLE,
    /// Pop Directional Formatting (`U+202C`).
    PDF,
    /// Left-to-Right Override (`U+202D`).
    LRO,
    /// Right-to-Left Override (`U+202E`).
    RLO,
    /// Left-to-Right Isolate (`U+2066`).
    LRI,
    /// Right-to-Left Isolate (`U+2067`).
    RLI,
    /// First Strong Isolate (`U+2068`).
    FSI,
    /// Pop Directional Isolate (`U+2069`).
    PDI,
}

impl BidiClass {
    /// Returns `true` if this class is an isolate initiator (`LRI`, `RLI`, `FSI`).
    #[inline]
    pub const fn is_isolate_initiator(self) -> bool {
        matches!(self, BidiClass::LRI | BidiClass::RLI | BidiClass::FSI)
    }

    /// Returns `true` if this class is removed by UAX #9 X9 (`LRE`, `RLE`, `LRO`, `RLO`, `PDF`, `BN`).
    #[inline]
    pub const fn is_x9_removed(self) -> bool {
        matches!(
            self,
            BidiClass::LRE
                | BidiClass::RLE
                | BidiClass::LRO
                | BidiClass::RLO
                | BidiClass::PDF
                | BidiClass::BN
        )
    }

    /// Returns `true` if this class is a neutral or isolate formatting type (NI).
    #[inline]
    pub const fn is_neutral_or_isolate(self) -> bool {
        matches!(
            self,
            BidiClass::B
                | BidiClass::S
                | BidiClass::WS
                | BidiClass::ON
                | BidiClass::LRI
                | BidiClass::RLI
                | BidiClass::FSI
                | BidiClass::PDI
        )
    }
}

/// Requested paragraph base direction.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum BaseDirection {
    /// Detect from the first strong directional character (UAX #9 P2/P3), defaulting to LTR.
    #[default]
    Auto,
    /// Force Left-to-Right base embedding level (`0`).
    Ltr,
    /// Force Right-to-Left base embedding level (`1`).
    Rtl,
}

/// A visually-ordered bidirectional run referencing a contiguous byte slice of the input `&str`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BidiRun {
    /// Logical byte range into the original input `&str`.
    pub byte_range: Range<usize>,
    /// Resolved UAX #9 embedding level (even = LTR, odd = RTL).
    pub level: u8,
}

impl BidiRun {
    /// Returns `true` when this run flows Right-to-Left (odd embedding level).
    #[inline]
    pub const fn is_rtl(&self) -> bool {
        (self.level & 1) == 1
    }

    /// Returns the logical UTF-8 slice for this run from `input`.
    #[inline]
    pub fn slice<'a>(&self, input: &'a str) -> &'a str {
        &input[self.byte_range.clone()]
    }

    /// Returns the visual left-to-right characters for this run, reversing
    /// character order and mirroring paired brackets (`()[]{}<>`, etc.) when RTL
    /// and omitting UAX #9 X9 directional formatting characters.
    pub fn visual_chars(&self, input: &str) -> Vec<char> {
        let s = self.slice(input);
        if !self.is_rtl() && is_printable_ascii_swar(s.as_bytes()) {
            return s.bytes().map(|b| b as char).collect();
        }
        let mut chars: Vec<char> = s
            .chars()
            .filter(|&ch| !classify_char(ch).is_x9_removed())
            .collect();
        if self.is_rtl() {
            chars.reverse();
            for ch in &mut chars {
                if let Some(m) = mirror_bracket(*ch) {
                    *ch = m;
                }
            }
        }
        chars
    }
}

const fn classify_ascii_byte(b: u8) -> BidiClass {
    match b {
        0x00..=0x08 | 0x0E..=0x1B | 0x7F => BidiClass::BN,
        0x09 | 0x0B | 0x1F => BidiClass::S,
        0x0A | 0x0D | 0x1C..=0x1E => BidiClass::B,
        0x0C | 0x20 => BidiClass::WS,
        0x23 | 0x24 | 0x25 => BidiClass::ET,
        0x2B | 0x2D => BidiClass::ES,
        0x2C | 0x2E | 0x2F | 0x3A => BidiClass::CS,
        0x30..=0x39 => BidiClass::EN,
        0x41..=0x5A | 0x61..=0x7A => BidiClass::L,
        _ => BidiClass::ON,
    }
}

const ASCII_BIDI_CLASS: [BidiClass; 128] = {
    let mut table = [BidiClass::ON; 128];
    let mut i = 0usize;
    while i < 128 {
        table[i] = classify_ascii_byte(i as u8);
        i += 1;
    }
    table
};

/// Classifies a Unicode scalar into its UAX #9 [`BidiClass`].
pub const fn classify_char(ch: char) -> BidiClass {
    let cp = ch as u32;
    if cp < 128 {
        return ASCII_BIDI_CLASS[cp as usize];
    }
    match cp {
        // Explicit directional embeddings & overrides (UAX #9 X2-X5, X7)
        0x202A => BidiClass::LRE,
        0x202B => BidiClass::RLE,
        0x202C => BidiClass::PDF,
        0x202D => BidiClass::LRO,
        0x202E => BidiClass::RLO,

        // Explicit directional isolates
        0x2066 => BidiClass::LRI,
        0x2067 => BidiClass::RLI,
        0x2068 => BidiClass::FSI,
        0x2069 => BidiClass::PDI,

        // Boundary neutrals (BN)
        0x0000..=0x0008
        | 0x000E..=0x001B
        | 0x007F..=0x0084
        | 0x0086..=0x009F
        | 0x00AD
        | 0x200B..=0x200D
        | 0x2060..=0x2065
        | 0xFEFF => BidiClass::BN,

        // Nonspacing combining marks (NSM)
        0x0300..=0x036F
        | 0x0483..=0x0489
        | 0x0591..=0x05BD
        | 0x05BF
        | 0x05C1..=0x05C2
        | 0x05C4..=0x05C5
        | 0x05C7
        | 0x0610..=0x061A
        | 0x064B..=0x065F
        | 0x0670
        | 0x06D6..=0x06DC
        | 0x06DF..=0x06E4
        | 0x06E7..=0x06E8
        | 0x06EA..=0x06ED
        | 0x0E31
        | 0x0E34..=0x0E3A
        | 0x0E47..=0x0E4E
        | 0x20D0..=0x20FF
        | 0xFE00..=0xFE0F
        | 0xFE20..=0xFE2F => BidiClass::NSM,

        // Explicit directional marks
        0x200E => BidiClass::L,
        0x200F => BidiClass::R,
        0x061C => BidiClass::AL,

        // Segment & Paragraph separators (UAX #9 S, B)
        0x0009 | 0x000B | 0x001F => BidiClass::S,
        0x000A | 0x000D | 0x001C..=0x001E | 0x0085 | 0x2029 => BidiClass::B,

        // Whitespace
        0x000C | 0x0020 | 0x1680 | 0x2000..=0x200A | 0x2028 | 0x205F | 0x3000 => BidiClass::WS,

        // European Numbers (ASCII digits, Extended Arabic-Indic/Persian digits, superscripts/subscripts)
        0x0030..=0x0039
        | 0x00B2
        | 0x00B3
        | 0x00B9
        | 0x06F0..=0x06F9
        | 0x2070
        | 0x2074..=0x2079
        | 0x2080..=0x2089
        | 0xFF10..=0xFF19 => BidiClass::EN,

        // Arabic-Indic Numbers and Arabic numeric separators
        0x0660..=0x0669 | 0x066B..=0x066C => BidiClass::AN,

        // European Number Separators (+, -, minus sign)
        0x002B | 0x002D | 0x207A | 0x207B | 0x208A | 0x208B | 0x2212 | 0xFF0B | 0xFF0D => {
            BidiClass::ES
        }

        // European Number Terminators (#, $, %, currency, degree, plus-minus)
        0x0023 | 0x0024 | 0x0025 | 0x00A2..=0x00A5 | 0x00B0 | 0x00B1 | 0x066A | 0x2030..=0x2034
        | 0x20A0..=0x20CF | 0xFF03 | 0xFF04 | 0xFF05 => BidiClass::ET,

        // Common Number Separators (,, ., :, /, NBSP, Arabic comma)
        0x002C | 0x002E | 0x002F | 0x003A | 0x00A0 | 0x060C | 0x202F | 0x2044 | 0xFF0C | 0xFF0E
        | 0xFF0F | 0xFF1A => BidiClass::CS,

        // Hebrew and RTL scripts (R)
        0x0590..=0x05FF
        | 0x07C0..=0x085F
        | 0xFB1D..=0xFB4F
        | 0x10800..=0x109FF
        | 0x10A00..=0x10BFF => BidiClass::R,

        // Arabic punctuation that is Other Neutral (ON) per UAX #9
        0x061B | 0x061F => BidiClass::ON,

        // Arabic and Arabic presentation forms (AL)
        0x0600..=0x065F
        | 0x066D..=0x06EF
        | 0x06FA..=0x07BF
        | 0x0860..=0x08FF
        | 0xFB50..=0xFDFF
        | 0xFE70..=0xFEFF
        | 0x1EE00..=0x1EEFF => BidiClass::AL,

        // Latin, Greek, Cyrillic, Armenian, Indic, Thai, Georgian, CJK, Kana, Hangul (L)
        0x0041..=0x005A
        | 0x0061..=0x007A
        | 0x00AA
        | 0x00B5
        | 0x00BA
        | 0x00C0..=0x00D6
        | 0x00D8..=0x00F6
        | 0x00F8..=0x02FF
        | 0x0370..=0x058F
        | 0x0900..=0x1FFF
        | 0x2C00..=0x2DFF
        | 0x3040..=0x30FF
        | 0x3100..=0x312F
        | 0x3400..=0x4DBF
        | 0x4E00..=0x9FFF
        | 0xA000..=0xA4CF
        | 0xAC00..=0xD7AF
        | 0xF900..=0xFAFF
        | 0xFF21..=0xFF3A
        | 0xFF41..=0xFF5A
        | 0xFF66..=0xFFDC => BidiClass::L,

        // Everything else: brackets, punctuation, symbols, emoji, etc.
        _ => BidiClass::ON,
    }
}

/// Returns the mirrored counterpart of a paired bracket character for RTL runs (UAX #9 L4).
pub const fn mirror_bracket(ch: char) -> Option<char> {
    match ch {
        '(' => Some(')'),
        ')' => Some('('),
        '[' => Some(']'),
        ']' => Some('['),
        '{' => Some('}'),
        '}' => Some('{'),
        '<' => Some('>'),
        '>' => Some('<'),
        '«' => Some('»'),
        '»' => Some('«'),
        '‹' => Some('›'),
        '›' => Some('‹'),
        '\u{2329}' => Some('\u{232A}'),
        '\u{232A}' => Some('\u{2329}'),
        '\u{3008}' => Some('\u{3009}'),
        '\u{3009}' => Some('\u{3008}'),
        _ => None,
    }
}

/// Normalizes canonical-equivalent brackets per UAX #9 BD16 (`U+2329`/`U+3008`, `U+232A`/`U+3009`).
const fn canonical_bracket(ch: char) -> char {
    match ch {
        '\u{2329}' => '\u{3008}',
        '\u{232A}' => '\u{3009}',
        _ => ch,
    }
}

/// If `ch` is an opening bracket, returns its canonical matching closing bracket.
const fn opening_to_closing(ch: char) -> Option<char> {
    match canonical_bracket(ch) {
        '(' => Some(')'),
        '[' => Some(']'),
        '{' => Some('}'),
        '<' => Some('>'),
        '«' => Some('»'),
        '‹' => Some('›'),
        '\u{3008}' => Some('\u{3009}'),
        _ => None,
    }
}

/// Returns `true` if `ch` is a recognized closing bracket.
const fn is_closing_bracket(ch: char) -> bool {
    matches!(
        canonical_bracket(ch),
        ')' | ']' | '}' | '>' | '»' | '›' | '\u{3009}'
    )
}

#[derive(Clone, Copy)]
struct CharInfo {
    ch: char,
    byte_start: usize,
    byte_end: usize,
    orig_class: BidiClass,
    class: BidiClass,
    level: u8,
}

#[derive(Clone, Copy)]
struct StatusEntry {
    level: u8,
    override_dir: Option<BidiClass>,
    is_isolate: bool,
}

/// Returns `true` iff every byte in `w` is printable ASCII (`0x20..=0x7E`),
/// using a borrowless 8-byte SWAR check (zero `unsafe`, zero lane carries).
#[inline]
const fn swar_all_printable_ascii(w: u64) -> bool {
    const HI: u64 = 0x8080_8080_8080_8080;
    const LO_MASK: u64 = 0x7F7F_7F7F_7F7F_7F7F;
    const ONE: u64 = 0x0101_0101_0101_0101;
    const LO_ADD: u64 = 0x6060_6060_6060_6060;
    // Mask bit 7 so no byte lane can carry into the next lane on addition:
    // - `w & HI`: rejects any byte >= 0x80
    // - `(m + ONE) & HI`: rejects `m == 0x7F` (DEL)
    // - `!(m + LO_ADD) & HI`: rejects `m < 0x20` (C0 controls)
    let m = w & LO_MASK;
    ((w | (m + ONE) | !(m + LO_ADD)) & HI) == 0
}

/// Returns `true` iff every byte in `bytes` is printable ASCII (`0x20..=0x7E`).
#[inline]
fn is_printable_ascii_swar(bytes: &[u8]) -> bool {
    let mut chunks = bytes.chunks_exact(8);
    for chunk in &mut chunks {
        let w = u64::from_ne_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]);
        if !swar_all_printable_ascii(w) {
            return false;
        }
    }
    for &b in chunks.remainder() {
        if !(0x20..=0x7E).contains(&b) {
            return false;
        }
    }
    true
}

/// Returns `true` if a non-ASCII scalar `ch` is guaranteed UAX #9 level-0 safe under
/// `BaseDirection::Ltr` or `BaseDirection::Auto`: not `R`, `AL`, `AN`, `BN`, `S`, `B`,
/// or any explicit embedding/override/isolate formatting character.
#[inline]
const fn is_fast_ltr_non_ascii(ch: char) -> bool {
    let cp = ch as u32;
    // Reject C1 controls (0x80..=0x9F: BN/B) and soft hyphen (0xAD: BN).
    if cp < 0x00A0 || cp == 0x00AD {
        return false;
    }
    // Latin-1..Armenian (0x00A0..=0x058F excluding 0x00AD): all L/EN/ET/CS/NSM/ON.
    if cp < 0x0590 {
        return true;
    }
    // Hebrew, Arabic, Syriac, Thaana, NKo, etc. (R, AL, AN).
    if cp <= 0x08FF {
        return false;
    }
    // Indic, Thai, Georgian, Latin/Greek Ext, General Punctuation before 0x200B.
    if cp < 0x200B {
        return true;
    }
    // 0x200B..=0x206F contains BN (200B..=200D, 2060..=2065), RLM (200F),
    // B (2029), LRE..RLO (202A..=202E), LRI..PDI (2066..=2069).
    if cp <= 0x206F {
        return cp == 0x200E || (cp >= 0x2010 && cp <= 0x2028) || (cp >= 0x202F && cp <= 0x205F);
    }
    // Currency, arrows, math, CJK, Kana, Hangul before Hebrew Presentation Forms.
    if cp < 0xFB1D {
        return true;
    }
    // Hebrew/Arabic Presentation Forms (R, AL) and BOM (0xFEFF: BN).
    if cp <= 0xFDFF || (cp >= 0xFE70 && cp <= 0xFEFF) {
        return false;
    }
    // SMP RTL blocks (0x10800..=0x10BFF) and Arabic Mathematical Alphabetic Symbols (AL).
    if (cp >= 0x10800 && cp <= 0x10BFF) || (cp >= 0x1EE00 && cp <= 0x1EEFF) {
        return false;
    }
    true
}

/// Returns `true` iff `text` contains only characters provably resolving to a single
/// level-0 LTR run under `BaseDirection::Ltr` or `BaseDirection::Auto`:
/// no RTL (`R`/`AL`), no Arabic numbers (`AN`), no explicit embeddings/overrides/isolates,
/// and no `BN`/`S`/`B` control characters.
#[inline]
fn is_fast_ltr_str(text: &str) -> bool {
    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i + 8 <= bytes.len() {
        let w = u64::from_ne_bytes([
            bytes[i],
            bytes[i + 1],
            bytes[i + 2],
            bytes[i + 3],
            bytes[i + 4],
            bytes[i + 5],
            bytes[i + 6],
            bytes[i + 7],
        ]);
        if !swar_all_printable_ascii(w) {
            break;
        }
        i += 8;
    }
    while i < bytes.len() {
        let b = bytes[i];
        if (0x20..=0x7E).contains(&b) {
            i += 1;
            while i + 8 <= bytes.len() {
                let w = u64::from_ne_bytes([
                    bytes[i],
                    bytes[i + 1],
                    bytes[i + 2],
                    bytes[i + 3],
                    bytes[i + 4],
                    bytes[i + 5],
                    bytes[i + 6],
                    bytes[i + 7],
                ]);
                if !swar_all_printable_ascii(w) {
                    break;
                }
                i += 8;
            }
        } else if b < 0x80 {
            // Control character (< 0x20) or DEL (0x7F): fall back to full UAX #9.
            return false;
        } else {
            let Some(ch) = text[i..].chars().next() else {
                return false;
            };
            if !is_fast_ltr_non_ascii(ch) {
                return false;
            }
            i += ch.len_utf8();
        }
    }
    true
}

/// Computes the paragraph base embedding level (`0` for LTR, `1` for RTL) per P2/P3.
pub fn resolve_base_level(text: &str, base_dir: BaseDirection) -> u8 {
    match base_dir {
        BaseDirection::Ltr => 0,
        BaseDirection::Rtl => 1,
        BaseDirection::Auto => first_strong_level_str(text),
    }
}

/// Streaming zero-allocation P2/P3 scan over `text`, skipping isolate spans.
fn first_strong_level_str(text: &str) -> u8 {
    let bytes = text.as_bytes();
    let mut i = 0usize;
    let mut isolate_depth: usize = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b < 0x80 {
            if isolate_depth == 0 && b.is_ascii_alphabetic() {
                return 0;
            }
            i += 1;
        } else {
            let Some(ch) = text[i..].chars().next() else {
                break;
            };
            let cls = classify_char(ch);
            if cls.is_isolate_initiator() {
                isolate_depth += 1;
            } else if cls == BidiClass::PDI {
                if isolate_depth > 0 {
                    isolate_depth -= 1;
                } else {
                    break;
                }
            } else if isolate_depth == 0 {
                match cls {
                    BidiClass::L => return 0,
                    BidiClass::R | BidiClass::AL => return 1,
                    _ => {}
                }
            }
            i += ch.len_utf8();
        }
    }
    0
}

/// Scans `items[start..end]` skipping over isolate spans (`LRI`/`RLI`/`FSI`..`PDI`)
/// and returns `1` if the first strong character is `R`/`AL`, otherwise `0`.
fn first_strong_level_items(items: &[CharInfo], start: usize, end: usize) -> u8 {
    let mut isolate_depth: usize = 0;
    let mut i = start;
    while i < end {
        let cls = items[i].orig_class;
        if cls.is_isolate_initiator() {
            isolate_depth += 1;
        } else if cls == BidiClass::PDI {
            if isolate_depth > 0 {
                isolate_depth -= 1;
            } else {
                // Reached the closing PDI of our own FSI scope.
                break;
            }
        } else if isolate_depth == 0 {
            match cls {
                BidiClass::L => return 0,
                BidiClass::R | BidiClass::AL => return 1,
                _ => {}
            }
        }
        i += 1;
    }
    0
}

/// Abstraction over an isolating run sequence's character index mapping.
trait SeqMap {
    fn len(&self) -> usize;
    fn idx(&self, pos: usize) -> usize;
}

impl SeqMap for Range<usize> {
    #[inline]
    fn len(&self) -> usize {
        self.end - self.start
    }

    #[inline]
    fn idx(&self, pos: usize) -> usize {
        self.start + pos
    }
}

impl SeqMap for &[usize] {
    #[inline]
    fn len(&self) -> usize {
        <[usize]>::len(self)
    }

    #[inline]
    fn idx(&self, pos: usize) -> usize {
        self[pos]
    }
}

#[inline]
const fn least_greater_odd(level: u8) -> u8 {
    (level + 1) | 1
}

#[inline]
const fn least_greater_even(level: u8) -> u8 {
    (level + 2) & !1
}

#[inline]
const fn dir_for_level(level: u8) -> BidiClass {
    if (level & 1) == 0 {
        BidiClass::L
    } else {
        BidiClass::R
    }
}

/// Resolves `text` using the UAX #9 Bidirectional Algorithm and returns
/// visually-ordered (left-to-right) [`BidiRun`] slices.
pub fn resolve_bidi_runs(text: &str, base_dir: BaseDirection) -> Vec<BidiRun> {
    if text.is_empty() {
        return Vec::new();
    }

    // Fast path: under Ltr or Auto base direction, printable ASCII and non-RTL UTF-8
    // without explicit formatting/control characters always resolve to a single level-0 run.
    if base_dir != BaseDirection::Rtl && is_fast_ltr_str(text) {
        return vec![BidiRun {
            byte_range: 0..text.len(),
            level: 0,
        }];
    }

    let mut has_explicit = false;
    let mut items: Vec<CharInfo> = Vec::with_capacity(text.len());
    for (idx, ch) in text.char_indices() {
        let cls = classify_char(ch);
        if cls.is_x9_removed() || cls.is_isolate_initiator() || cls == BidiClass::PDI {
            has_explicit = true;
        }
        items.push(CharInfo {
            ch,
            byte_start: idx,
            byte_end: idx + ch.len_utf8(),
            orig_class: cls,
            class: cls,
            level: 0,
        });
    }

    let base_level = match base_dir {
        BaseDirection::Ltr => 0,
        BaseDirection::Rtl => 1,
        BaseDirection::Auto => first_strong_level_items(&items, 0, items.len()),
    };

    if !has_explicit {
        // Fast plain-bidi path: no explicit embeddings, overrides, isolates, or BN characters.
        // Every character starts at `base_level` in a single isolating run sequence `0..items.len()`.
        for item in &mut items {
            item.level = base_level;
        }
        let seq = 0..items.len();
        let border = dir_for_level(base_level);
        resolve_weak_types(&mut items, seq.clone(), border);
        resolve_paired_brackets(&mut items, seq.clone(), base_level, border);
        resolve_neutral_types(&mut items, seq.clone(), base_level, border, border);
        resolve_implicit_levels(&mut items, seq, base_level);

        // L1: Reset S/B and any WS preceding S/B or end of paragraph to base_level.
        let mut reset_run = true;
        for item in items.iter_mut().rev() {
            let cls = item.orig_class;
            if matches!(cls, BidiClass::S | BidiClass::B) {
                item.level = base_level;
                reset_run = true;
            } else if reset_run && cls == BidiClass::WS {
                item.level = base_level;
            } else {
                reset_run = false;
            }
        }

        let mut runs: Vec<BidiRun> = Vec::new();
        let mut cur_start = 0usize;
        for i in 1..items.len() {
            if items[i].level != items[cur_start].level {
                runs.push(BidiRun {
                    byte_range: items[cur_start].byte_start..items[i - 1].byte_end,
                    level: items[cur_start].level,
                });
                cur_start = i;
            }
        }
        runs.push(BidiRun {
            byte_range: items[cur_start].byte_start..items[items.len() - 1].byte_end,
            level: items[cur_start].level,
        });
        reorder_runs_l2(&mut runs);
        return runs;
    }

    // X1–X8: Resolve explicit embedding, override, and isolate levels.
    let mut stack = [StatusEntry {
        level: base_level,
        override_dir: None,
        is_isolate: false,
    }; MAX_BIDI_DEPTH as usize + 2];
    let mut stack_len: usize = 1;
    let mut overflow_isolate_count: usize = 0;
    let mut overflow_embedding_count: usize = 0;
    let mut valid_isolate_count: usize = 0;

    // Also record matching (initiator_idx -> pdi_idx) pairs for isolating run sequences.
    let mut isolate_open_stack: Vec<usize> = Vec::new();
    let mut matching_pdi: Vec<Option<usize>> = vec![None; items.len()];
    let mut matching_initiator: Vec<Option<usize>> = vec![None; items.len()];

    for i in 0..items.len() {
        let cls = items[i].orig_class;
        match cls {
            BidiClass::RLE | BidiClass::LRE | BidiClass::RLO | BidiClass::LRO => {
                let is_rtl = matches!(cls, BidiClass::RLE | BidiClass::RLO);
                let ovr = match cls {
                    BidiClass::LRO => Some(BidiClass::L),
                    BidiClass::RLO => Some(BidiClass::R),
                    _ => None,
                };
                let current_level = stack[stack_len - 1].level;
                let next_level = if is_rtl {
                    least_greater_odd(current_level)
                } else {
                    least_greater_even(current_level)
                };
                if next_level <= MAX_BIDI_DEPTH
                    && overflow_isolate_count == 0
                    && overflow_embedding_count == 0
                {
                    stack[stack_len] = StatusEntry {
                        level: next_level,
                        override_dir: ovr,
                        is_isolate: false,
                    };
                    stack_len += 1;
                } else if overflow_isolate_count == 0 {
                    overflow_embedding_count += 1;
                }
                items[i].level = current_level;
            }
            BidiClass::PDF => {
                if overflow_isolate_count == 0 {
                    if overflow_embedding_count > 0 {
                        overflow_embedding_count -= 1;
                    } else if stack_len >= 2 && !stack[stack_len - 1].is_isolate {
                        stack_len -= 1;
                    }
                }
                items[i].level = stack[stack_len - 1].level;
            }
            BidiClass::LRI | BidiClass::RLI | BidiClass::FSI => {
                let top = stack[stack_len - 1];
                items[i].level = top.level;
                if let Some(d) = top.override_dir {
                    items[i].class = d;
                }

                let want_rtl = match cls {
                    BidiClass::LRI => false,
                    BidiClass::RLI => true,
                    BidiClass::FSI => first_strong_level_items(&items, i + 1, items.len()) == 1,
                    _ => false,
                };
                let next_level = if want_rtl {
                    least_greater_odd(top.level)
                } else {
                    least_greater_even(top.level)
                };

                if next_level <= MAX_BIDI_DEPTH
                    && overflow_isolate_count == 0
                    && overflow_embedding_count == 0
                {
                    valid_isolate_count += 1;
                    stack[stack_len] = StatusEntry {
                        level: next_level,
                        override_dir: None,
                        is_isolate: true,
                    };
                    stack_len += 1;
                    isolate_open_stack.push(i);
                } else {
                    overflow_isolate_count += 1;
                }
            }
            BidiClass::PDI => {
                if overflow_isolate_count > 0 {
                    overflow_isolate_count -= 1;
                } else if valid_isolate_count > 0 {
                    overflow_embedding_count = 0;
                    while stack_len > 0 {
                        stack_len -= 1;
                        if stack[stack_len].is_isolate {
                            break;
                        }
                    }
                    valid_isolate_count -= 1;
                    if let Some(open_idx) = isolate_open_stack.pop() {
                        matching_pdi[open_idx] = Some(i);
                        matching_initiator[i] = Some(open_idx);
                    }
                }
                let top = stack[stack_len - 1];
                items[i].level = top.level;
                if let Some(d) = top.override_dir {
                    items[i].class = d;
                }
            }
            BidiClass::BN => {
                items[i].level = stack[stack_len - 1].level;
            }
            _ => {
                let top = stack[stack_len - 1];
                items[i].level = top.level;
                if let Some(d) = top.override_dir {
                    items[i].class = d;
                }
            }
        }
    }

    // X9: Remove LRE, RLE, LRO, RLO, PDF, BN from isolating run sequences and level runs.
    let active: Vec<usize> = (0..items.len())
        .filter(|&i| !items[i].orig_class.is_x9_removed())
        .collect();
    if active.is_empty() {
        return vec![BidiRun {
            byte_range: 0..text.len(),
            level: base_level,
        }];
    }

    // Build level runs over active (non-X9) characters.
    let mut level_runs: Vec<Range<usize>> = Vec::new();
    let mut run_start = 0;
    for a_i in 1..active.len() {
        if items[active[a_i]].level != items[active[run_start]].level {
            level_runs.push(run_start..a_i);
            run_start = a_i;
        }
    }
    level_runs.push(run_start..active.len());

    // Map each original char index -> active index, and active index -> level run index.
    let mut orig_to_active: Vec<Option<usize>> = vec![None; items.len()];
    let mut active_to_run: Vec<usize> = vec![0; active.len()];
    for (r_idx, range) in level_runs.iter().enumerate() {
        for a_idx in range.clone() {
            orig_to_active[active[a_idx]] = Some(a_idx);
            active_to_run[a_idx] = r_idx;
        }
    }

    // Snapshot explicit levels from X1–X8 before I1/I2 mutates `items[..].level` (UAX #9 X10).
    let explicit_levels: Vec<u8> = items.iter().map(|it| it.level).collect();

    // X10 / BD13: Construct isolating run sequences and resolve W1–W7, N0–N2, I1–I2.
    let mut visited_run = vec![false; level_runs.len()];
    for r_idx in 0..level_runs.len() {
        if visited_run[r_idx] {
            continue;
        }
        let first_char = active[level_runs[r_idx].start];
        // Skip runs that start with a matched PDI; they will be attached to their initiator's sequence.
        if items[first_char].orig_class == BidiClass::PDI && matching_initiator[first_char].is_some()
        {
            continue;
        }

        let mut seq_indices: Vec<usize> = Vec::new();
        let mut seq_active_pos: Vec<usize> = Vec::new();
        let mut cur_run = r_idx;
        loop {
            visited_run[cur_run] = true;
            let range = level_runs[cur_run].clone();
            for a_idx in range.clone() {
                seq_indices.push(active[a_idx]);
                seq_active_pos.push(a_idx);
            }
            let last_char = active[range.end - 1];
            if items[last_char].orig_class.is_isolate_initiator() {
                if let Some(pdi_idx) = matching_pdi[last_char] {
                    if let Some(pdi_active) = orig_to_active[pdi_idx] {
                        let next_run = active_to_run[pdi_active];
                        if !visited_run[next_run] {
                            cur_run = next_run;
                            continue;
                        }
                    }
                }
            }
            break;
        }

        if seq_indices.is_empty() {
            continue;
        }

        let seq_level = explicit_levels[seq_indices[0]];
        let first_active = seq_active_pos[0];
        let last_active = *seq_active_pos.last().unwrap();
        let last_orig = *seq_indices.last().unwrap();

        let prev_level = if first_active == 0 {
            base_level
        } else {
            explicit_levels[active[first_active - 1]]
        };
        let next_level = if last_active + 1 >= active.len()
            || (items[last_orig].orig_class.is_isolate_initiator()
                && matching_pdi[last_orig].is_none())
        {
            base_level
        } else {
            explicit_levels[active[last_active + 1]]
        };

        let sos = dir_for_level(prev_level.max(seq_level));
        let eos = dir_for_level(next_level.max(seq_level));

        resolve_weak_types(&mut items, seq_indices.as_slice(), sos);
        resolve_paired_brackets(&mut items, seq_indices.as_slice(), seq_level, sos);
        resolve_neutral_types(&mut items, seq_indices.as_slice(), seq_level, sos, eos);
        resolve_implicit_levels(&mut items, seq_indices.as_slice(), seq_level);
    }

    // L1: Reset S/B and any WS/isolate formatting chars preceding S/B or end of paragraph to base_level.
    let mut reset_run = true;
    for &idx in active.iter().rev() {
        let cls = items[idx].orig_class;
        if matches!(cls, BidiClass::S | BidiClass::B) {
            items[idx].level = base_level;
            reset_run = true;
        } else if reset_run
            && matches!(
                cls,
                BidiClass::WS | BidiClass::LRI | BidiClass::RLI | BidiClass::FSI | BidiClass::PDI
            )
        {
            items[idx].level = base_level;
        } else {
            reset_run = false;
        }
    }

    // Group consecutive active characters with identical resolved levels into BidiRuns.
    // Byte ranges cover each non-X9 character slice; any interleaved X9 chars are skipped by visual_chars/visual_byte_ranges.
    let mut runs: Vec<BidiRun> = Vec::new();
    let mut cur_start = 0usize;
    for a_i in 1..active.len() {
        if items[active[a_i]].level != items[active[cur_start]].level {
            runs.push(BidiRun {
                byte_range: items[active[cur_start]].byte_start..items[active[a_i - 1]].byte_end,
                level: items[active[cur_start]].level,
            });
            cur_start = a_i;
        }
    }
    runs.push(BidiRun {
        byte_range: items[active[cur_start]].byte_start..items[*active.last().unwrap()].byte_end,
        level: items[active[cur_start]].level,
    });

    reorder_runs_l2(&mut runs);
    runs
}

/// UAX #9 L2: Reverse contiguous sequences of runs from `max_level` down to `min_odd_level`.
fn reorder_runs_l2(runs: &mut [BidiRun]) {
    let max_level = runs.iter().map(|r| r.level).max().unwrap_or(0);
    let min_odd_level = runs
        .iter()
        .map(|r| r.level)
        .filter(|&l| (l & 1) == 1)
        .min();

    if let Some(min_odd) = min_odd_level {
        let mut lvl = max_level;
        while lvl >= min_odd {
            let mut i = 0;
            while i < runs.len() {
                if runs[i].level >= lvl {
                    let start = i;
                    while i < runs.len() && runs[i].level >= lvl {
                        i += 1;
                    }
                    runs[start..i].reverse();
                } else {
                    i += 1;
                }
            }
            if lvl == 0 {
                break;
            }
            lvl -= 1;
        }
    }
}

/// Convenience helper that resolves `text` into visually-ordered runs and
/// renders the visual left-to-right string (with RTL characters reversed and
/// paired brackets mirrored).
pub fn visual_reorder_text(text: &str, base_dir: BaseDirection) -> String {
    if text.is_empty() {
        return String::new();
    }
    if base_dir != BaseDirection::Rtl && is_fast_ltr_str(text) {
        return String::from(text);
    }
    let runs = resolve_bidi_runs(text, base_dir);
    let mut out = String::with_capacity(text.len());
    for run in &runs {
        for ch in run.visual_chars(text) {
            out.push(ch);
        }
    }
    out
}

/// Shapes Arabic letters contextually (Presentation Forms-B/A + Lam-Alef ligatures)
/// and applies UAX #9 visual reordering in a single convenience pass.
pub fn shape_and_reorder_bidi(text: &str, base_dir: BaseDirection) -> String {
    let shaped = crate::arabic_shaping::shape_arabic(text);
    visual_reorder_text(&shaped, base_dir)
}

/// Returns the logical UTF-8 byte range in `text` for each visually-ordered character
/// left to right across the resolved [`BidiRun`]s (excluding X9 formatting controls).
pub fn visual_byte_ranges(text: &str, base_dir: BaseDirection) -> Vec<Range<usize>> {
    if text.is_empty() {
        return Vec::new();
    }
    if base_dir != BaseDirection::Rtl {
        if is_printable_ascii_swar(text.as_bytes()) {
            return (0..text.len()).map(|i| i..(i + 1)).collect();
        }
        if is_fast_ltr_str(text) {
            return text
                .char_indices()
                .map(|(off, ch)| off..(off + ch.len_utf8()))
                .collect();
        }
    }
    let runs = resolve_bidi_runs(text, base_dir);
    let mut out = Vec::new();
    for run in &runs {
        let s = run.slice(text);
        let base = run.byte_range.start;
        let ranges = s
            .char_indices()
            .filter(|&(_, ch)| !classify_char(ch).is_x9_removed())
            .map(|(off, ch)| (base + off)..(base + off + ch.len_utf8()));
        if run.is_rtl() {
            for r in ranges.collect::<Vec<_>>().into_iter().rev() {
                out.push(r);
            }
        } else {
            for r in ranges {
                out.push(r);
            }
        }
    }
    out
}

/// Maps a logical UTF-8 byte offset (`0..=text.len()`) to a visual caret slot (`0..=char_count`)
/// in left-to-right visual order.
pub fn logical_to_visual_cursor(text: &str, base_dir: BaseDirection, logical_byte: usize) -> usize {
    if text.is_empty() {
        return 0;
    }
    let mut byte = logical_byte.min(text.len());
    while byte > 0 && !text.is_char_boundary(byte) {
        byte -= 1;
    }
    if base_dir != BaseDirection::Rtl {
        if is_printable_ascii_swar(text.as_bytes()) {
            return byte;
        }
        if is_fast_ltr_str(text) {
            return text[..byte].chars().count();
        }
    }
    let runs = resolve_bidi_runs(text, base_dir);
    if runs.is_empty() {
        return 0;
    }
    let base_rtl = (resolve_base_level(text, base_dir) & 1) == 1;
    let total_chars: usize = runs.iter().map(|r| r.slice(text).chars().count()).sum();
    if byte == text.len() {
        return if base_rtl { 0 } else { total_chars };
    }

    let mut vis_offset = 0usize;
    for run in &runs {
        let run_chars = run.slice(text).chars().count();
        if byte >= run.byte_range.start && byte < run.byte_range.end {
            let rel = byte - run.byte_range.start;
            let char_idx = run.slice(text)[..rel.min(run.slice(text).len())]
                .chars()
                .count();
            return if run.is_rtl() {
                vis_offset + run_chars.saturating_sub(char_idx)
            } else {
                vis_offset + char_idx
            };
        }
        vis_offset += run_chars;
    }
    if base_rtl { 0 } else { total_chars }
}

/// Maps a visual caret slot (`0..=char_count` from the left edge) back to a logical
/// UTF-8 byte offset in `text`.
pub fn visual_to_logical_cursor(text: &str, base_dir: BaseDirection, visual_char_pos: usize) -> usize {
    if text.is_empty() {
        return 0;
    }
    if base_dir != BaseDirection::Rtl {
        if is_printable_ascii_swar(text.as_bytes()) {
            return visual_char_pos.min(text.len());
        }
        if is_fast_ltr_str(text) {
            return text
                .char_indices()
                .nth(visual_char_pos)
                .map_or(text.len(), |(o, _)| o);
        }
    }
    let runs = resolve_bidi_runs(text, base_dir);
    if runs.is_empty() {
        return 0;
    }
    let base_rtl = (resolve_base_level(text, base_dir) & 1) == 1;
    let total_chars: usize = runs.iter().map(|r| r.slice(text).chars().count()).sum();
    let vpos = visual_char_pos.min(total_chars);

    let mut vis_offset = 0usize;
    for (idx, run) in runs.iter().enumerate() {
        let slice = run.slice(text);
        let run_chars = slice.chars().count();
        let is_last = idx + 1 == runs.len();
        if vpos < vis_offset + run_chars || (is_last && vpos == vis_offset + run_chars) {
            let local_vis = vpos - vis_offset;
            let logical_char = if run.is_rtl() {
                run_chars.saturating_sub(local_vis)
            } else {
                local_vis
            };
            if logical_char >= run_chars {
                return run.byte_range.end;
            }
            let rel = slice
                .char_indices()
                .nth(logical_char)
                .map_or(slice.len(), |(o, _)| o);
            return run.byte_range.start + rel;
        }
        vis_offset += run_chars;
    }
    if base_rtl { 0 } else { text.len() }
}

/// Shapes Arabic contextual forms + Lam-Alef ligatures on `text`, applies UAX #9 visual
/// reordering, and maps `logical_byte` in the unshaped `text` to the exact visual char
/// caret slot (`0..=visual.chars().count()`) in the returned visual string.
pub fn logical_to_visual_shaped_cursor(
    text: &str,
    base_dir: BaseDirection,
    logical_byte: usize,
) -> (String, usize) {
    if text.is_empty() {
        return (String::new(), 0);
    }
    let mut byte = logical_byte.min(text.len());
    while byte > 0 && !text.is_char_boundary(byte) {
        byte -= 1;
    }
    let (shaped, offsets) = crate::arabic_shaping::shape_arabic_with_offsets(text);
    let shaped_byte = if byte >= text.len() {
        shaped.len()
    } else {
        let mut sbyte = shaped.len();
        let mut cur = 0usize;
        for (ch, &off) in shaped.chars().zip(offsets.iter()) {
            if off >= byte {
                sbyte = cur;
                break;
            }
            cur += ch.len_utf8();
        }
        sbyte
    };
    let visual = visual_reorder_text(&shaped, base_dir);
    let vpos = logical_to_visual_cursor(&shaped, base_dir, shaped_byte);
    (visual, vpos)
}

/// UAX #9 W1–W7: Weak type resolution on an isolating run sequence.
fn resolve_weak_types<S: SeqMap>(items: &mut [CharInfo], seq: S, sos: BidiClass) {
    let n = seq.len();

    // W1: NSM takes the type of the preceding char (or ON if isolate initiator/PDI, or sos at start).
    let mut prev_w1 = sos;
    for pos in 0..n {
        let idx = seq.idx(pos);
        let cls = items[idx].class;
        if cls == BidiClass::NSM {
            let resolved = if prev_w1.is_isolate_initiator() || prev_w1 == BidiClass::PDI {
                BidiClass::ON
            } else {
                prev_w1
            };
            items[idx].class = resolved;
            prev_w1 = resolved;
        } else {
            prev_w1 = cls;
        }
    }

    // W2: Search backward from each EN until the first strong type (L, R, AL, or sos).
    // If AL is found, change EN to AN.
    let mut last_strong = sos;
    for pos in 0..n {
        let idx = seq.idx(pos);
        match items[idx].class {
            BidiClass::L | BidiClass::R | BidiClass::AL => {
                last_strong = items[idx].class;
            }
            BidiClass::EN => {
                if last_strong == BidiClass::AL {
                    items[idx].class = BidiClass::AN;
                }
            }
            _ => {}
        }
    }

    // W3: Change all ALs to R.
    for pos in 0..n {
        let idx = seq.idx(pos);
        if items[idx].class == BidiClass::AL {
            items[idx].class = BidiClass::R;
        }
    }

    // W4: Single ES between two EN -> EN; single CS between two EN or two AN -> EN/AN.
    for pos in 1..n.saturating_sub(1) {
        let prev = items[seq.idx(pos - 1)].class;
        let curr = items[seq.idx(pos)].class;
        let next = items[seq.idx(pos + 1)].class;
        match curr {
            BidiClass::ES if prev == BidiClass::EN && next == BidiClass::EN => {
                items[seq.idx(pos)].class = BidiClass::EN;
            }
            BidiClass::CS if prev == BidiClass::EN && next == BidiClass::EN => {
                items[seq.idx(pos)].class = BidiClass::EN;
            }
            BidiClass::CS if prev == BidiClass::AN && next == BidiClass::AN => {
                items[seq.idx(pos)].class = BidiClass::AN;
            }
            _ => {}
        }
    }

    // W5: Sequence of ET adjacent to EN changes to all EN.
    let mut pos = 0;
    while pos < n {
        if items[seq.idx(pos)].class == BidiClass::ET {
            let start = pos;
            while pos < n && items[seq.idx(pos)].class == BidiClass::ET {
                pos += 1;
            }
            let prev_is_en = start > 0 && items[seq.idx(start - 1)].class == BidiClass::EN;
            let next_is_en = pos < n && items[seq.idx(pos)].class == BidiClass::EN;
            if prev_is_en || next_is_en {
                for p in start..pos {
                    items[seq.idx(p)].class = BidiClass::EN;
                }
            }
        } else {
            pos += 1;
        }
    }

    // W6: Remaining ES, ET, CS become ON.
    for pos in 0..n {
        let idx = seq.idx(pos);
        if matches!(items[idx].class, BidiClass::ES | BidiClass::ET | BidiClass::CS) {
            items[idx].class = BidiClass::ON;
        }
    }

    // W7: Search backward from each EN until the first strong type (L, R, or sos).
    // If L is found, change EN to L.
    let mut last_strong = sos;
    for pos in 0..n {
        let idx = seq.idx(pos);
        match items[idx].class {
            BidiClass::L | BidiClass::R => {
                last_strong = items[idx].class;
            }
            BidiClass::EN => {
                if last_strong == BidiClass::L {
                    items[idx].class = BidiClass::L;
                }
            }
            _ => {}
        }
    }
}

/// Maps strong/number types to their effective neutral-resolution direction (`L` or `R`).
#[inline]
const fn effective_strong_dir(cls: BidiClass) -> Option<BidiClass> {
    match cls {
        BidiClass::L => Some(BidiClass::L),
        BidiClass::R | BidiClass::EN | BidiClass::AN => Some(BidiClass::R),
        _ => None,
    }
}

/// UAX #9 N0 (BD16): O(N) paired-bracket resolution.
///
/// Uses a stack-allocated 63-entry BD16 stack, precomputed strong-direction prefix sums
/// for O(1) interior checks (sound because laminar bracket pairs sorted by ascending
/// `open_pos` never mutate any character strictly inside a subsequent pair), and a
/// monotonic `prev_strong` cursor for O(1)-amortized preceding context lookup.
fn resolve_paired_brackets<S: SeqMap>(
    items: &mut [CharInfo],
    seq: S,
    seq_level: u8,
    sos: BidiClass,
) {
    let n = seq.len();
    let mut stack = [(0usize, '\0'); MAX_BRACKET_STACK];
    let mut stack_len = 0usize;
    let mut pairs: Vec<(usize, usize)> = Vec::new();

    for pos in 0..n {
        let idx = seq.idx(pos);
        if items[idx].class != BidiClass::ON {
            continue;
        }
        let ch = canonical_bracket(items[idx].ch);
        if let Some(expected_close) = opening_to_closing(ch) {
            if stack_len >= MAX_BRACKET_STACK {
                // Per BD16, stop scanning if the bracket stack overflows.
                break;
            }
            stack[stack_len] = (pos, expected_close);
            stack_len += 1;
        } else if is_closing_bracket(ch) {
            // Search stack from top for matching opening bracket.
            let mut found = None;
            let mut s = stack_len;
            while s > 0 {
                s -= 1;
                if stack[s].1 == ch {
                    found = Some(s);
                    break;
                }
            }
            if let Some(found) = found {
                let (open_pos, _) = stack[found];
                pairs.push((open_pos, pos));
                stack_len = found;
            }
        }
    }

    if pairs.is_empty() {
        return;
    }

    // Sort pairs by opening bracket position ascending per BD16.
    pairs.sort_unstable_by_key(|&(open_pos, _)| open_pos);

    let embed_dir = dir_for_level(seq_level);
    let opposite_dir = if embed_dir == BidiClass::L {
        BidiClass::R
    } else {
        BidiClass::L
    };

    // Prefix counts of pre-N0 `embed_dir` and `opposite_dir` strong chars.
    // Small sequences stay entirely on the stack (zero heap allocation).
    let mut stack_prefix = [(0usize, 0usize); 33];
    let mut heap_prefix: Vec<(usize, usize)> = Vec::new();
    let prefix: &mut [(usize, usize)] = if n < stack_prefix.len() {
        &mut stack_prefix[..=n]
    } else {
        heap_prefix.resize(n + 1, (0, 0));
        &mut heap_prefix
    };

    let mut emb_acc = 0usize;
    let mut opp_acc = 0usize;
    prefix[0] = (0, 0);
    for pos in 0..n {
        if let Some(d) = effective_strong_dir(items[seq.idx(pos)].class) {
            if d == embed_dir {
                emb_acc += 1;
            } else {
                opp_acc += 1;
            }
        }
        prefix[pos + 1] = (emb_acc, opp_acc);
    }

    // Monotonic cursor tracking the most recent effective strong direction before `open_pos`.
    // Each pair only mutates positions >= `open_pos`, so positions < `scan_pos` never change.
    let mut scan_pos = 0usize;
    let mut prev_strong = sos;

    for (open_pos, close_pos) in pairs {
        let found_embed = prefix[close_pos].0 > prefix[open_pos + 1].0;
        let found_opposite = !found_embed && prefix[close_pos].1 > prefix[open_pos + 1].1;

        let resolved = if found_embed {
            Some(embed_dir)
        } else if found_opposite {
            while scan_pos < open_pos {
                if let Some(d) = effective_strong_dir(items[seq.idx(scan_pos)].class) {
                    prev_strong = d;
                }
                scan_pos += 1;
            }
            if prev_strong == opposite_dir {
                Some(opposite_dir)
            } else {
                Some(embed_dir)
            }
        } else {
            None
        };

        if let Some(dir) = resolved {
            items[seq.idx(open_pos)].class = dir;
            items[seq.idx(close_pos)].class = dir;
            // N0 bullet c: any NSM immediately following a resolved bracket inherits `dir`.
            for pos in [open_pos, close_pos] {
                let mut k = pos + 1;
                while k < n && items[seq.idx(k)].orig_class == BidiClass::NSM {
                    items[seq.idx(k)].class = dir;
                    k += 1;
                }
            }
        }
    }
}

/// UAX #9 N1 & N2: Neutral and isolate formatting resolution.
fn resolve_neutral_types<S: SeqMap>(
    items: &mut [CharInfo],
    seq: S,
    seq_level: u8,
    sos: BidiClass,
    eos: BidiClass,
) {
    let n = seq.len();
    let embed_dir = dir_for_level(seq_level);
    let mut pos = 0;
    while pos < n {
        if items[seq.idx(pos)].class.is_neutral_or_isolate() {
            let start = pos;
            while pos < n && items[seq.idx(pos)].class.is_neutral_or_isolate() {
                pos += 1;
            }
            let leading = if start == 0 {
                sos
            } else {
                effective_strong_dir(items[seq.idx(start - 1)].class).unwrap_or(embed_dir)
            };
            let trailing = if pos >= n {
                eos
            } else {
                effective_strong_dir(items[seq.idx(pos)].class).unwrap_or(embed_dir)
            };
            // N1 if leading == trailing, else N2 (embed_dir).
            let resolved = if leading == trailing {
                leading
            } else {
                embed_dir
            };
            for p in start..pos {
                items[seq.idx(p)].class = resolved;
            }
        } else {
            pos += 1;
        }
    }
}

/// UAX #9 I1 & I2: Implicit embedding level resolution.
fn resolve_implicit_levels<S: SeqMap>(items: &mut [CharInfo], seq: S, seq_level: u8) {
    let n = seq.len();
    let is_even = (seq_level & 1) == 0;
    for pos in 0..n {
        let idx = seq.idx(pos);
        let cls = items[idx].class;
        if is_even {
            match cls {
                BidiClass::R => items[idx].level = seq_level.saturating_add(1),
                BidiClass::AN | BidiClass::EN => items[idx].level = seq_level.saturating_add(2),
                _ => {}
            }
        } else {
            match cls {
                BidiClass::L | BidiClass::EN | BidiClass::AN => {
                    items[idx].level = seq_level.saturating_add(1)
                }
                _ => {}
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_arabic_hebrew_latin_digits_punctuation_and_isolates() {
        assert_eq!(classify_char('A'), BidiClass::L);
        assert_eq!(classify_char('z'), BidiClass::L);
        assert_eq!(classify_char('א'), BidiClass::R); // Hebrew Alef
        assert_eq!(classify_char('ש'), BidiClass::R); // Hebrew Shin
        assert_eq!(classify_char('م'), BidiClass::AL); // Arabic Meem
        assert_eq!(classify_char('ع'), BidiClass::AL); // Arabic Ain
        assert_eq!(classify_char('5'), BidiClass::EN);
        assert_eq!(classify_char('\u{0665}'), BidiClass::AN); // Arabic-Indic 5
        assert_eq!(classify_char('+'), BidiClass::ES);
        assert_eq!(classify_char('$'), BidiClass::ET);
        assert_eq!(classify_char(','), BidiClass::CS);
        assert_eq!(classify_char(' '), BidiClass::WS);
        assert_eq!(classify_char('('), BidiClass::ON);
        assert_eq!(classify_char('\u{2066}'), BidiClass::LRI);
        assert_eq!(classify_char('\u{2067}'), BidiClass::RLI);
        assert_eq!(classify_char('\u{2068}'), BidiClass::FSI);
        assert_eq!(classify_char('\u{2069}'), BidiClass::PDI);
    }

    #[test]
    fn mixed_english_and_arabic_visual_reordering_ltr_base() {
        // LTR paragraph: "Hello مرحبا world"
        let text = "Hello مرحبا world";
        assert_eq!(resolve_base_level(text, BaseDirection::Auto), 0);

        let runs = resolve_bidi_runs(text, BaseDirection::Auto);
        assert_eq!(runs.len(), 3);
        assert_eq!(runs[0].slice(text), "Hello ");
        assert!(!runs[0].is_rtl());
        assert_eq!(runs[1].slice(text), "مرحبا");
        assert!(runs[1].is_rtl());
        assert_eq!(runs[2].slice(text), " world");
        assert!(!runs[2].is_rtl());

        // Visual string reverses only the Arabic run.
        let visual = visual_reorder_text(text, BaseDirection::Auto);
        assert_eq!(visual, "Hello ابحرم world");
    }

    #[test]
    fn mixed_hebrew_and_english_visual_reordering_rtl_base() {
        // RTL paragraph: "שלום Hello עולם"
        let text = "שלום Hello עולם";
        assert_eq!(resolve_base_level(text, BaseDirection::Auto), 1);

        let runs = resolve_bidi_runs(text, BaseDirection::Auto);
        assert_eq!(runs.len(), 3);
        // Visually left-to-right in an RTL paragraph:
        // leftmost is the last RTL word ("עולם"), middle is LTR ("Hello"), rightmost is first RTL word ("שלום").
        assert_eq!(runs[0].slice(text), " עולם");
        assert!(runs[0].is_rtl());
        assert_eq!(runs[1].slice(text), "Hello");
        assert!(!runs[1].is_rtl());
        assert_eq!(runs[2].slice(text), "שלום ");
        assert!(runs[2].is_rtl());

        let visual = visual_reorder_text(text, BaseDirection::Auto);
        assert_eq!(visual, "םלוע Hello םולש");
    }

    #[test]
    fn rtl_paired_bracket_mirroring() {
        // RTL text containing paired brackets: "שלום (עולם) [א] {ב} <ג>"
        let text = "שלום (עולם)";
        let runs = resolve_bidi_runs(text, BaseDirection::Rtl);
        assert_eq!(runs.len(), 1);
        assert!(runs[0].is_rtl());

        // Logical: ש ל ו ם   ( ע ו ל ם )
        // Reversed + mirrored: ( ם ל ו ע )   ם ו ל ש
        let visual = visual_reorder_text(text, BaseDirection::Rtl);
        assert_eq!(visual, "(םלוע) םולש");

        // Verify all four required ASCII bracket pairs mirror cleanly in RTL.
        let brackets = "א(ב)[ג]{ד}<ה>";
        let visual_brackets = visual_reorder_text(brackets, BaseDirection::Rtl);
        assert_eq!(visual_brackets, "<ה>{ד}[ג](ב)א");
    }

    #[test]
    fn numbers_and_weak_types_in_rtl_context() {
        // Arabic text with European digits and currency: "سعر $12.50 ريال"
        let text = "سعر $12.50 ريال";
        let runs = resolve_bidi_runs(text, BaseDirection::Auto);
        // Numbers stay LTR (level 2) inside the RTL paragraph (level 1).
        let num_run = runs.iter().find(|r| r.slice(text).contains("12.50")).unwrap();
        assert!(!num_run.is_rtl());
        assert_eq!(num_run.level, 2);

        let visual = visual_reorder_text(text, BaseDirection::Auto);
        // Digits "12.50" must NOT be reversed to "05.21".
        assert!(visual.contains("12.50"));
    }

    #[test]
    fn explicit_isolates_lri_rli_fsi_pdi() {
        // Isolate an RTL phrase inside LTR using RLI ... PDI, followed by LTR digits.
        let text = "Key: \u{2067}אבג\u{2069} 123";
        let runs = resolve_bidi_runs(text, BaseDirection::Ltr);
        let rtl_run = runs.iter().find(|r| r.slice(text) == "אבג").unwrap();
        assert!(rtl_run.is_rtl());
        assert_eq!(rtl_run.level, 1);

        // Trailing " 123" stays at level 0 (LTR) and appears to the right of the isolate.
        let last_run = runs.last().unwrap();
        assert!(!last_run.is_rtl());
        assert!(last_run.slice(text).contains("123"));

        // FSI auto-detects RTL from Arabic inside the isolate.
        let fsi_text = "A \u{2068}مرحبا\u{2069} B";
        let fsi_runs = resolve_bidi_runs(fsi_text, BaseDirection::Ltr);
        let ar_run = fsi_runs.iter().find(|r| r.slice(fsi_text) == "مرحبا").unwrap();
        assert!(ar_run.is_rtl());
        assert_eq!(ar_run.level, 1);
    }

    #[test]
    fn empty_and_pure_ltr_inputs() {
        assert!(resolve_bidi_runs("", BaseDirection::Auto).is_empty());
        let runs = resolve_bidi_runs("SexOS 2026!", BaseDirection::Auto);
        assert_eq!(runs.len(), 1);
        assert_eq!(runs[0].level, 0);
        assert_eq!(runs[0].slice("SexOS 2026!"), "SexOS 2026!");
    }

    #[test]
    fn logical_and_visual_cursor_mapping_for_rtl_and_mixed() {
        // Pure RTL: "أبج" (3 chars, 6 bytes)
        let rtl = "أبج";
        assert_eq!(logical_to_visual_cursor(rtl, BaseDirection::Rtl, 0), 3);
        assert_eq!(logical_to_visual_cursor(rtl, BaseDirection::Rtl, 2), 2);
        assert_eq!(logical_to_visual_cursor(rtl, BaseDirection::Rtl, 4), 1);
        assert_eq!(logical_to_visual_cursor(rtl, BaseDirection::Rtl, 6), 0);

        assert_eq!(visual_to_logical_cursor(rtl, BaseDirection::Rtl, 3), 0);
        assert_eq!(visual_to_logical_cursor(rtl, BaseDirection::Rtl, 2), 2);
        assert_eq!(visual_to_logical_cursor(rtl, BaseDirection::Rtl, 1), 4);
        assert_eq!(visual_to_logical_cursor(rtl, BaseDirection::Rtl, 0), 6);

        // Mixed RTL with embedded LTR number: "سعر 125 ريال"
        let mixed = "سعر 125 ريال";
        let ranges = visual_byte_ranges(mixed, BaseDirection::Rtl);
        assert_eq!(ranges.len(), mixed.chars().count());
        let vis_str: String = ranges.iter().map(|r| mixed[r.clone()].chars().next().unwrap()).collect();
        // Digits "125" stay in LTR order inside the RTL visual string.
        assert!(vis_str.contains("125"), "vis={vis_str}");

        // Pure LTR round-trip
        let ltr = "Hello";
        for i in 0..=ltr.len() {
            assert_eq!(logical_to_visual_cursor(ltr, BaseDirection::Ltr, i), i);
            assert_eq!(visual_to_logical_cursor(ltr, BaseDirection::Ltr, i), i);
        }
    }

    #[test]
    fn shapes_and_reorders_arabic_with_lam_alef() {
        // "سلام 2026" -> shaped Arabic + LTR digits reordered cleanly
        let out = shape_and_reorder_bidi("سلام 2026", BaseDirection::Auto);
        assert!(out.contains("2026"), "{out}");
        // Lam-Alef ligature U+FEFC is present in visual output
        assert!(out.contains('\u{FEFC}'), "{out:?}");

        // Lam-Alef cursor mapping: "سلام" (8 bytes, 4 logical chars -> 3 shaped glyphs).
        let salam = "سلام";
        let (vis0, c0) = logical_to_visual_shaped_cursor(salam, BaseDirection::Rtl, 0);
        let (_, c2) = logical_to_visual_shaped_cursor(salam, BaseDirection::Rtl, 2);
        let (_, c4) = logical_to_visual_shaped_cursor(salam, BaseDirection::Rtl, 4);
        let (_, c6) = logical_to_visual_shaped_cursor(salam, BaseDirection::Rtl, 6);
        let (_, c8) = logical_to_visual_shaped_cursor(salam, BaseDirection::Rtl, 8);
        assert_eq!(vis0.chars().count(), 3);
        assert_eq!(c0, 3); // before س (rightmost)
        assert_eq!(c2, 2); // before لا
        assert_eq!(c4, 1); // inside لا ligature (maps to same glyph boundary as after لا)
        assert_eq!(c6, 1); // before م
        assert_eq!(c8, 0); // end of string (leftmost)
    }
}
