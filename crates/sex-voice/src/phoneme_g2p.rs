// SPDX-License-Identifier: GPL-3.0-only
//! Deterministic `#![no_std]` + `alloc` English text normalizer and
//! lexicon + rule-based Grapheme-to-Phoneme (G2P) converter.
//!
//! Emits ARPAbet [`Phoneme`] tokens with lexical stress (`0`, `1`, `2`)
//! and punctuation pause markers for on-device SexOS TTS synthesis.

use alloc::string::String;
use alloc::vec::Vec;

/// Lexical stress levels matching CMUdict / ARPAbet conventions.
pub const STRESS_NONE: u8 = 0;
pub const STRESS_PRIMARY: u8 = 1;
pub const STRESS_SECONDARY: u8 = 2;

/// Punctuation-driven pause and clause-boundary categories.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PauseKind {
    /// Comma, semicolon, colon, or dash pause.
    Short,
    /// Declarative sentence-ending pause (`.`).
    Period,
    /// Interrogative sentence-ending pause (`?`).
    Question,
    /// Exclamatory sentence-ending pause (`!`).
    Exclamation,
}

/// ARPAbet phoneme inventory (39 English phonemes) plus punctuation pauses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phoneme {
    // Vowels (15)
    AA, // odd
    AE, // at
    AH, // hut
    AO, // ought
    AW, // cow
    AY, // hide
    EH, // Ed
    ER, // hurt
    EY, // ate
    IH, // it
    IY, // eat
    OW, // oat
    OY, // toy
    UH, // hood
    UW, // two
    // Stops (6)
    P,
    B,
    T,
    D,
    K,
    G,
    // Affricates (2)
    CH,
    JH,
    // Fricatives (9)
    F,
    V,
    TH,
    DH,
    S,
    Z,
    SH,
    ZH,
    HH,
    // Nasals (3)
    M,
    N,
    NG,
    // Liquids & Glides (4)
    L,
    R,
    W,
    Y,
    // Punctuation pause marker
    Pause(PauseKind),
}

impl Phoneme {
    /// Returns `true` for the 15 ARPAbet vowels.
    pub const fn is_vowel(self) -> bool {
        matches!(
            self,
            Self::AA
                | Self::AE
                | Self::AH
                | Self::AO
                | Self::AW
                | Self::AY
                | Self::EH
                | Self::ER
                | Self::EY
                | Self::IH
                | Self::IY
                | Self::OW
                | Self::OY
                | Self::UH
                | Self::UW
        )
    }

    /// Returns `true` if the phoneme is a diphthong.
    pub const fn is_diphthong(self) -> bool {
        matches!(self, Self::AW | Self::AY | Self::EY | Self::OW | Self::OY)
    }

    /// Returns `true` if the phoneme is a voiced speech sound.
    pub const fn is_voiced(self) -> bool {
        self.is_vowel()
            || matches!(
                self,
                Self::B
                    | Self::D
                    | Self::G
                    | Self::JH
                    | Self::V
                    | Self::DH
                    | Self::Z
                    | Self::ZH
                    | Self::M
                    | Self::N
                    | Self::NG
                    | Self::L
                    | Self::R
                    | Self::W
                    | Self::Y
            )
    }

    /// Returns `true` if this token is a pause marker.
    pub const fn is_pause(self) -> bool {
        matches!(self, Self::Pause(_))
    }
}

/// A single phoneme emitted by [`text_to_phonemes`] with lexical stress (`0`, `1`, `2`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhonemeToken {
    pub phoneme: Phoneme,
    /// Lexical stress: `0` = none/unstressed, `1` = primary, `2` = secondary.
    pub stress: u8,
}

impl PhonemeToken {
    pub const fn new(phoneme: Phoneme, stress: u8) -> Self {
        Self { phoneme, stress }
    }

    pub const fn pause(kind: PauseKind) -> Self {
        Self {
            phoneme: Phoneme::Pause(kind),
            stress: STRESS_NONE,
        }
    }
}

const ONES: [&str; 20] = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
];

const TENS: [&str; 10] = [
    "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
];

fn push_under_thousand(n: u32, out: &mut String, need_space: &mut bool) {
    let hundreds = n / 100;
    let rem = n % 100;
    if hundreds > 0 {
        if *need_space {
            out.push(' ');
        }
        out.push_str(ONES[hundreds as usize]);
        out.push_str(" hundred");
        *need_space = true;
    }
    if rem > 0 {
        if *need_space {
            out.push(' ');
        }
        if rem < 20 {
            out.push_str(ONES[rem as usize]);
        } else {
            let t = rem / 10;
            let o = rem % 10;
            out.push_str(TENS[t as usize]);
            if o > 0 {
                out.push(' ');
                out.push_str(ONES[o as usize]);
            }
        }
        *need_space = true;
    }
}

fn write_integer(mut n: u32, out: &mut String) {
    if n == 0 {
        out.push_str("zero");
        return;
    }
    if n > 999_999 {
        // Fallback: spell digits individually for integers above 999,999 (stack buffer, zero alloc).
        let mut digits = [0u8; 10];
        let mut count = 0usize;
        while n > 0 {
            digits[count] = (n % 10) as u8;
            n /= 10;
            count += 1;
        }
        for i in (0..count).rev() {
            if i + 1 < count {
                out.push(' ');
            }
            out.push_str(ONES[digits[i] as usize]);
        }
        return;
    }
    let thousands = n / 1000;
    let rem = n % 1000;
    let mut need_space = false;
    if thousands > 0 {
        push_under_thousand(thousands, out, &mut need_space);
        out.push_str(" thousand");
    }
    if rem > 0 {
        push_under_thousand(rem, out, &mut need_space);
    }
}

/// Expands an integer in `0..=999_999` into English words.
pub fn expand_integer(n: u32) -> String {
    let mut out = String::with_capacity(32);
    write_integer(n, &mut out);
    out
}

fn write_digits_individually(digits: &str, out: &mut String) {
    for (i, b) in digits.bytes().enumerate() {
        if b.is_ascii_digit() {
            if i > 0 {
                out.push(' ');
            }
            out.push_str(ONES[(b - b'0') as usize]);
        }
    }
}

fn parse_u32_with_commas(s: &str) -> Option<u32> {
    if s.is_empty() {
        return None;
    }
    let mut val: u32 = 0;
    let mut saw_digit = false;
    for b in s.bytes() {
        if b == b',' {
            continue;
        }
        if !b.is_ascii_digit() {
            return None;
        }
        saw_digit = true;
        val = val.checked_mul(10)?.checked_add((b - b'0') as u32)?;
    }
    saw_digit.then_some(val)
}

fn write_decimal(num_str: &str, out: &mut String) -> bool {
    if let Some((int_part, frac_part)) = num_str.split_once('.') {
        let Some(int_val) = parse_u32_with_commas(int_part) else {
            return false;
        };
        if frac_part.is_empty() || !frac_part.bytes().all(|b| b.is_ascii_digit()) {
            return false;
        }
        write_integer(int_val, out);
        out.push_str(" point ");
        write_digits_individually(frac_part, out);
        true
    } else if let Some(val) = parse_u32_with_commas(num_str) {
        write_integer(val, out);
        true
    } else {
        false
    }
}

fn write_currency(body: &str, out: &mut String) -> bool {
    if body.is_empty() {
        return false;
    }
    if let Some((dollars_str, cents_str)) = body.split_once('.') {
        let Some(dollars) = parse_u32_with_commas(dollars_str) else {
            return false;
        };
        if cents_str.is_empty() || !cents_str.bytes().all(|b| b.is_ascii_digit()) {
            return false;
        }
        let cb = cents_str.as_bytes();
        // Normalize 1- or 2-digit cents ("$1.5" -> 50 cents, "$1.05" -> 5 cents).
        let cents: u32 = if cb.len() == 1 {
            ((cb[0] - b'0') as u32) * 10
        } else {
            ((cb[0] - b'0') as u32) * 10 + ((cb[1] - b'0') as u32)
        };
        let mut wrote_dollars = false;
        if dollars > 0 || cents == 0 {
            write_integer(dollars, out);
            out.push_str(if dollars == 1 { " dollar" } else { " dollars" });
            wrote_dollars = true;
        }
        if cents > 0 {
            if wrote_dollars {
                out.push_str(" and ");
            }
            write_integer(cents, out);
            out.push_str(if cents == 1 { " cent" } else { " cents" });
        }
        true
    } else if let Some(dollars) = parse_u32_with_commas(body) {
        write_integer(dollars, out);
        out.push_str(if dollars == 1 { " dollar" } else { " dollars" });
        true
    } else {
        false
    }
}

fn expand_unit_suffix(unit: &str, plural: bool) -> Option<&'static str> {
    match unit {
        "ms" => Some(if plural { "milliseconds" } else { "millisecond" }),
        "Hz" | "hz" => Some("hertz"),
        "kHz" | "khz" => Some("kilohertz"),
        "MHz" | "mhz" => Some("megahertz"),
        "GHz" | "ghz" => Some("gigahertz"),
        "dB" | "db" => Some(if plural { "decibels" } else { "decibel" }),
        "km" => Some(if plural { "kilometers" } else { "kilometer" }),
        "cm" => Some(if plural { "centimeters" } else { "centimeter" }),
        "mm" => Some(if plural { "millimeters" } else { "millimeter" }),
        "kg" => Some(if plural { "kilograms" } else { "kilogram" }),
        "fps" => Some("frames per second"),
        _ => None,
    }
}

#[inline]
fn expand_abbreviation(token: &str) -> Option<&'static str> {
    // All supported abbreviations are 2..=5 ASCII bytes ("ms" .. "Prof.").
    let len = token.len();
    if !(2..=5).contains(&len) {
        return None;
    }
    match token {
        "Dr." | "dr." => Some("doctor"),
        "Mr." | "mr." => Some("mister"),
        "Mrs." | "mrs." => Some("missus"),
        "Ms." | "ms." => Some("miz"),
        "Prof." | "prof." => Some("professor"),
        "St." | "st." => Some("street"),
        "Ave." | "ave." => Some("avenue"),
        "vs." | "Vs." => Some("versus"),
        "etc." => Some("et cetera"),
        "ms" => Some("milliseconds"),
        "Hz" | "hz" => Some("hertz"),
        "kHz" | "khz" => Some("kilohertz"),
        "MHz" | "mhz" => Some("megahertz"),
        "GHz" | "ghz" => Some("gigahertz"),
        "dB" | "db" => Some("decibels"),
        "fps" => Some("frames per second"),
        _ => None,
    }
}

#[inline(always)]
fn is_trailing_punct_byte(b: u8) -> bool {
    matches!(b, b'.' | b',' | b'?' | b'!' | b';' | b':')
}

/// Splits `raw` into `(core, trail)` stripping trailing ASCII punctuation in O(1) per byte.
/// Safe on all UTF-8 because ASCII bytes `< 0x80` never appear inside multi-byte sequences.
#[inline]
fn split_trailing_punct(raw: &str) -> (&str, &str) {
    let bytes = raw.as_bytes();
    let mut end = bytes.len();
    while end > 0 && is_trailing_punct_byte(bytes[end - 1]) {
        end -= 1;
    }
    (&raw[..end], &raw[end..])
}

/// Normalizes a single whitespace-delimited token directly into `out`.
/// Returns `true` if the token was transformed, or `false` if `raw` should be kept verbatim.
#[inline]
fn normalize_token_into(raw: &str, out: &mut String) -> bool {
    // 1. Check exact abbreviation match first (so "Dr." and "St." keep their period).
    if let Some(expanded) = expand_abbreviation(raw) {
        out.push_str(expanded);
        return true;
    }

    let (core, trail) = split_trailing_punct(raw);

    // Check if `core` + '.' is an abbreviation (e.g. "Dr.," where trail starts with '.').
    if trail.as_bytes().first() == Some(&b'.') {
        let with_dot = &raw[..core.len() + 1];
        if let Some(expanded) = expand_abbreviation(with_dot) {
            out.push_str(expanded);
            out.push_str(&trail[1..]);
            return true;
        }
    }

    // 2. Standalone abbreviation without trailing period (e.g. "Hz," or "ms.").
    if let Some(expanded) = expand_abbreviation(core) {
        out.push_str(expanded);
        out.push_str(trail);
        return true;
    }

    // Fast reject: if `core` does not start with '$', ASCII digit, or ',' (numbers/currency/units),
    // none of rules 3-6 can match.
    let first = match core.as_bytes().first() {
        Some(&b) => b,
        None => return false,
    };

    // 3. Currency: "$..."
    if first == b'$' {
        let start_len = out.len();
        if write_currency(&core[1..], out) {
            out.push_str(trail);
            return true;
        }
        out.truncate(start_len);
        return false;
    }

    if !(first.is_ascii_digit() || first == b',') {
        return false;
    }

    // 4. Percentage: "...%"
    if let Some(rest) = core.strip_suffix('%') {
        let start_len = out.len();
        if write_decimal(rest, out) {
            out.push_str(" percent");
            out.push_str(trail);
            return true;
        }
        out.truncate(start_len);
    }

    // 5. Number + unit attached (e.g. "440Hz", "16ms", "24kHz").
    if let Some(split_idx) = core.bytes().position(|b| b.is_ascii_alphabetic()) {
        if split_idx > 0 {
            let num_part = &core[..split_idx];
            let unit_part = &core[split_idx..];
            let is_singular = num_part == "1";
            if let Some(expanded_unit) = expand_unit_suffix(unit_part, !is_singular) {
                let start_len = out.len();
                if write_decimal(num_part, out) {
                    out.push(' ');
                    out.push_str(expanded_unit);
                    out.push_str(trail);
                    return true;
                }
                out.truncate(start_len);
            }
        }
    }

    // 6. Plain integer or decimal number.
    let start_len = out.len();
    if write_decimal(core, out) {
        out.push_str(trail);
        return true;
    }
    out.truncate(start_len);
    false
}

/// Normalizes raw English text into speakable words for TTS.
///
/// Expands:
/// - Integers `0..=999_999` (and decimal values)
/// - Currency amounts (`$42`, `$1.50`, `$0.25`)
/// - Percentages (`50%`, `12.5%`)
/// - Common abbreviations & units (`Dr.`, `St.`, `ms`, `Hz`, `kHz`, `240Hz`, `16ms`)
pub fn normalize_text_for_tts(input: &str) -> String {
    let mut out = String::with_capacity(input.len() + (input.len() >> 2));

    if input.is_ascii() {
        for raw in input.split_ascii_whitespace() {
            if !out.is_empty() {
                out.push(' ');
            }
            if !normalize_token_into(raw, &mut out) {
                out.push_str(raw);
            }
        }
    } else {
        for raw in input.split_whitespace() {
            if !out.is_empty() {
                out.push(' ');
            }
            if !normalize_token_into(raw, &mut out) {
                out.push_str(raw);
            }
        }
    }

    out
}

/// Compact built-in English pronunciation lexicon for high-frequency words,
/// numbers, units, and SexOS UI / screen-reader vocabulary.
const fn p(ph: Phoneme) -> PhonemeToken {
    PhonemeToken::new(ph, STRESS_NONE)
}
const fn p1(ph: Phoneme) -> PhonemeToken {
    PhonemeToken::new(ph, STRESS_PRIMARY)
}
const fn p2(ph: Phoneme) -> PhonemeToken {
    PhonemeToken::new(ph, STRESS_SECONDARY)
}

/// O(1) length-switched English pronunciation lexicon lookup directly on lowercase ASCII bytes
/// (zero UTF-8 re-validation overhead).
#[inline]
fn lookup_lexicon_bytes(word: &[u8]) -> Option<&'static [PhonemeToken]> {
    use Phoneme::*;
    macro_rules! lex {
        ($($w:literal => [$($tok:expr),+ $(,)?]),+ $(,)?) => {
            match word {
                $(
                    $w => {
                        const ENTRY: &[PhonemeToken] = &[$($tok),+];
                        Some(ENTRY)
                    }
                )+
                _ => None,
            }
        };
    }
    lex! {
        // Articles, pronouns, conjunctions, prepositions
        b"a" => [p(AH)],
        b"an" => [p(AE), p(N)],
        b"the" => [p(DH), p(AH)],
        b"and" => [p(AE), p(N), p(D)],
        b"or" => [p1(AO), p(R)],
        b"but" => [p(B), p1(AH), p(T)],
        b"of" => [p(AH), p(V)],
        b"to" => [p(T), p(UW)],
        b"in" => [p(IH), p(N)],
        b"on" => [p1(AA), p(N)],
        b"at" => [p(AE), p(T)],
        b"for" => [p(F), p(AO), p(R)],
        b"with" => [p(W), p(IH), p(DH)],
        b"from" => [p(F), p(R), p(AH), p(M)],
        b"by" => [p(B), p1(AY)],
        b"is" => [p(IH), p(Z)],
        b"are" => [p1(AA), p(R)],
        b"was" => [p(W), p(AH), p(Z)],
        b"were" => [p(W), p1(ER)],
        b"be" => [p(B), p1(IY)],
        b"have" => [p(HH), p1(AE), p(V)],
        b"has" => [p(HH), p1(AE), p(Z)],
        b"do" => [p(D), p1(UW)],
        b"does" => [p(D), p1(AH), p(Z)],
        b"not" => [p(N), p1(AA), p(T)],
        b"no" => [p(N), p1(OW)],
        b"yes" => [p(Y), p1(EH), p(S)],
        b"i" => [p1(AY)],
        b"you" => [p(Y), p1(UW)],
        b"your" => [p(Y), p1(AO), p(R)],
        b"we" => [p(W), p1(IY)],
        b"they" => [p(DH), p1(EY)],
        b"it" => [p(IH), p(T)],
        b"this" => [p(DH), p1(IH), p(S)],
        b"that" => [p(DH), p1(AE), p(T)],
        b"what" => [p(W), p1(AH), p(T)],
        b"where" => [p(W), p1(EH), p(R)],
        b"when" => [p(W), p1(EH), p(N)],
        b"who" => [p(HH), p1(UW)],
        b"why" => [p(W), p1(AY)],
        b"how" => [p(HH), p1(AW)],
        b"can" => [p(K), p1(AE), p(N)],
        b"will" => [p(W), p1(IH), p(L)],
        b"all" => [p1(AO), p(L)],
        b"new" => [p(N), p1(UW)],
        b"now" => [p(N), p1(AW)],
        b"out" => [p1(AW), p(T)],
        b"up" => [p1(AH), p(P)],
        b"down" => [p(D), p1(AW), p(N)],
        // Numbers
        b"zero" => [p(Z), p1(IH), p(R), p(OW)],
        b"one" => [p(W), p1(AH), p(N)],
        b"two" => [p(T), p1(UW)],
        b"three" => [p(TH), p(R), p1(IY)],
        b"four" => [p(F), p1(AO), p(R)],
        b"five" => [p(F), p1(AY), p(V)],
        b"six" => [p(S), p1(IH), p(K), p(S)],
        b"seven" => [p(S), p1(EH), p(V), p(AH), p(N)],
        b"eight" => [p1(EY), p(T)],
        b"nine" => [p(N), p1(AY), p(N)],
        b"ten" => [p(T), p1(EH), p(N)],
        b"eleven" => [p(IH), p(L), p1(EH), p(V), p(AH), p(N)],
        b"twelve" => [p(T), p(W), p1(EH), p(L), p(V)],
        b"thirteen" => [p(TH), p1(ER), p(T), p2(IY), p(N)],
        b"fourteen" => [p(F), p1(AO), p(R), p(T), p2(IY), p(N)],
        b"fifteen" => [p(F), p1(IH), p(F), p(T), p2(IY), p(N)],
        b"sixteen" => [p(S), p1(IH), p(K), p(S), p(T), p2(IY), p(N)],
        b"seventeen" => [p(S), p1(EH), p(V), p(AH), p(N), p(T), p2(IY), p(N)],
        b"eighteen" => [p1(EY), p(T), p2(IY), p(N)],
        b"nineteen" => [p(N), p1(AY), p(N), p(T), p2(IY), p(N)],
        b"twenty" => [p(T), p(W), p1(EH), p(N), p(T), p(IY)],
        b"thirty" => [p(TH), p1(ER), p(T), p(IY)],
        b"forty" => [p(F), p1(AO), p(R), p(T), p(IY)],
        b"fifty" => [p(F), p1(IH), p(F), p(T), p(IY)],
        b"sixty" => [p(S), p1(IH), p(K), p(S), p(T), p(IY)],
        b"seventy" => [p(S), p1(EH), p(V), p(AH), p(N), p(T), p(IY)],
        b"eighty" => [p1(EY), p(T), p(IY)],
        b"ninety" => [p(N), p1(AY), p(N), p(T), p(IY)],
        b"hundred" => [p(HH), p1(AH), p(N), p(D), p(R), p(AH), p(D)],
        b"thousand" => [p(TH), p1(AW), p(Z), p(AH), p(N), p(D)],
        b"point" => [p(P), p1(OY), p(N), p(T)],
        // Currency, percent, abbreviations, units
        b"dollar" => [p(D), p1(AA), p(L), p(ER)],
        b"dollars" => [p(D), p1(AA), p(L), p(ER), p(Z)],
        b"cent" => [p(S), p1(EH), p(N), p(T)],
        b"cents" => [p(S), p1(EH), p(N), p(T), p(S)],
        b"percent" => [p(P), p(ER), p(S), p1(EH), p(N), p(T)],
        b"doctor" => [p(D), p1(AA), p(K), p(T), p(ER)],
        b"mister" => [p(M), p1(IH), p(S), p(T), p(ER)],
        b"street" => [p(S), p(T), p(R), p1(IY), p(T)],
        b"avenue" => [p1(AE), p(V), p(AH), p(N), p(UW)],
        b"hertz" => [p(HH), p1(ER), p(T), p(S)],
        b"kilohertz" => [p(K), p1(IH), p(L), p(AH), p(HH), p2(ER), p(T), p(S)],
        b"millisecond" => [
            p(M),
            p1(IH),
            p(L),
            p(AH),
            p(S),
            p2(EH),
            p(K),
            p(AH),
            p(N),
            p(D),
        ],
        b"milliseconds" => [
            p(M),
            p1(IH),
            p(L),
            p(AH),
            p(S),
            p2(EH),
            p(K),
            p(AH),
            p(N),
            p(D),
            p(Z),
        ],
        b"decibel" => [p(D), p1(EH), p(S), p(AH), p(B), p(EH), p(L)],
        b"decibels" => [p(D), p1(EH), p(S), p(AH), p(B), p(EH), p(L), p(Z)],
        // Common speech & SexOS / Splicy words
        b"hello" => [p(HH), p(AH), p(L), p1(OW)],
        b"world" => [p(W), p1(ER), p(L), p(D)],
        b"welcome" => [p(W), p1(EH), p(L), p(K), p(AH), p(M)],
        b"good" => [p(G), p1(UH), p(D)],
        b"morning" => [p(M), p1(AO), p(R), p(N), p(IH), p(NG)],
        b"please" => [p(P), p(L), p1(IY), p(Z)],
        b"thank" => [p(TH), p1(AE), p(NG), p(K)],
        b"ready" => [p(R), p1(EH), p(D), p(IY)],
        b"voice" => [p(V), p1(OY), p(S)],
        b"audio" => [p1(AO), p(D), p(IY), p(OW)],
        b"speech" => [p(S), p(P), p1(IY), p(CH)],
        b"sound" => [p(S), p1(AW), p(N), p(D)],
        b"screen" => [p(S), p(K), p(R), p1(IY), p(N)],
        b"reader" => [p(R), p1(IY), p(D), p(ER)],
        b"system" => [p(S), p1(IH), p(S), p(T), p(AH), p(M)],
        b"button" => [p(B), p1(AH), p(T), p(AH), p(N)],
        b"window" => [p(W), p1(IH), p(N), p(D), p(OW)],
        b"open" => [p1(OW), p(P), p(AH), p(N)],
        b"close" => [p(K), p(L), p1(OW), p(Z)],
        b"play" => [p(P), p(L), p1(EY)],
        b"pause" => [p(P), p1(AO), p(Z)],
        b"stop" => [p(S), p(T), p1(AA), p(P)],
        b"file" => [p(F), p1(AY), p(L)],
        b"save" => [p(S), p1(EY), p(V)],
        b"time" => [p(T), p1(AY), p(M)],
        b"test" => [p(T), p1(EH), p(S), p(T)],
        b"sexos" => [p(S), p1(EH), p(K), p(S), p2(OW), p(EH), p(S)],
        b"splicy" => [p(S), p(P), p(L), p1(AY), p(S), p(IY)],
    }
}

fn is_ascii_vowel(b: u8) -> bool {
    matches!(b, b'a' | b'e' | b'i' | b'o' | b'u')
}

/// Rule-based English letter-to-sound fallback for out-of-vocabulary lowercase ASCII words.
fn g2p_rules_bytes(bytes: &[u8], out: &mut Vec<PhonemeToken>) {
    use Phoneme::*;
    let len = bytes.len();
    if len == 0 {
        return;
    }

    let start_len = out.len();
    out.reserve(len);
    // Detect silent final 'e' (e.g., "make", "note", "line") when preceded by C + V.
    let has_silent_e = len >= 3
        && bytes[len - 1] == b'e'
        && !is_ascii_vowel(bytes[len - 2])
        && bytes[..len - 2].iter().any(|&b| is_ascii_vowel(b));
    let effective_len = if has_silent_e { len - 1 } else { len };

    let mut i = 0;
    while i < effective_len {
        let rem = &bytes[i..effective_len];
        let b0 = rem[0];

        // First-byte dispatch avoids testing non-matching 2/3/4-letter rules on every char.
        if rem.len() >= 2 {
            let b1 = rem[1];
            match b0 {
                b't' => {
                    if rem.starts_with(b"tion") {
                        out.push(PhonemeToken::new(SH, STRESS_NONE));
                        out.push(PhonemeToken::new(AH, STRESS_NONE));
                        out.push(PhonemeToken::new(N, STRESS_NONE));
                        i += 4;
                        continue;
                    }
                    if rem.starts_with(b"tch") {
                        out.push(PhonemeToken::new(CH, STRESS_NONE));
                        i += 3;
                        continue;
                    }
                    if b1 == b'h' {
                        out.push(PhonemeToken::new(TH, STRESS_NONE));
                        i += 2;
                        continue;
                    }
                }
                b's' => {
                    if rem.starts_with(b"sion") {
                        out.push(PhonemeToken::new(ZH, STRESS_NONE));
                        out.push(PhonemeToken::new(AH, STRESS_NONE));
                        out.push(PhonemeToken::new(N, STRESS_NONE));
                        i += 4;
                        continue;
                    }
                    if b1 == b'h' {
                        out.push(PhonemeToken::new(SH, STRESS_NONE));
                        i += 2;
                        continue;
                    }
                }
                b'i' => {
                    if rem.starts_with(b"igh") {
                        out.push(PhonemeToken::new(AY, STRESS_NONE));
                        i += 3;
                        continue;
                    }
                    if rem.len() == 3 && rem == b"ing" {
                        out.push(PhonemeToken::new(IH, STRESS_NONE));
                        out.push(PhonemeToken::new(NG, STRESS_NONE));
                        i += 3;
                        continue;
                    }
                    if b1 == b'r' {
                        out.push(PhonemeToken::new(ER, STRESS_NONE));
                        i += 2;
                        continue;
                    }
                }
                b'c' => {
                    if b1 == b'h' {
                        out.push(PhonemeToken::new(CH, STRESS_NONE));
                        i += 2;
                        continue;
                    }
                    if b1 == b'k' {
                        out.push(PhonemeToken::new(K, STRESS_NONE));
                        i += 2;
                        continue;
                    }
                }
                b'p' if b1 == b'h' => {
                    out.push(PhonemeToken::new(F, STRESS_NONE));
                    i += 2;
                    continue;
                }
                b'w' if b1 == b'h' => {
                    out.push(PhonemeToken::new(W, STRESS_NONE));
                    i += 2;
                    continue;
                }
                b'n' if b1 == b'g' => {
                    out.push(PhonemeToken::new(NG, STRESS_NONE));
                    i += 2;
                    continue;
                }
                b'q' if b1 == b'u' => {
                    out.push(PhonemeToken::new(K, STRESS_NONE));
                    out.push(PhonemeToken::new(W, STRESS_NONE));
                    i += 2;
                    continue;
                }
                b'e' => match b1 {
                    b'e' | b'a' => {
                        out.push(PhonemeToken::new(IY, STRESS_NONE));
                        i += 2;
                        continue;
                    }
                    b'r' => {
                        out.push(PhonemeToken::new(ER, STRESS_NONE));
                        i += 2;
                        continue;
                    }
                    _ => {}
                },
                b'o' => match b1 {
                    b'o' => {
                        out.push(PhonemeToken::new(UW, STRESS_NONE));
                        i += 2;
                        continue;
                    }
                    b'u' | b'w' => {
                        out.push(PhonemeToken::new(AW, STRESS_NONE));
                        i += 2;
                        continue;
                    }
                    b'i' | b'y' => {
                        out.push(PhonemeToken::new(OY, STRESS_NONE));
                        i += 2;
                        continue;
                    }
                    b'a' => {
                        out.push(PhonemeToken::new(OW, STRESS_NONE));
                        i += 2;
                        continue;
                    }
                    b'r' => {
                        out.push(PhonemeToken::new(AO, STRESS_NONE));
                        out.push(PhonemeToken::new(R, STRESS_NONE));
                        i += 2;
                        continue;
                    }
                    _ => {}
                },
                b'a' => match b1 {
                    b'i' | b'y' => {
                        out.push(PhonemeToken::new(EY, STRESS_NONE));
                        i += 2;
                        continue;
                    }
                    b'u' | b'w' => {
                        out.push(PhonemeToken::new(AO, STRESS_NONE));
                        i += 2;
                        continue;
                    }
                    b'r' => {
                        out.push(PhonemeToken::new(AA, STRESS_NONE));
                        out.push(PhonemeToken::new(R, STRESS_NONE));
                        i += 2;
                        continue;
                    }
                    _ => {}
                },
                b'u' if b1 == b'r' => {
                    out.push(PhonemeToken::new(ER, STRESS_NONE));
                    i += 2;
                    continue;
                }
                _ => {}
            }
            // Deduplicate identical double consonants (e.g., "tt", "ll", "ss").
            if b0 == b1 && !is_ascii_vowel(b0) {
                i += 1;
                continue;
            }
        }

        // Single-letter rules (with silent-e vowel lengthening on the vowel just before final C).
        let is_lengthened = has_silent_e && i + 2 == effective_len;
        let next = if i + 1 < len { Some(bytes[i + 1]) } else { None };

        match b0 {
            b'a' => out.push(PhonemeToken::new(if is_lengthened { EY } else { AE }, 0)),
            b'e' => out.push(PhonemeToken::new(if is_lengthened { IY } else { EH }, 0)),
            b'i' => out.push(PhonemeToken::new(if is_lengthened { AY } else { IH }, 0)),
            b'o' => out.push(PhonemeToken::new(if is_lengthened { OW } else { AA }, 0)),
            b'u' => out.push(PhonemeToken::new(if is_lengthened { UW } else { AH }, 0)),
            b'y' => {
                if i == 0 {
                    out.push(PhonemeToken::new(Y, 0));
                } else if i + 1 == effective_len {
                    out.push(PhonemeToken::new(IY, 0));
                } else {
                    out.push(PhonemeToken::new(IH, 0));
                }
            }
            b'b' => out.push(PhonemeToken::new(B, 0)),
            b'c' => {
                let soft = matches!(next, Some(b'e' | b'i' | b'y'));
                out.push(PhonemeToken::new(if soft { S } else { K }, 0));
            }
            b'd' => out.push(PhonemeToken::new(D, 0)),
            b'f' => out.push(PhonemeToken::new(F, 0)),
            b'g' => {
                let soft = matches!(next, Some(b'e' | b'i' | b'y'));
                out.push(PhonemeToken::new(if soft { JH } else { G }, 0));
            }
            b'h' => out.push(PhonemeToken::new(HH, 0)),
            b'j' => out.push(PhonemeToken::new(JH, 0)),
            b'k' => out.push(PhonemeToken::new(K, 0)),
            b'l' => out.push(PhonemeToken::new(L, 0)),
            b'm' => out.push(PhonemeToken::new(M, 0)),
            b'n' => out.push(PhonemeToken::new(N, 0)),
            b'p' => out.push(PhonemeToken::new(P, 0)),
            b'q' => out.push(PhonemeToken::new(K, 0)),
            b'r' => out.push(PhonemeToken::new(R, 0)),
            b's' => out.push(PhonemeToken::new(S, 0)),
            b't' => out.push(PhonemeToken::new(T, 0)),
            b'v' => out.push(PhonemeToken::new(V, 0)),
            b'w' => out.push(PhonemeToken::new(W, 0)),
            b'x' => {
                out.push(PhonemeToken::new(K, 0));
                out.push(PhonemeToken::new(S, 0));
            }
            b'z' => out.push(PhonemeToken::new(Z, 0)),
            _ => {}
        }
        i += 1;
    }

    // Assign lexical stress: primary stress (1) on the first vowel,
    // secondary stress (2) on the third vowel of 3+ syllable words.
    let mut vowel_count = 0usize;
    for tok in &mut out[start_len..] {
        if tok.phoneme.is_vowel() {
            vowel_count += 1;
            tok.stress = match vowel_count {
                1 => STRESS_PRIMARY,
                3 => STRESS_SECONDARY,
                _ => STRESS_NONE,
            };
        }
    }
}

/// Stack-backed lowercase ASCII word accumulator (avoids heap alloc for all words <= 64 bytes).
struct WordBuf {
    stack: [u8; 64],
    len: usize,
    overflow: Vec<u8>,
}

impl WordBuf {
    #[inline]
    fn new() -> Self {
        Self {
            stack: [0u8; 64],
            len: 0,
            overflow: Vec::new(),
        }
    }

    #[inline(always)]
    fn push_ascii(&mut self, b: u8) {
        if self.overflow.is_empty() && self.len < self.stack.len() {
            self.stack[self.len] = b;
            self.len += 1;
        } else {
            if self.overflow.is_empty() {
                self.overflow.extend_from_slice(&self.stack[..self.len]);
            }
            self.overflow.push(b);
        }
    }

    #[inline]
    fn flush(&mut self, dst: &mut Vec<PhonemeToken>) {
        if self.len == 0 && self.overflow.is_empty() {
            return;
        }
        if self.overflow.is_empty() {
            let word = &self.stack[..self.len];
            if let Some(entry) = lookup_lexicon_bytes(word) {
                dst.extend_from_slice(entry);
            } else {
                g2p_rules_bytes(word, dst);
            }
            self.len = 0;
        } else {
            let word = self.overflow.as_slice();
            if let Some(entry) = lookup_lexicon_bytes(word) {
                dst.extend_from_slice(entry);
            } else {
                g2p_rules_bytes(word, dst);
            }
            self.overflow.clear();
            self.len = 0;
        }
    }
}

/// Streams a normalized UTF-8 chunk directly into `PhonemeToken`s.
/// Iterating bytes is 100% identical to `.chars()` because every matched character
/// (`a..=z`, `A..=Z`, `'`, `,`, `;`, `:`, `.`, `?`, `!`) is strictly 7-bit ASCII `< 0x80`.
#[inline]
fn emit_normalized_chunk(chunk: &str, word_buf: &mut WordBuf, out: &mut Vec<PhonemeToken>) {
    for &b in chunk.as_bytes() {
        if b.is_ascii_alphabetic() {
            word_buf.push_ascii(b.to_ascii_lowercase());
        } else if b == b'\'' {
            // Keep apostrophes out of word_buf without splitting contractions prematurely.
        } else {
            word_buf.flush(out);
            let pause = match b {
                b',' | b';' | b':' => Some(PauseKind::Short),
                b'.' => Some(PauseKind::Period),
                b'?' => Some(PauseKind::Question),
                b'!' => Some(PauseKind::Exclamation),
                _ => None,
            };
            if let Some(kind) = pause {
                // Avoid duplicate consecutive identical pauses.
                if out.last().map(|t| t.phoneme) != Some(Phoneme::Pause(kind)) {
                    out.push(PhonemeToken::pause(kind));
                }
            }
        }
    }
    word_buf.flush(out);
}

#[inline]
fn emit_raw_token(
    raw: &str,
    word_buf: &mut WordBuf,
    norm_scratch: &mut String,
    out: &mut Vec<PhonemeToken>,
) {
    // Ultra-fast path: tokens > 5 bytes starting with an ASCII letter can never match
    // an abbreviation (max len 5), currency ('$'), or number/percent/unit (starts with digit/',').
    let bytes = raw.as_bytes();
    if bytes.len() > 5 && bytes[0].is_ascii_alphabetic() {
        // Check if stripping trailing punct could leave a <=5-byte abbreviation (e.g. "Prof.,!").
        let (core, _) = split_trailing_punct(raw);
        if core.len() > 5 {
            emit_normalized_chunk(raw, word_buf, out);
            return;
        }
    }
    norm_scratch.clear();
    if normalize_token_into(raw, norm_scratch) {
        emit_normalized_chunk(norm_scratch, word_buf, out);
    } else {
        emit_normalized_chunk(raw, word_buf, out);
    }
}

/// Converts English text into a sequence of ARPAbet [`PhonemeToken`]s with
/// lexical stress (`0`/`1`/`2`) and punctuation pause markers.
pub fn text_to_phonemes(text: &str) -> Vec<PhonemeToken> {
    if text.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(text.len());
    let mut word_buf = WordBuf::new();
    let mut norm_scratch = String::new();

    if text.is_ascii() {
        for raw in text.split_ascii_whitespace() {
            emit_raw_token(raw, &mut word_buf, &mut norm_scratch, &mut out);
        }
    } else {
        for raw in text.split_whitespace() {
            emit_raw_token(raw, &mut word_buf, &mut norm_scratch, &mut out);
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_integers_zero_to_999_999() {
        assert_eq!(expand_integer(0), "zero");
        assert_eq!(expand_integer(19), "nineteen");
        assert_eq!(expand_integer(42), "forty two");
        assert_eq!(expand_integer(105), "one hundred five");
        assert_eq!(expand_integer(1_234), "one thousand two hundred thirty four");
        assert_eq!(
            expand_integer(999_999),
            "nine hundred ninety nine thousand nine hundred ninety nine"
        );
        assert_eq!(
            normalize_text_for_tts("Count 0 to 1,234."),
            "Count zero to one thousand two hundred thirty four."
        );
    }

    #[test]
    fn normalizes_currency_percent_and_abbreviations() {
        assert_eq!(
            normalize_text_for_tts("Dr. Smith lives on St. John, paying $42.50."),
            "doctor Smith lives on street John, paying forty two dollars and fifty cents."
        );
        assert_eq!(
            normalize_text_for_tts("$1 is 100% of $1.00!"),
            "one dollar is one hundred percent of one dollar!"
        );
        assert_eq!(
            normalize_text_for_tts("Latency is 16ms at 440Hz and 24 kHz."),
            "Latency is sixteen milliseconds at four hundred forty hertz and twenty four kilohertz."
        );
        assert_eq!(
            normalize_text_for_tts("Rate 12.5% in 1ms."),
            "Rate twelve point five percent in one millisecond."
        );
    }

    #[test]
    fn g2p_emits_lexicon_rules_stress_and_pauses() {
        let tokens = text_to_phonemes("Hello, Dr. Watson?");
        // "hello" -> HH AH L OW1
        assert_eq!(tokens[0], PhonemeToken::new(Phoneme::HH, 0));
        assert_eq!(tokens[1], PhonemeToken::new(Phoneme::AH, 0));
        assert_eq!(tokens[2], PhonemeToken::new(Phoneme::L, 0));
        assert_eq!(tokens[3], PhonemeToken::new(Phoneme::OW, 1));
        // ',' -> Short pause
        assert_eq!(tokens[4], PhonemeToken::pause(PauseKind::Short));
        // Ends with Question pause
        assert_eq!(tokens.last(), Some(&PhonemeToken::pause(PauseKind::Question)));

        // Out-of-vocabulary word ("brightening" -> rules: B R AY1 T EH0 N IH0 NG)
        let oov = text_to_phonemes("make ship!");
        assert!(oov.iter().any(|t| t.phoneme == Phoneme::EY && t.stress == 1));
        assert!(oov.iter().any(|t| t.phoneme == Phoneme::SH));
        assert_eq!(oov.last(), Some(&PhonemeToken::pause(PauseKind::Exclamation)));
    }
}
