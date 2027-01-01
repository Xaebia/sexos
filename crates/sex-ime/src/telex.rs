// SPDX-License-Identifier: GPL-3.0-only
//! Vietnamese by Telex, the way most Vietnamese type: the word builds in the pre-edit
//! from plain letters. `aa` `ee` `oo` give â ê ô, `w` gives ă ơ ư (and ươ after `uo`,
//! ư on its own), `dd` gives đ; the tone keys `s` `f` `r` `x` `j` put sắc, huyền, hỏi,
//! ngã or nặng on the right vowel wherever they are typed, `z` takes the tone off, and
//! a tone key pressed twice types the letter instead. Tones sit where the traditional
//! spelling puts them (hòa, thủy, toán, người). Space, Enter, digits and punctuation
//! commit the word and then do what they always do; Backspace takes back the last key.
//! The keys typed are kept and the word is worked out again from them on every key,
//! so Backspace is exact. No allocation; Shell owns one [`Telex`].

pub use crate::hangul::Outcome;

/// Keys a word may hold.
const KEYS_MAX: usize = 24;
/// Characters a word may hold.
const WORD_MAX: usize = 24;

/// Base vowels and their five toned forms (sắc, huyền, hỏi, ngã, nặng).
const TONED: [[char; 5]; 24] = [
    ['á', 'à', 'ả', 'ã', 'ạ'], ['ắ', 'ằ', 'ẳ', 'ẵ', 'ặ'], ['ấ', 'ầ', 'ẩ', 'ẫ', 'ậ'],
    ['é', 'è', 'ẻ', 'ẽ', 'ẹ'], ['ế', 'ề', 'ể', 'ễ', 'ệ'], ['í', 'ì', 'ỉ', 'ĩ', 'ị'],
    ['ó', 'ò', 'ỏ', 'õ', 'ọ'], ['ố', 'ồ', 'ổ', 'ỗ', 'ộ'], ['ớ', 'ờ', 'ở', 'ỡ', 'ợ'],
    ['ú', 'ù', 'ủ', 'ũ', 'ụ'], ['ứ', 'ừ', 'ử', 'ữ', 'ự'], ['ý', 'ỳ', 'ỷ', 'ỹ', 'ỵ'],
    ['Á', 'À', 'Ả', 'Ã', 'Ạ'], ['Ắ', 'Ằ', 'Ẳ', 'Ẵ', 'Ặ'], ['Ấ', 'Ầ', 'Ẩ', 'Ẫ', 'Ậ'],
    ['É', 'È', 'Ẻ', 'Ẽ', 'Ẹ'], ['Ế', 'Ề', 'Ể', 'Ễ', 'Ệ'], ['Í', 'Ì', 'Ỉ', 'Ĩ', 'Ị'],
    ['Ó', 'Ò', 'Ỏ', 'Õ', 'Ọ'], ['Ố', 'Ồ', 'Ổ', 'Ỗ', 'Ộ'], ['Ớ', 'Ờ', 'Ở', 'Ỡ', 'Ợ'],
    ['Ú', 'Ù', 'Ủ', 'Ũ', 'Ụ'], ['Ứ', 'Ừ', 'Ử', 'Ữ', 'Ự'], ['Ý', 'Ỳ', 'Ỷ', 'Ỹ', 'Ỵ'],
];

/// Compact byte codes for modified Vietnamese letters (128..142) so `Word` fits in 24 bytes.
const C_A_BREVE: u8 = 128; // ă
const C_A_HAT: u8 = 129;   // â
const C_E_HAT: u8 = 130;   // ê
const C_O_HAT: u8 = 131;   // ô
const C_O_HORN: u8 = 132;  // ơ
const C_U_HORN: u8 = 133;  // ư
const C_UA_BREVE: u8 = 134; // Ă
const C_UA_HAT: u8 = 135;   // Â
const C_UE_HAT: u8 = 136;   // Ê
const C_UO_HAT: u8 = 137;   // Ô
const C_UO_HORN: u8 = 138;  // Ơ
const C_UU_HORN: u8 = 139;  // Ư
const C_D_BAR: u8 = 140;    // đ
const C_UD_BAR: u8 = 141;   // Đ
const CODE_MAX: usize = 256;

const MOD_CHARS: [char; 14] = ['ă', 'â', 'ê', 'ô', 'ơ', 'ư', 'Ă', 'Â', 'Ê', 'Ô', 'Ơ', 'Ư', 'đ', 'Đ'];

const fn build_vowel_slot_lut() -> [u8; CODE_MAX] {
    let mut lut = [0xFFu8; CODE_MAX];
    lut[b'a' as usize] = 0; lut[C_A_BREVE as usize] = 1; lut[C_A_HAT as usize] = 2;
    lut[b'e' as usize] = 3; lut[C_E_HAT as usize] = 4; lut[b'i' as usize] = 5;
    lut[b'o' as usize] = 6; lut[C_O_HAT as usize] = 7; lut[C_O_HORN as usize] = 8;
    lut[b'u' as usize] = 9; lut[C_U_HORN as usize] = 10; lut[b'y' as usize] = 11;
    lut[b'A' as usize] = 12; lut[C_UA_BREVE as usize] = 13; lut[C_UA_HAT as usize] = 14;
    lut[b'E' as usize] = 15; lut[C_UE_HAT as usize] = 16; lut[b'I' as usize] = 17;
    lut[b'O' as usize] = 18; lut[C_UO_HAT as usize] = 19; lut[C_UO_HORN as usize] = 20;
    lut[b'U' as usize] = 21; lut[C_UU_HORN as usize] = 22; lut[b'Y' as usize] = 23;
    lut
}

const fn build_lower_lut() -> [u8; CODE_MAX] {
    let mut lut = [0u8; CODE_MAX];
    let mut i = 0usize;
    while i < 128 {
        lut[i] = if i >= b'A' as usize && i <= b'Z' as usize { (i as u8) | 0x20 } else { i as u8 };
        i += 1;
    }
    lut[C_A_BREVE as usize] = C_A_BREVE; lut[C_A_HAT as usize] = C_A_HAT; lut[C_E_HAT as usize] = C_E_HAT;
    lut[C_O_HAT as usize] = C_O_HAT; lut[C_O_HORN as usize] = C_O_HORN; lut[C_U_HORN as usize] = C_U_HORN;
    lut[C_UA_BREVE as usize] = C_A_BREVE; lut[C_UA_HAT as usize] = C_A_HAT; lut[C_UE_HAT as usize] = C_E_HAT;
    lut[C_UO_HAT as usize] = C_O_HAT; lut[C_UO_HORN as usize] = C_O_HORN; lut[C_UU_HORN as usize] = C_U_HORN;
    lut[C_D_BAR as usize] = C_D_BAR; lut[C_UD_BAR as usize] = C_D_BAR;
    lut
}

const fn build_tone_lut() -> [u8; CODE_MAX] {
    let mut lut = [0u8; CODE_MAX];
    lut[b's' as usize] = 1; lut[b'S' as usize] = 1;
    lut[b'f' as usize] = 2; lut[b'F' as usize] = 2;
    lut[b'r' as usize] = 3; lut[b'R' as usize] = 3;
    lut[b'x' as usize] = 4; lut[b'X' as usize] = 4;
    lut[b'j' as usize] = 5; lut[b'J' as usize] = 5;
    lut
}

const VOWEL_SLOT_LUT: [u8; CODE_MAX] = build_vowel_slot_lut();
const LOWER_LUT: [u8; CODE_MAX] = build_lower_lut();
const TONE_LUT: [u8; CODE_MAX] = build_tone_lut();

#[inline]
fn vowel_slot(b: u8) -> Option<usize> {
    let s = VOWEL_SLOT_LUT[b as usize];
    if s != 0xFF { Some(s as usize) } else { None }
}

#[inline]
fn is_vowel(b: u8) -> bool { VOWEL_SLOT_LUT[b as usize] != 0xFF }

#[inline]
fn lower(b: u8) -> u8 { LOWER_LUT[b as usize] }

#[inline]
fn modified(b: u8) -> bool { b >= C_A_BREVE && b <= C_UU_HORN }

#[inline]
fn tone_of(key: u8) -> u8 { TONE_LUT[key as usize] }

/// A word worked out from its keys: compact character codes and the tone (0 none, 1-5).
struct Word { chars: [u8; WORD_MAX], len: usize, tone: u8, has_vowel: bool }

impl Word {
    #[inline]
    fn push(&mut self, c: u8) {
        if self.len < WORD_MAX {
            self.chars[self.len] = c;
            self.len += 1;
            if is_vowel(c) {
                self.has_vowel = true;
            }
        }
    }
    #[inline]
    fn last_plain(&self, base: u8) -> Option<usize> {
        let mut i = self.len;
        while i > 0 {
            i -= 1;
            if lower(self.chars[i]) == base {
                return Some(i);
            }
        }
        None
    }

    /// Which vowel takes the tone (traditional placement).
    fn tone_at(&self) -> Option<usize> {
        let c = &self.chars[..self.len];
        // The vowels, skipping the u of qu and the i of gi before another vowel.
        let mut first = None;
        let mut last = 0;
        for i in 0..c.len() {
            if !is_vowel(c[i]) { if first.is_some() { break; } continue; }
            let glide = i > 0 && i + 1 < c.len() && is_vowel(c[i + 1])
                && ((lower(c[i]) == b'u' && lower(c[i - 1]) == b'q') || (lower(c[i]) == b'i' && lower(c[i - 1]) == b'g'));
            if glide && first.is_none() { continue; }
            if first.is_none() { first = Some(i); }
            last = i;
        }
        let first = first?;
        // ươ: on ơ. Otherwise the vowel with a mark, the last one if two have marks.
        let mut j = last + 1;
        while j > first {
            j -= 1;
            if modified(c[j]) {
                return Some(j);
            }
        }
        let n = last - first + 1;
        let closed = last + 1 < c.len();
        Some(match n { 1 => first, _ if closed => last, 2 => first, _ => first + 1 })
    }

    fn write(&self, out: &mut [u8]) -> usize {
        let at = if self.tone > 0 { self.tone_at() } else { None };
        let mut n = 0;
        for (i, &b) in self.chars[..self.len].iter().enumerate() {
            if at != Some(i) && b < 128 {
                if n >= out.len() { break; }
                out[n] = b;
                n += 1;
                continue;
            }
            let ch = if at == Some(i) {
                if let Some(slot) = vowel_slot(b) {
                    TONED[slot][self.tone as usize - 1]
                } else if b < 128 {
                    b as char
                } else {
                    MOD_CHARS[(b - 128) as usize]
                }
            } else {
                MOD_CHARS[(b - 128) as usize]
            };
            let clen = ch.len_utf8();
            if n + clen > out.len() { break; }
            ch.encode_utf8(&mut out[n..]);
            n += clen;
        }
        n
    }
}

pub struct Telex {
    keys: [u8; KEYS_MAX],
    len: usize,
    text: [u8; WORD_MAX * 4],
    text_len: usize,
    commit: [u8; WORD_MAX * 4],
    commit_len: usize,
}

impl Default for Telex {
    fn default() -> Self { Self::new() }
}

impl Telex {
    pub const fn new() -> Self { Self { keys: [0; KEYS_MAX], len: 0, text: [0; WORD_MAX * 4], text_len: 0, commit: [0; WORD_MAX * 4], commit_len: 0 } }
    #[inline]
    pub fn active(&self) -> bool { self.len != 0 }
    #[inline]
    pub fn preedit(&self) -> &str { core::str::from_utf8(&self.text[..self.text_len]).unwrap_or("") }
    #[inline]
    pub fn committed(&self) -> &str { core::str::from_utf8(&self.commit[..self.commit_len]).unwrap_or("") }

    /// The word the keys typed so far spell.
    fn word(&self) -> Word {
        let mut w = Word { chars: [0; WORD_MAX], len: 0, tone: 0, has_vowel: false };
        for &k in &self.keys[..self.len] {
            let up = k.is_ascii_uppercase();
            let lk = k | 0x20;
            let t = tone_of(k);
            if t != 0 && w.has_vowel {
                if w.tone == t { w.tone = 0; w.push(k); } else { w.tone = t; }
                continue;
            }
            match lk {
                b'z' if w.tone != 0 => { w.tone = 0; continue; }
                b'a' | b'e' | b'o' => {
                    if let Some(i) = w.last_plain(lk) {
                        let is_up = w.chars[i].is_ascii_uppercase();
                        w.chars[i] = match lk {
                            b'a' => if is_up { C_UA_HAT } else { C_A_HAT },
                            b'e' => if is_up { C_UE_HAT } else { C_E_HAT },
                            _ => if is_up { C_UO_HAT } else { C_O_HAT },
                        };
                        continue;
                    }
                }
                b'w' => {
                    let c = &w.chars[..w.len];
                    let mut uo = None;
                    let mut j = c.len();
                    while j > 1 {
                        j -= 1;
                        if lower(c[j - 1]) == b'u' && lower(c[j]) == b'o' {
                            uo = Some(j);
                            break;
                        }
                    }
                    if let Some(i) = uo {
                        w.chars[i - 1] = if w.chars[i - 1].is_ascii_uppercase() { C_UU_HORN } else { C_U_HORN };
                        w.chars[i] = if w.chars[i].is_ascii_uppercase() { C_UO_HORN } else { C_O_HORN };
                        continue;
                    }
                    let mut plain_aou = None;
                    let mut k_idx = w.len;
                    while k_idx > 0 {
                        k_idx -= 1;
                        if matches!(w.chars[k_idx], b'a' | b'o' | b'u' | b'A' | b'O' | b'U') {
                            plain_aou = Some(k_idx);
                            break;
                        }
                    }
                    if let Some(i) = plain_aou {
                        let is_up = w.chars[i].is_ascii_uppercase();
                        w.chars[i] = match lower(w.chars[i]) {
                            b'a' => if is_up { C_UA_BREVE } else { C_A_BREVE },
                            b'o' => if is_up { C_UO_HORN } else { C_O_HORN },
                            _ => if is_up { C_UU_HORN } else { C_U_HORN },
                        };
                        continue;
                    }
                    w.push(if up { C_UU_HORN } else { C_U_HORN });
                    continue;
                }
                b'd' if w.len == 1 && lower(w.chars[0]) == b'd' => {
                    w.chars[0] = if w.chars[0].is_ascii_uppercase() { C_UD_BAR } else { C_D_BAR };
                    continue;
                }
                _ => {}
            }
            w.push(k);
        }
        w
    }
    fn refresh(&mut self) { let w = self.word(); self.text_len = w.write(&mut self.text); }

    /// A letter key (`a`-`z` or `A`-`Z`).
    #[inline]
    pub fn letter(&mut self, letter: u8) -> Outcome {
        self.commit_len = 0;
        if !letter.is_ascii_alphabetic() { return self.other(); }
        if self.len == KEYS_MAX {
            // A very long run: commit it and start over.
            self.other();
            let committed = self.commit_len;
            self.keys[0] = letter; self.len = 1; self.refresh();
            self.commit_len = committed;
            return Outcome::Commit;
        }
        self.keys[self.len] = letter;
        self.len += 1;
        self.refresh();
        Outcome::Changed
    }
    #[inline]
    pub fn backspace(&mut self) -> Outcome {
        self.commit_len = 0;
        if self.len == 0 { return Outcome::Pass; }
        self.len -= 1;
        self.refresh();
        Outcome::Changed
    }
    /// Any other key: commits the word, then the key does what it always does.
    #[inline]
    pub fn other(&mut self) -> Outcome {
        self.commit_len = 0;
        if self.len == 0 { return Outcome::Pass; }
        self.commit[..self.text_len].copy_from_slice(&self.text[..self.text_len]);
        self.commit_len = self.text_len;
        self.len = 0;
        self.text_len = 0;
        Outcome::CommitAndPass
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    extern crate std;
    use std::string::String;

    fn typed(keys: &str) -> String {
        let mut t = Telex::new();
        let mut out = String::new();
        for k in keys.bytes() {
            let r = if k == b' ' { t.other() } else if k == b'<' { t.backspace() } else { t.letter(k) };
            if matches!(r, Outcome::Commit | Outcome::CommitAndPass) { out.push_str(t.committed()); }
            if k == b' ' { out.push(' '); }
        }
        out.push_str(t.preedit());
        out
    }

    #[test]
    fn words() {
        assert_eq!(typed("Vieetj Nam"), "Việt Nam");
        assert_eq!(typed("tieengs Vieetj"), "tiếng Việt");
        assert_eq!(typed("xin chaof"), "xin chào");
        assert_eq!(typed("nguwowif"), "người");
        assert_eq!(typed("ddaats nuwowcs"), "đất nước");
        assert_eq!(typed("hoaf"), "hòa", "traditional placement");
        assert_eq!(typed("toans"), "toán", "a closed syllable takes it on the last vowel");
        assert_eq!(typed("quyeenf"), "quyền", "the u of qu is not the vowel");
        assert_eq!(typed("gias"), "giá", "the i of gi is not the vowel");
        assert_eq!(typed("mias"), "mía");
        assert_eq!(typed("ngoaif"), "ngoài");
        assert_eq!(typed("Ddoongf"), "Đồng");
    }

    #[test]
    fn tone_keys_anywhere_twice_and_off() {
        assert_eq!(typed("vieejt"), "việt", "the tone can come before the last letters");
        assert_eq!(typed("ass"), "as", "a tone key twice types the letter");
        assert_eq!(typed("asz"), "a", "z takes the tone off");
        assert_eq!(typed("s"), "s", "no vowel: a tone key is a letter");
        assert_eq!(typed("w"), "ư");
        assert_eq!(typed("vieetj<"), "viêt", "Backspace takes back the last key");
        let mut t = Telex::new();
        assert_eq!(t.other(), Outcome::Pass);
        assert_eq!(t.backspace(), Outcome::Pass);
    }
}
