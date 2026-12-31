// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Serbo-Croatian Latin (Gajica) to Cyrillic (Vukovica), letter for letter: the two
//! alphabets map one to one, so the Cyrillic catalogue is the Latin one respelled and
//! never drifts from it.
//!
//! A word stays Latin when it is not Serbo-Croatian: it has a letter outside Gajica
//! (q, w, x, y), it is an abbreviation in capitals (USB, SSD) or it has a capital
//! inside it (SexOS, iPhone). Names belong in terms (`-brand`), which are never
//! respelled anyway.
use alloc::string::String;

const ASCII_SINGLE: [&str; 128] = {
    let mut t = [""; 128];
    t[b'a' as usize] = "а"; t[b'b' as usize] = "б"; t[b'c' as usize] = "ц"; t[b'd' as usize] = "д";
    t[b'e' as usize] = "е"; t[b'f' as usize] = "ф"; t[b'g' as usize] = "г"; t[b'h' as usize] = "х";
    t[b'i' as usize] = "и"; t[b'j' as usize] = "ј"; t[b'k' as usize] = "к"; t[b'l' as usize] = "л";
    t[b'm' as usize] = "м"; t[b'n' as usize] = "н"; t[b'o' as usize] = "о"; t[b'p' as usize] = "п";
    t[b'r' as usize] = "р"; t[b's' as usize] = "с"; t[b't' as usize] = "т"; t[b'u' as usize] = "у";
    t[b'v' as usize] = "в"; t[b'z' as usize] = "з";
    t[b'A' as usize] = "А"; t[b'B' as usize] = "Б"; t[b'C' as usize] = "Ц"; t[b'D' as usize] = "Д";
    t[b'E' as usize] = "Е"; t[b'F' as usize] = "Ф"; t[b'G' as usize] = "Г"; t[b'H' as usize] = "Х";
    t[b'I' as usize] = "И"; t[b'J' as usize] = "Ј"; t[b'K' as usize] = "К"; t[b'L' as usize] = "Л";
    t[b'M' as usize] = "М"; t[b'N' as usize] = "Н"; t[b'O' as usize] = "О"; t[b'P' as usize] = "П";
    t[b'R' as usize] = "Р"; t[b'S' as usize] = "С"; t[b'T' as usize] = "Т"; t[b'U' as usize] = "У";
    t[b'V' as usize] = "В"; t[b'Z' as usize] = "З";
    t
};

#[inline(always)]
fn single_str(c: char) -> Option<&'static str> {
    if (c as u32) < 128 {
        let s = ASCII_SINGLE[c as usize];
        return (!s.is_empty()).then_some(s);
    }
    Some(match c {
        'č' => "ч", 'ć' => "ћ", 'đ' => "ђ", 'š' => "ш", 'ž' => "ж",
        'Č' => "Ч", 'Ć' => "Ћ", 'Đ' => "Ђ", 'Š' => "Ш", 'Ž' => "Ж",
        _ => return None,
    })
}

#[inline]
fn respell_str(word: &str, out: &mut String) {
    let bytes = word.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    while i < len {
        let b0 = bytes[i];
        if b0 < 128 {
            if matches!(b0, b'l' | b'n' | b'L' | b'N') && i + 1 < len {
                let b1 = bytes[i + 1];
                match (b0, b1) {
                    (b'l', b'j') => { out.push_str("љ"); i += 2; continue; }
                    (b'n', b'j') => { out.push_str("њ"); i += 2; continue; }
                    (b'L', b'j' | b'J') => { out.push_str("Љ"); i += 2; continue; }
                    (b'N', b'j' | b'J') => { out.push_str("Њ"); i += 2; continue; }
                    _ => {}
                }
            } else if (b0 == b'd' || b0 == b'D') && i + 2 < len && bytes[i + 1] == 0xC5 {
                let b2 = bytes[i + 2];
                if b0 == b'd' && b2 == 0xBE {
                    out.push_str("џ"); i += 3; continue;
                } else if b0 == b'D' && (b2 == 0xBE || b2 == 0xBD) {
                    out.push_str("Џ"); i += 3; continue;
                }
            }
            let mapped = ASCII_SINGLE[b0 as usize];
            if !mapped.is_empty() {
                out.push_str(mapped);
            } else {
                out.push(b0 as char);
            }
            i += 1;
        } else {
            let Some(c) = word[i..].chars().next() else { break };
            if let Some(mapped) = single_str(c) {
                out.push_str(mapped);
            } else {
                out.push(c);
            }
            i += c.len_utf8();
        }
    }
}

#[derive(Default)]
struct WordStats {
    n_letters: usize,
    n_caps: usize,
    first_two: [char; 2],
    upper_at_1: bool,
    upper_after_1: bool,
    non_gajica: bool,
}

impl WordStats {
    #[inline(always)]
    fn push(&mut self, c: char, is_upper: bool, is_gajica: bool) {
        if !is_gajica {
            self.non_gajica = true;
        }
        let k = self.n_letters;
        if k < 2 {
            self.first_two[k] = c;
        }
        if is_upper {
            self.n_caps += 1;
            if k == 1 {
                self.upper_at_1 = true;
            } else if k > 1 {
                self.upper_after_1 = true;
            }
        }
        self.n_letters = k + 1;
    }

    #[inline(always)]
    fn stays_latin(&self) -> bool {
        if self.non_gajica || self.upper_after_1 {
            return true;
        }
        if self.n_letters >= 2 && self.n_caps == self.n_letters {
            return !matches!(self.first_two, ['L' | 'N', 'J'] | ['D', 'Ž']);
        }
        self.upper_at_1 && self.n_caps != self.n_letters
    }
}

/// `text` respelled in Cyrillic, word by word, with zero intermediate `Vec<char>` allocations.
pub fn latin_to_cyrillic(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len() * 2);
    let mut word_start: Option<usize> = None;
    let mut stats = WordStats::default();
    let mut prev_alpha = false;
    let mut i = 0usize;

    while i < bytes.len() {
        let b = bytes[i];
        if b < 128 {
            let alpha = b.is_ascii_alphabetic();
            if alpha {
                if word_start.is_none() {
                    word_start = Some(i);
                    stats = WordStats::default();
                }
                stats.push(b as char, b.is_ascii_uppercase(), !ASCII_SINGLE[b as usize].is_empty());
                prev_alpha = true;
                i += 1;
                continue;
            }
            if b == b'-' && prev_alpha {
                let next_alpha = match bytes.get(i + 1) {
                    Some(&nb) if nb < 128 => nb.is_ascii_alphabetic(),
                    Some(_) => text[i + 1..].chars().next().is_some_and(char::is_alphabetic),
                    None => false,
                };
                if next_alpha {
                    prev_alpha = false;
                    i += 1;
                    continue;
                }
            }
            if let Some(ws) = word_start.take() {
                let w = &text[ws..i];
                if stats.stays_latin() { out.push_str(w); } else { respell_str(w, &mut out); }
            }
            out.push(b as char);
            prev_alpha = false;
            i += 1;
        } else {
            let Some(c) = text[i..].chars().next() else { break };
            let alpha = c.is_alphabetic();
            if alpha {
                if word_start.is_none() {
                    word_start = Some(i);
                    stats = WordStats::default();
                }
                stats.push(c, c.is_uppercase(), single_str(c).is_some());
            } else {
                if let Some(ws) = word_start.take() {
                    let w = &text[ws..i];
                    if stats.stays_latin() { out.push_str(w); } else { respell_str(w, &mut out); }
                }
                out.push(c);
            }
            prev_alpha = alpha;
            i += c.len_utf8();
        }
    }
    if let Some(ws) = word_start {
        let w = &text[ws..];
        if stats.stays_latin() { out.push_str(w); } else { respell_str(w, &mut out); }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::latin_to_cyrillic as t;
    #[test]
    fn letters_digraphs_and_foreign_words() {
        assert_eq!(t("Jezik sustava"), "Језик сустава");
        assert_eq!(t("Ljubav, njega, džep, đak, ćup"), "Љубав, њега, џеп, ђак, ћуп");
        assert_eq!(t("Ljiljan LJUBAV"), "Љиљан LJUBAV");
        assert_eq!(t("Spoji Wi-Fi i USB na SexOS"), "Споји Wi-Fi и USB на SexOS");
        assert_eq!(t("Lj"), "Љ");
        assert_eq!(t("e-pošta"), "е-пошта");
        assert_eq!(t("NJ DŽ Dž Nj aB AB DŽE"), "Њ Џ Џ Њ aB AB DŽE");
        assert_eq!(t("-džep-"), "-џеп-");
    }
}
