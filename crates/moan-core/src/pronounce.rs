// SPDX-License-Identifier: GPL-3.0-only
//! Standalone `#![no_std]` English grapheme-to-phoneme (ARPABET) and Japanese
//! Romaji/Kana pronunciation engines.

extern crate alloc;

use alloc::string::String;
use alloc::vec::Vec;

/// Common music and lyric words mapped to standard Hillenbrand/Klatt ARPABET sequences.
/// Kept strictly in ASCII alphabetical order for O(log N) binary search.
pub const COMMON_MUSIC_EXCEPTIONS: &[(&'static str, &'static str)] = &[
    ("a", "AH"),
    ("alive", "AH L AY V"),
    ("all", "AO L"),
    ("alone", "AH L OW N"),
    ("already", "AO L R EH D IY"),
    ("always", "AO L W EY Z"),
    ("am", "AE M"),
    ("an", "AE N"),
    ("and", "AE N D"),
    ("angel", "EY N JH AH L"),
    ("are", "AA R"),
    ("arms", "AA R M Z"),
    ("around", "ER AW N D"),
    ("as", "AE Z"),
    ("at", "AE T"),
    ("away", "AH W EY"),
    ("baby", "B EY B IY"),
    ("back", "B AE K"),
    ("bass", "B EY S"),
    ("beat", "B IY T"),
    ("beautiful", "B Y UW T AH F UH L"),
    ("before", "B IH F AO R"),
    ("believe", "B IH L IY V"),
    ("better", "B EH T ER"),
    ("bitter", "B IH T ER"),
    ("blaze", "B L EY Z"),
    ("blood", "B L AH D"),
    ("blue", "B L UW"),
    ("body", "B AA D IY"),
    ("boy", "B OY"),
    ("break", "B R EY K"),
    ("breathe", "B R IY DH"),
    ("bright", "B R AY T"),
    ("burn", "B ER N"),
    ("but", "B AH T"),
    ("by", "B AY"),
    ("can", "K AE N"),
    ("city", "S IH T IY"),
    ("club", "K L AH B"),
    ("cold", "K OW L D"),
    ("come", "K AH M"),
    ("control", "K AH N T R OW L"),
    ("could", "K UH D"),
    ("crazy", "K R EY Z IY"),
    ("cry", "K R AY"),
    ("cyber", "S AY B ER"),
    ("dance", "D AE N S"),
    ("danger", "D EY N JH ER"),
    ("dark", "D AA R K"),
    ("darkness", "D AA R K N AH S"),
    ("day", "D EY"),
    ("deep", "D IY P"),
    ("desire", "D IH Z AY ER"),
    ("disco", "D IH S K OW"),
    ("do", "D UW"),
    ("down", "D AW N"),
    ("dream", "D R IY M"),
    ("drive", "D R AY V"),
    ("drum", "D R AH M"),
    ("echo", "EH K OW"),
    ("electric", "IH L EH K T R IH K"),
    ("energy", "EH N ER JH IY"),
    ("ever", "EH V ER"),
    ("every", "EH V R IY"),
    ("eyes", "AY Z"),
    ("fade", "F EY D"),
    ("fall", "F AO L"),
    ("faster", "F AE S T ER"),
    ("fear", "F IH R"),
    ("feel", "F IY L"),
    ("feeling", "F IY L IH NG"),
    ("fight", "F AY T"),
    ("fire", "F AY ER"),
    ("fly", "F L AY"),
    ("for", "F AO R"),
    ("forever", "F ER EH V ER"),
    ("forget", "F ER G EH T"),
    ("free", "F R IY"),
    ("freedom", "F R IY D AH M"),
    ("from", "F R AH M"),
    ("future", "F Y UW CH ER"),
    ("game", "G EY M"),
    ("girl", "G ER L"),
    ("give", "G IH V"),
    ("glow", "G L OW"),
    ("go", "G OW"),
    ("gold", "G OW L D"),
    ("good", "G UH D"),
    ("groove", "G R UW V"),
    ("guitar", "G IH T AA R"),
    ("hands", "HH AE N D Z"),
    ("happy", "HH AE P IY"),
    ("harder", "HH AA R D ER"),
    ("have", "HH AE V"),
    ("hear", "HH IH R"),
    ("heart", "HH AA R T"),
    ("heaven", "HH EH V AH N"),
    ("heavy", "HH EH V IY"),
    ("hell", "HH EH L"),
    ("hello", "HH EH L OW"),
    ("high", "HH AY"),
    ("hold", "HH OW L D"),
    ("home", "HH OW M"),
    ("hope", "HH OW P"),
    ("house", "HH AW S"),
    ("human", "HH Y UW M AH N"),
    ("i", "AY"),
    ("in", "IH N"),
    ("into", "IH N T UW"),
    ("is", "IH Z"),
    ("it", "IH T"),
    ("joy", "JH OY"),
    ("jump", "JH AH M P"),
    ("kiss", "K IH S"),
    ("know", "N OW"),
    ("leave", "L IY V"),
    ("life", "L AY F"),
    ("light", "L AY T"),
    ("like", "L AY K"),
    ("lips", "L IH P S"),
    ("live", "L IH V"),
    ("lonely", "L OW N L IY"),
    ("look", "L UH K"),
    ("lose", "L UW Z"),
    ("lost", "L AO S T"),
    ("love", "L AH V"),
    ("low", "L OW"),
    ("machine", "M AH SH IY N"),
    ("magic", "M AE JH IH K"),
    ("make", "M EY K"),
    ("man", "M AE N"),
    ("me", "M IY"),
    ("midnight", "M IH D N AY T"),
    ("mind", "M AY N D"),
    ("moon", "M UW N"),
    ("move", "M UW V"),
    ("music", "M Y UW Z IH K"),
    ("my", "M AY"),
    ("never", "N EH V ER"),
    ("night", "N AY T"),
    ("no", "N OW"),
    ("not", "N AA T"),
    ("now", "N AW"),
    ("ocean", "OW SH AH N"),
    ("of", "AH V"),
    ("on", "AA N"),
    ("one", "W AH N"),
    ("only", "OW N L IY"),
    ("our", "AW ER"),
    ("out", "AW T"),
    ("over", "OW V ER"),
    ("pain", "P EY N"),
    ("paradise", "P AE R AH D AY S"),
    ("party", "P AA R T IY"),
    ("passion", "P AE SH AH N"),
    ("peace", "P IY S"),
    ("people", "P IY P AH L"),
    ("play", "P L EY"),
    ("power", "P AW ER"),
    ("radio", "R EY D IY OW"),
    ("rain", "R EY N"),
    ("ready", "R EH D IY"),
    ("rhythm", "R IH DH AH M"),
    ("ride", "R AY D"),
    ("right", "R AY T"),
    ("rise", "R AY Z"),
    ("river", "R IH V ER"),
    ("road", "R OW D"),
    ("robot", "R OW B AA T"),
    ("rock", "R AA K"),
    ("roll", "R OW L"),
    ("run", "R AH N"),
    ("sad", "S AE D"),
    ("say", "S EY"),
    ("scream", "S K R IY M"),
    ("sea", "S IY"),
    ("secret", "S IY K R AH T"),
    ("see", "S IY"),
    ("shake", "SH EY K"),
    ("shine", "SH AY N"),
    ("shout", "SH AW T"),
    ("silence", "S AY L AH N S"),
    ("silent", "S AY L AH N T"),
    ("sing", "S IH NG"),
    ("singing", "S IH NG IH NG"),
    ("sky", "S K AY"),
    ("smile", "S M AY L"),
    ("so", "S OW"),
    ("some", "S AH M"),
    ("song", "S AO NG"),
    ("soul", "S OW L"),
    ("sound", "S AW N D"),
    ("space", "S P EY S"),
    ("spark", "S P AA R K"),
    ("stand", "S T AE N D"),
    ("star", "S T AA R"),
    ("stars", "S T AA R Z"),
    ("start", "S T AA R T"),
    ("stay", "S T EY"),
    ("stop", "S T AA P"),
    ("storm", "S T AO R M"),
    ("street", "S T R IY T"),
    ("stronger", "S T R AO NG ER"),
    ("sun", "S AH N"),
    ("sweet", "S W IY T"),
    ("synth", "S IH N TH"),
    ("tears", "T IH R Z"),
    ("techno", "T EH K N OW"),
    ("tempo", "T EH M P OW"),
    ("the", "DH AH"),
    ("they", "DH EY"),
    ("through", "TH R UW"),
    ("time", "T AY M"),
    ("to", "T UW"),
    ("together", "T AH G EH DH ER"),
    ("tonight", "T AH N AY T"),
    ("touch", "T AH CH"),
    ("track", "T R AE K"),
    ("truth", "T R UW TH"),
    ("turn", "T ER N"),
    ("voice", "V OY S"),
    ("walk", "W AO K"),
    ("want", "W AA N T"),
    ("war", "W AO R"),
    ("wave", "W EY V"),
    ("we", "W IY"),
    ("whisper", "W IH S P ER"),
    ("wild", "W AY L D"),
    ("win", "W IH N"),
    ("wind", "W IH N D"),
    ("with", "W IH DH"),
    ("without", "W IH DH AW T"),
    ("world", "W ER L D"),
    ("you", "Y UW"),
    ("young", "Y AH NG"),
    ("your", "Y AO R"),
];

/// Helper to test if an ASCII byte is an English vowel.
#[inline]
fn is_vowel(b: u8) -> bool {
    matches!(b, b'a' | b'e' | b'i' | b'o' | b'u' | b'y')
}

/// Convert a single English word token into ARPABET phonemes using NRL-style G2P rules.
struct PhoneAppender<'a> {
    dst: &'a mut String,
    last: Option<&'static str>,
}

impl<'a> PhoneAppender<'a> {
    #[inline(always)]
    fn push(&mut self, phone: &'static str) {
        if !self.dst.is_empty() {
            self.dst.push(' ');
        }
        self.dst.push_str(phone);
        self.last = Some(phone);
    }

    #[inline(always)]
    fn last(&self) -> Option<&&'static str> {
        self.last.as_ref()
    }
}

fn g2p_word_into(b: &[u8], dst: &mut String) {
    let n = b.len();
    if n == 0 {
        return;
    }

    let mut out = PhoneAppender { dst, last: None };
    let mut i = 0;

    while i < n {
        let rem = &b[i..];

        // Vowel before -tion / -sion (e.g. nation -> N EY SH AH N, motion -> M OW SH AH N)
        if matches!(rem[0], b'a' | b'o' | b'u') && rem.len() >= 5 && (&rem[1..5] == b"tion" || &rem[1..5] == b"sion") {
            match rem[0] {
                b'a' => out.push("EY"),
                b'o' => out.push("OW"),
                b'u' => out.push("UW"),
                _ => {}
            }
            i += 1;
            continue;
        }

        // --- Common Multi-letter Suffixes & Digraphs ---
        if rem.starts_with(b"tion") {
            out.push("SH");
            out.push("AH");
            out.push("N");
            i += 4;
            continue;
        }
        if rem.starts_with(b"sion") {
            out.push("ZH");
            out.push("AH");
            out.push("N");
            i += 4;
            continue;
        }
        if rem.starts_with(b"ture") {
            out.push("CH");
            out.push("ER");
            i += 4;
            continue;
        }
        if rem.starts_with(b"ing") && i + 3 == n {
            out.push("IH");
            out.push("NG");
            i += 3;
            continue;
        }
        if rem.starts_with(b"ed") && i + 2 == n {
            let prev = out.last().copied().unwrap_or("");
            if prev == "T" || prev == "D" {
                out.push("IH");
                out.push("D");
            } else if matches!(prev, "P" | "K" | "S" | "SH" | "CH" | "F") {
                out.push("T");
            } else {
                out.push("D");
            }
            i += 2;
            continue;
        }
        if rem.starts_with(b"ight") {
            out.push("AY");
            out.push("T");
            i += 4;
            continue;
        }
        if rem.starts_with(b"igh") {
            out.push("AY");
            i += 3;
            continue;
        }
        if rem.starts_with(b"eigh") {
            out.push("EY");
            i += 4;
            continue;
        }
        if rem.starts_with(b"ough") || rem.starts_with(b"augh") {
            out.push("AO");
            out.push("T");
            i += 4;
            continue;
        }
        if rem.starts_with(b"tch") {
            out.push("CH");
            i += 3;
            continue;
        }
        if rem.starts_with(b"dge") {
            out.push("JH");
            i += 3;
            continue;
        }

        // Silent clusters at start of word
        if i == 0 && (rem.starts_with(b"kn") || rem.starts_with(b"gn") || rem.starts_with(b"pn")) {
            out.push("N");
            i += 2;
            continue;
        }
        if i == 0 && rem.starts_with(b"wr") {
            out.push("R");
            i += 2;
            continue;
        }
        if i == 0 && rem.starts_with(b"ps") {
            out.push("S");
            i += 2;
            continue;
        }

        // 2-letter consonant digraphs
        if rem.starts_with(b"ch") {
            out.push("CH");
            i += 2;
            continue;
        }
        if rem.starts_with(b"sh") {
            out.push("SH");
            i += 2;
            continue;
        }
        if rem.starts_with(b"th") {
            out.push("TH");
            i += 2;
            continue;
        }
        if rem.starts_with(b"ph") {
            out.push("F");
            i += 2;
            continue;
        }
        if rem.starts_with(b"wh") {
            out.push("W");
            i += 2;
            continue;
        }
        if rem.starts_with(b"ck") {
            out.push("K");
            i += 2;
            continue;
        }
        if rem.starts_with(b"ng") {
            out.push("NG");
            i += 2;
            continue;
        }
        if rem.starts_with(b"nk") {
            out.push("NG");
            out.push("K");
            i += 2;
            continue;
        }
        if rem.starts_with(b"qu") {
            out.push("K");
            out.push("W");
            i += 2;
            continue;
        }

        // 2-letter vowel digraphs
        if rem.starts_with(b"ee") || rem.starts_with(b"ea") {
            out.push("IY");
            i += 2;
            continue;
        }
        if rem.starts_with(b"oo") {
            if rem.len() > 2 && rem[2] == b'k' {
                out.push("UH");
            } else {
                out.push("UW");
            }
            i += 2;
            continue;
        }
        if rem.starts_with(b"ai") || rem.starts_with(b"ay") || rem.starts_with(b"ey") {
            out.push("EY");
            i += 2;
            continue;
        }
        if rem.starts_with(b"oi") || rem.starts_with(b"oy") {
            out.push("OY");
            i += 2;
            continue;
        }
        if rem.starts_with(b"oa") {
            out.push("OW");
            i += 2;
            continue;
        }
        if rem.starts_with(b"ou") {
            out.push("AW");
            i += 2;
            continue;
        }
        if rem.starts_with(b"ow") {
            out.push("OW");
            i += 2;
            continue;
        }
        if rem.starts_with(b"au") || rem.starts_with(b"aw") {
            out.push("AO");
            i += 2;
            continue;
        }
        if rem.starts_with(b"ew") {
            out.push("UW");
            i += 2;
            continue;
        }
        if rem.starts_with(b"ie") {
            if i + 2 == n {
                out.push("AY");
            } else {
                out.push("IY");
            }
            i += 2;
            continue;
        }

        // Vowel + R combinations
        if rem.starts_with(b"ar") {
            out.push("AA");
            out.push("R");
            i += 2;
            continue;
        }
        if rem.starts_with(b"er") || rem.starts_with(b"ir") || rem.starts_with(b"ur") {
            out.push("ER");
            i += 2;
            continue;
        }
        if rem.starts_with(b"or") {
            out.push("AO");
            out.push("R");
            i += 2;
            continue;
        }

        // Magic "E" (vowel + single consonant + silent final e)
        let ch = b[i];
        if matches!(ch, b'a' | b'e' | b'i' | b'o' | b'u') && i + 2 < n {
            let next_c = b[i + 1];
            let after_c = b[i + 2];
            let is_single_cons = !is_vowel(next_c) && next_c != b'r' && next_c != b'w' && next_c != b'x';
            let is_magic_e = after_c == b'e' && (i + 3 == n || (i + 4 == n && (b[i + 3] == b's' || b[i + 3] == b'd')));
            let is_v_c_ing = i + 5 == n && &b[i + 2..] == b"ing";
            if is_single_cons && (is_magic_e || is_v_c_ing) {
                match ch {
                    b'a' => out.push("EY"),
                    b'e' => out.push("IY"),
                    b'i' => out.push("AY"),
                    b'o' => out.push("OW"),
                    b'u' => {
                        out.push("Y");
                        out.push("UW");
                    }
                    _ => unreachable!(),
                }
                i += 1;
                continue;
            }
        }

        // Single letter rules
        match ch {
            b'a' => out.push("AE"),
            b'b' => out.push("B"),
            b'c' => {
                if i + 1 < n && matches!(b[i + 1], b'e' | b'i' | b'y') {
                    out.push("S");
                } else {
                    out.push("K");
                }
            }
            b'd' => out.push("D"),
            b'e' => {
                // Silent final 'e'
                if i == n - 1 && n > 1 {
                    // Do nothing
                } else {
                    out.push("EH");
                }
            }
            b'f' => out.push("F"),
            b'g' => {
                if i + 1 < n && matches!(b[i + 1], b'e' | b'i' | b'y') {
                    out.push("JH");
                } else {
                    out.push("G");
                }
            }
            b'h' => out.push("HH"),
            b'i' => out.push("IH"),
            b'j' => out.push("JH"),
            b'k' => out.push("K"),
            b'l' => out.push("L"),
            b'm' => out.push("M"),
            b'n' => out.push("N"),
            b'o' => out.push("AA"),
            b'p' => out.push("P"),
            b'q' => out.push("K"),
            b'r' => out.push("R"),
            b's' => {
                if i > 0 && i + 1 < n && is_vowel(b[i - 1]) && is_vowel(b[i + 1]) {
                    out.push("Z");
                } else {
                    out.push("S");
                }
            }
            b't' => out.push("T"),
            b'u' => out.push("AH"),
            b'v' => out.push("V"),
            b'w' => out.push("W"),
            b'x' => {
                out.push("K");
                out.push("S");
            }
            b'y' => {
                if i == 0 && i + 1 < n && is_vowel(b[i + 1]) {
                    out.push("Y");
                } else if i == n - 1 {
                    out.push("IY");
                } else {
                    out.push("IH");
                }
            }
            b'z' => out.push("Z"),
            _ => {}
        }
        i += 1;
    }
}

const EXCEPTION_BUCKETS: [(usize, usize); 26] = {
    let mut b = [(0usize, 0usize); 26];
    let mut i = 0usize;
    while i < COMMON_MUSIC_EXCEPTIONS.len() {
        let ch = COMMON_MUSIC_EXCEPTIONS[i].0.as_bytes()[0];
        if ch >= b'a' && ch <= b'z' {
            let k = (ch - b'a') as usize;
            if b[k].1 == 0 {
                b[k] = (i, i + 1);
            } else {
                b[k].1 = i + 1;
            }
        }
        i += 1;
    }
    b
};

/// Convert arbitrary English text into space-separated ARPABET phonemes.
/// Checks the compact 150+ music/lyric exception table first, falling back to
/// Naval Research Lab-style grapheme-to-phoneme rules for any unknown words.
pub fn english_to_arpabet(text: &str) -> String {
    let mut result = String::with_capacity(text.len().saturating_mul(2));
    let mut lower_buf = [0u8; 64];
    let mut lower_heap = String::new();

    let handle_word = |clean: &str, result: &mut String, lower_buf: &mut [u8; 64], lower_heap: &mut String| {
        if clean.is_empty() {
            return;
        }
        let lower_bytes: &[u8] = if clean.is_ascii() && clean.len() <= lower_buf.len() {
            for (dst, &src) in lower_buf.iter_mut().zip(clean.as_bytes()) {
                *dst = src.to_ascii_lowercase();
            }
            &lower_buf[..clean.len()]
        } else {
            lower_heap.clear();
            lower_heap.reserve(clean.len());
            for ch in clean.chars() {
                lower_heap.push(ch.to_ascii_lowercase());
            }
            lower_heap.as_bytes()
        };

        let first = lower_bytes[0];
        let found = if first >= b'a' && first <= b'z' {
            let (s, e) = EXCEPTION_BUCKETS[(first - b'a') as usize];
            if s < e {
                let lower_str = core::str::from_utf8(lower_bytes).unwrap_or("");
                COMMON_MUSIC_EXCEPTIONS[s..e]
                    .binary_search_by_key(&lower_str, |&(k, _)| k)
                    .ok()
                    .map(|off| COMMON_MUSIC_EXCEPTIONS[s + off].1)
            } else {
                None
            }
        } else {
            None
        };
        if let Some(phone) = found {
            if !phone.is_empty() {
                if !result.is_empty() {
                    result.push(' ');
                }
                result.push_str(phone);
            }
        } else {
            g2p_word_into(lower_bytes, result);
        }
    };

    if text.is_ascii() {
        let bs = text.as_bytes();
        let mut i = 0usize;
        while i < bs.len() {
            while i < bs.len() && !bs[i].is_ascii_alphabetic() {
                i += 1;
            }
            let s = i;
            while i < bs.len() && bs[i].is_ascii_alphabetic() {
                i += 1;
            }
            if i > s {
                if let Ok(tok) = core::str::from_utf8(&bs[s..i]) {
                    handle_word(tok, &mut result, &mut lower_buf, &mut lower_heap);
                }
            }
        }
    } else {
        for token in text.split(|c: char| !c.is_alphabetic()) {
            handle_word(token.trim(), &mut result, &mut lower_buf, &mut lower_heap);
        }
    }

    result
}

/// Convert a single Japanese Hiragana kana (or digraph) into phonemes.
fn hiragana_char_to_phonemes(c: char, next_c: Option<char>) -> (Option<&'static str>, usize) {
    // Check for yōon (digraphs with small ya, yu, yo)
    if let Some(next) = next_c {
        match (c, next) {
            ('き', 'ゃ') => return (Some("K Y A"), 2),
            ('き', 'ゅ') => return (Some("K Y U"), 2),
            ('き', 'ょ') => return (Some("K Y O"), 2),
            ('し', 'ゃ') => return (Some("SH A"), 2),
            ('し', 'ゅ') => return (Some("SH U"), 2),
            ('し', 'ょ') => return (Some("SH O"), 2),
            ('ち', 'ゃ') => return (Some("CH A"), 2),
            ('ち', 'ゅ') => return (Some("CH U"), 2),
            ('ち', 'ょ') => return (Some("CH O"), 2),
            ('に', 'ゃ') => return (Some("N Y A"), 2),
            ('に', 'ゅ') => return (Some("N Y U"), 2),
            ('に', 'ょ') => return (Some("N Y O"), 2),
            ('ひ', 'ゃ') => return (Some("H Y A"), 2),
            ('ひ', 'ゅ') => return (Some("H Y U"), 2),
            ('ひ', 'ょ') => return (Some("H Y O"), 2),
            ('み', 'ゃ') => return (Some("M Y A"), 2),
            ('み', 'ゅ') => return (Some("M Y U"), 2),
            ('み', 'ょ') => return (Some("M Y O"), 2),
            ('り', 'ゃ') => return (Some("R Y A"), 2),
            ('り', 'ゅ') => return (Some("R Y U"), 2),
            ('り', 'ょ') => return (Some("R Y O"), 2),
            ('ぎ', 'ゃ') => return (Some("G Y A"), 2),
            ('ぎ', 'ゅ') => return (Some("G Y U"), 2),
            ('ぎ', 'ょ') => return (Some("G Y O"), 2),
            ('じ', 'ゃ') => return (Some("J A"), 2),
            ('じ', 'ゅ') => return (Some("J U"), 2),
            ('じ', 'ょ') => return (Some("J O"), 2),
            ('び', 'ゃ') => return (Some("B Y A"), 2),
            ('び', 'ゅ') => return (Some("B Y U"), 2),
            ('び', 'ょ') => return (Some("B Y O"), 2),
            ('ぴ', 'ゃ') => return (Some("P Y A"), 2),
            ('ぴ', 'ゅ') => return (Some("P Y U"), 2),
            ('ぴ', 'ょ') => return (Some("P Y O"), 2),
            _ => {}
        }
    }

    let code = match c {
        'あ' | 'ぁ' => "A",
        'い' | 'ぃ' => "I",
        'う' | 'ぅ' => "U",
        'え' | 'ぇ' => "E",
        'お' | 'ぉ' => "O",
        'か' => "K A",
        'き' => "K I",
        'く' => "K U",
        'け' => "K E",
        'こ' => "K O",
        'さ' => "S A",
        'し' => "SH I",
        'す' => "S U",
        'せ' => "S E",
        'そ' => "S O",
        'た' => "T A",
        'ち' => "CH I",
        'つ' => "TS U",
        'て' => "T E",
        'と' => "T O",
        'な' => "N A",
        'に' => "N I",
        'ぬ' => "N U",
        'ね' => "N E",
        'の' => "N O",
        'は' => "H A",
        'ひ' => "H I",
        'ふ' => "F U",
        'へ' => "H E",
        'ほ' => "H O",
        'ま' => "M A",
        'み' => "M I",
        'む' => "M U",
        'め' => "M E",
        'も' => "M O",
        'や' | 'ゃ' => "Y A",
        'ゆ' | 'ゅ' => "Y U",
        'よ' | 'ょ' => "Y O",
        'ら' => "R A",
        'り' => "R I",
        'る' => "R U",
        'れ' => "R E",
        'ろ' => "R O",
        'わ' => "W A",
        'を' => "O",
        'ん' => "N",
        'が' => "G A",
        'ぎ' => "G I",
        'ぐ' => "G U",
        'げ' => "G E",
        'ご' => "G O",
        'ざ' => "Z A",
        'じ' => "J I",
        'ず' => "Z U",
        'ぜ' => "Z E",
        'ぞ' => "Z O",
        'だ' => "D A",
        'ぢ' => "J I",
        'づ' => "Z U",
        'で' => "D E",
        'ど' => "D O",
        'ば' => "B A",
        'び' => "B I",
        'ぶ' => "B U",
        'べ' => "B E",
        'ぼ' => "B O",
        'ぱ' => "P A",
        'ぴ' => "P I",
        'ぷ' => "P U",
        'ぺ' => "P E",
        'ぽ' => "P O",
        'っ' => "",
        _ => return (None, 1),
    };

    (Some(code), 1)
}

/// Convert an ASCII Romaji syllable slice to Japanese phonemes.
#[inline]
fn romaji_syllable(b: &[u8]) -> Option<(&'static str, usize)> {
    let b0 = *b.first()?;
    let b1 = b.get(1).copied();
    let b2 = b.get(2).copied();
    match b0 {
        b'k' => match (b1, b2) {
            (Some(b'y'), Some(b'a')) => Some(("K Y A", 3)),
            (Some(b'y'), Some(b'u')) => Some(("K Y U", 3)),
            (Some(b'y'), Some(b'o')) => Some(("K Y O", 3)),
            (Some(b'a'), _) => Some(("K A", 2)),
            (Some(b'i'), _) => Some(("K I", 2)),
            (Some(b'u'), _) => Some(("K U", 2)),
            (Some(b'e'), _) => Some(("K E", 2)),
            (Some(b'o'), _) => Some(("K O", 2)),
            _ => None,
        },
        b's' => match (b1, b2) {
            (Some(b'h'), Some(b'a')) => Some(("SH A", 3)),
            (Some(b'h'), Some(b'u')) => Some(("SH U", 3)),
            (Some(b'h'), Some(b'o')) => Some(("SH O", 3)),
            (Some(b'h'), Some(b'i')) => Some(("SH I", 3)),
            (Some(b'a'), _) => Some(("S A", 2)),
            (Some(b'u'), _) => Some(("S U", 2)),
            (Some(b'e'), _) => Some(("S E", 2)),
            (Some(b'o'), _) => Some(("S O", 2)),
            _ => None,
        },
        b'c' => match (b1, b2) {
            (Some(b'h'), Some(b'a')) => Some(("CH A", 3)),
            (Some(b'h'), Some(b'u')) => Some(("CH U", 3)),
            (Some(b'h'), Some(b'o')) => Some(("CH O", 3)),
            (Some(b'h'), Some(b'i')) => Some(("CH I", 3)),
            _ => None,
        },
        b't' => match (b1, b2) {
            (Some(b's'), Some(b'u')) => Some(("TS U", 3)),
            (Some(b'a'), _) => Some(("T A", 2)),
            (Some(b'e'), _) => Some(("T E", 2)),
            (Some(b'o'), _) => Some(("T O", 2)),
            _ => None,
        },
        b'n' => match (b1, b2) {
            (Some(b'y'), Some(b'a')) => Some(("N Y A", 3)),
            (Some(b'y'), Some(b'u')) => Some(("N Y U", 3)),
            (Some(b'y'), Some(b'o')) => Some(("N Y O", 3)),
            (Some(b'a'), _) => Some(("N A", 2)),
            (Some(b'i'), _) => Some(("N I", 2)),
            (Some(b'u'), _) => Some(("N U", 2)),
            (Some(b'e'), _) => Some(("N E", 2)),
            (Some(b'o'), _) => Some(("N O", 2)),
            _ => Some(("N", 1)),
        },
        b'h' => match (b1, b2) {
            (Some(b'y'), Some(b'a')) => Some(("H Y A", 3)),
            (Some(b'y'), Some(b'u')) => Some(("H Y U", 3)),
            (Some(b'y'), Some(b'o')) => Some(("H Y O", 3)),
            (Some(b'a'), _) => Some(("H A", 2)),
            (Some(b'i'), _) => Some(("H I", 2)),
            (Some(b'e'), _) => Some(("H E", 2)),
            (Some(b'o'), _) => Some(("H O", 2)),
            _ => None,
        },
        b'f' if b1 == Some(b'u') => Some(("F U", 2)),
        b'm' => match (b1, b2) {
            (Some(b'y'), Some(b'a')) => Some(("M Y A", 3)),
            (Some(b'y'), Some(b'u')) => Some(("M Y U", 3)),
            (Some(b'y'), Some(b'o')) => Some(("M Y O", 3)),
            (Some(b'a'), _) => Some(("M A", 2)),
            (Some(b'i'), _) => Some(("M I", 2)),
            (Some(b'u'), _) => Some(("M U", 2)),
            (Some(b'e'), _) => Some(("M E", 2)),
            (Some(b'o'), _) => Some(("M O", 2)),
            _ => None,
        },
        b'y' => match b1 {
            Some(b'a') => Some(("Y A", 2)),
            Some(b'u') => Some(("Y U", 2)),
            Some(b'o') => Some(("Y O", 2)),
            _ => None,
        },
        b'r' => match (b1, b2) {
            (Some(b'y'), Some(b'a')) => Some(("R Y A", 3)),
            (Some(b'y'), Some(b'u')) => Some(("R Y U", 3)),
            (Some(b'y'), Some(b'o')) => Some(("R Y O", 3)),
            (Some(b'a'), _) => Some(("R A", 2)),
            (Some(b'i'), _) => Some(("R I", 2)),
            (Some(b'u'), _) => Some(("R U", 2)),
            (Some(b'e'), _) => Some(("R E", 2)),
            (Some(b'o'), _) => Some(("R O", 2)),
            _ => None,
        },
        b'w' => match b1 {
            Some(b'a') => Some(("W A", 2)),
            Some(b'o') => Some(("O", 2)),
            _ => None,
        },
        b'g' => match (b1, b2) {
            (Some(b'y'), Some(b'a')) => Some(("G Y A", 3)),
            (Some(b'y'), Some(b'u')) => Some(("G Y U", 3)),
            (Some(b'y'), Some(b'o')) => Some(("G Y O", 3)),
            (Some(b'a'), _) => Some(("G A", 2)),
            (Some(b'i'), _) => Some(("G I", 2)),
            (Some(b'u'), _) => Some(("G U", 2)),
            (Some(b'e'), _) => Some(("G E", 2)),
            (Some(b'o'), _) => Some(("G O", 2)),
            _ => None,
        },
        b'z' => match b1 {
            Some(b'a') => Some(("Z A", 2)),
            Some(b'u') => Some(("Z U", 2)),
            Some(b'e') => Some(("Z E", 2)),
            Some(b'o') => Some(("Z O", 2)),
            _ => None,
        },
        b'j' if b1 == Some(b'i') => Some(("J I", 2)),
        b'd' => match b1 {
            Some(b'a') => Some(("D A", 2)),
            Some(b'e') => Some(("D E", 2)),
            Some(b'o') => Some(("D O", 2)),
            _ => None,
        },
        b'b' => match (b1, b2) {
            (Some(b'y'), Some(b'a')) => Some(("B Y A", 3)),
            (Some(b'y'), Some(b'u')) => Some(("B Y U", 3)),
            (Some(b'y'), Some(b'o')) => Some(("B Y O", 3)),
            (Some(b'a'), _) => Some(("B A", 2)),
            (Some(b'i'), _) => Some(("B I", 2)),
            (Some(b'u'), _) => Some(("B U", 2)),
            (Some(b'e'), _) => Some(("B E", 2)),
            (Some(b'o'), _) => Some(("B O", 2)),
            _ => None,
        },
        b'p' => match (b1, b2) {
            (Some(b'y'), Some(b'a')) => Some(("P Y A", 3)),
            (Some(b'y'), Some(b'u')) => Some(("P Y U", 3)),
            (Some(b'y'), Some(b'o')) => Some(("P Y O", 3)),
            (Some(b'a'), _) => Some(("P A", 2)),
            (Some(b'i'), _) => Some(("P I", 2)),
            (Some(b'u'), _) => Some(("P U", 2)),
            (Some(b'e'), _) => Some(("P E", 2)),
            (Some(b'o'), _) => Some(("P O", 2)),
            _ => None,
        },
        b'a' => Some(("A", 1)),
        b'i' => Some(("I", 1)),
        b'u' => Some(("U", 1)),
        b'e' => Some(("E", 1)),
        b'o' => Some(("O", 1)),
        _ => None,
    }
}

/// Convert Japanese Romaji, Hiragana, and Katakana text into a sequence of phonemes,
/// prefixed with the `[bank=ja]` selector token.
pub fn japanese_to_phonemes(text: &str) -> String {
    let mut result = String::with_capacity(10 + text.len().saturating_mul(2));
    result.push_str("[bank=ja]");
    let mut last_item: Option<&'static str> = None;

    let mut stack_buf = [0u8; 64];
    let mut stack_len = 0usize;
    let mut heap_buf: Vec<u8> = Vec::new();
    let mut use_heap = false;

    let push_item = |item: &'static str, dst: &mut String, last: &mut Option<&'static str>| {
        if !item.is_empty() {
            for phone in item.split_whitespace() {
                dst.push(' ');
                dst.push_str(phone);
            }
            *last = Some(item);
        }
    };

    let flush_buf = |buf: &[u8], dst: &mut String, last: &mut Option<&'static str>| {
        let mut idx = 0;
        let len = buf.len();
        while idx < len {
            // Check double consonants (sokuon) e.g. "kk", "tt", "ss", "pp"
            if idx + 1 < len
                && buf[idx] == buf[idx + 1]
                && !matches!(buf[idx], b'a' | b'i' | b'u' | b'e' | b'o' | b'n')
            {
                // Skip the first consonant (mimicking sokuon gemination)
                idx += 1;
                continue;
            }
            if let Some((syl, adv)) = romaji_syllable(&buf[idx..]) {
                push_item(syl, dst, last);
                idx += adv;
            } else {
                idx += 1;
            }
        }
    };

    let flush_ascii = |stack_buf: &[u8; 64],
                       stack_len: &mut usize,
                       heap_buf: &mut Vec<u8>,
                       use_heap: &mut bool,
                       dst: &mut String,
                       last: &mut Option<&'static str>| {
        if *use_heap {
            flush_buf(heap_buf, dst, last);
            heap_buf.clear();
            *use_heap = false;
            *stack_len = 0;
        } else if *stack_len > 0 {
            flush_buf(&stack_buf[..*stack_len], dst, last);
            *stack_len = 0;
        }
    };

    let mut it = text.chars();
    let mut cur = it.next();
    let mut next = it.next();
    while let Some(c) = cur {
        // Prolonged sound mark (ー) extends previous vowel if available
        if c == 'ー' || c == '-' {
            if let Some(last) = last_item {
                if let Some(vowel) = last.split_whitespace().last() {
                    match vowel {
                        "A" | "I" | "U" | "E" | "O" => push_item(vowel, &mut result, &mut last_item),
                        _ => {}
                    }
                }
            }
            cur = next;
            next = it.next();
            continue;
        }

        // Check if character is Katakana (U+30A1..=U+30F6), convert to Hiragana offset (-0x60)
        let norm_c = match c {
            '\u{30A1}'..='\u{30F6}' => char::from_u32(c as u32 - 0x60).unwrap_or(c),
            _ => c,
        };

        if ('\u{3041}'..='\u{3096}').contains(&norm_c) {
            flush_ascii(&stack_buf, &mut stack_len, &mut heap_buf, &mut use_heap, &mut result, &mut last_item);
            let next_c = next.map(|n_c| match n_c {
                '\u{30A1}'..='\u{30F6}' => char::from_u32(n_c as u32 - 0x60).unwrap_or(n_c),
                _ => n_c,
            });
            let (phones, consumed) = hiragana_char_to_phonemes(norm_c, next_c);
            if let Some(p) = phones {
                push_item(p, &mut result, &mut last_item);
            }
            if consumed == 2 {
                cur = it.next();
                next = it.next();
            } else {
                cur = next;
                next = it.next();
            }
        } else if c.is_ascii_alphabetic() {
            let lb = c.to_ascii_lowercase() as u8;
            if use_heap {
                heap_buf.push(lb);
            } else if stack_len < stack_buf.len() {
                stack_buf[stack_len] = lb;
                stack_len += 1;
            } else {
                heap_buf.clear();
                heap_buf.reserve(stack_len + 16);
                heap_buf.extend_from_slice(&stack_buf[..stack_len]);
                heap_buf.push(lb);
                use_heap = true;
            }
            cur = next;
            next = it.next();
        } else {
            flush_ascii(&stack_buf, &mut stack_len, &mut heap_buf, &mut use_heap, &mut result, &mut last_item);
            cur = next;
            next = it.next();
        }
    }

    flush_ascii(&stack_buf, &mut stack_len, &mut heap_buf, &mut use_heap, &mut result, &mut last_item);
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_common_music_exceptions_sorted() {
        for i in 1..COMMON_MUSIC_EXCEPTIONS.len() {
            assert!(
                COMMON_MUSIC_EXCEPTIONS[i - 1].0 < COMMON_MUSIC_EXCEPTIONS[i].0,
                "Dictionary not strictly sorted: {} vs {}",
                COMMON_MUSIC_EXCEPTIONS[i - 1].0,
                COMMON_MUSIC_EXCEPTIONS[i].0
            );
        }
        assert!(COMMON_MUSIC_EXCEPTIONS.len() >= 150);
    }

    #[test]
    fn test_english_dictionary_words() {
        assert_eq!(english_to_arpabet("love"), "L AH V");
        assert_eq!(english_to_arpabet("heart"), "HH AA R T");
        assert_eq!(english_to_arpabet("night"), "N AY T");
        assert_eq!(english_to_arpabet("fire"), "F AY ER");
        assert_eq!(english_to_arpabet("dream"), "D R IY M");
        assert_eq!(english_to_arpabet("music"), "M Y UW Z IH K");
        assert_eq!(english_to_arpabet("machine"), "M AH SH IY N");
        assert_eq!(english_to_arpabet("future"), "F Y UW CH ER");
        assert_eq!(english_to_arpabet("dance"), "D AE N S");
        assert_eq!(english_to_arpabet("voice"), "V OY S");
        assert_eq!(english_to_arpabet("better"), "B EH T ER");
        assert_eq!(english_to_arpabet("faster"), "F AE S T ER");
        assert_eq!(english_to_arpabet("stronger"), "S T R AO NG ER");
        assert_eq!(english_to_arpabet("harder"), "HH AA R D ER");
        assert_eq!(english_to_arpabet("alive"), "AH L AY V");
    }

    #[test]
    fn test_english_rule_engine_arbitrary_words() {
        // Test NRL rule engine with arbitrary words not in the exception table
        let res = english_to_arpabet("robot nation shining");
        assert!(res.contains("SH AH N")); // -tion
        assert!(res.contains("SH AY N")); // shine/shining
    }

    #[test]
    fn test_english_punctuation_and_casing() {
        let input = "I love music! Faster, Harder, Stronger.";
        let res = english_to_arpabet(input);
        assert_eq!(
            res,
            "AY L AH V M Y UW Z IH K F AE S T ER HH AA R D ER S T R AO NG ER"
        );
    }

    #[test]
    fn test_japanese_romaji() {
        let res = japanese_to_phonemes("karaoke");
        assert_eq!(res, "[bank=ja] K A R A O K E");

        let res2 = japanese_to_phonemes("tokyo");
        assert_eq!(res2, "[bank=ja] T O K Y O");

        let res3 = japanese_to_phonemes("sushi");
        assert_eq!(res3, "[bank=ja] S U SH I");

        let res4 = japanese_to_phonemes("tsunami");
        assert_eq!(res4, "[bank=ja] TS U N A M I");

        let res5 = japanese_to_phonemes("fuji");
        assert_eq!(res5, "[bank=ja] F U J I");
    }

    #[test]
    fn test_japanese_kana() {
        // Hiragana: こんにちは
        let res = japanese_to_phonemes("こんにちは");
        assert_eq!(res, "[bank=ja] K O N N I CH I H A");

        // Katakana: カラオケ
        let res2 = japanese_to_phonemes("カラオケ");
        assert_eq!(res2, "[bank=ja] K A R A O K E");

        // Yōon: とうきょう (Toukyou)
        let res3 = japanese_to_phonemes("とうきょう");
        assert_eq!(res3, "[bank=ja] T O U K Y O U");
    }

    #[test]
    fn test_english_edge_cases() {
        assert_eq!(english_to_arpabet(""), "");
        assert_eq!(english_to_arpabet("   ... ??? !!! "), "");
        // Magic E words
        assert_eq!(english_to_arpabet("gate"), "G EY T");
        assert_eq!(english_to_arpabet("hope"), "HH OW P");
        assert_eq!(english_to_arpabet("fine"), "F AY N");
        assert_eq!(english_to_arpabet("cube"), "K Y UW B");
    }

    #[test]
    fn test_japanese_geminates_and_prolonged() {
        // Geminate consonant "chotto" -> skips double 't'
        let res1 = japanese_to_phonemes("chotto");
        assert_eq!(res1, "[bank=ja] CH O T O");

        // Katakana with prolonged mark: ラーメン -> R A A M E N
        let res2 = japanese_to_phonemes("ラーメン");
        assert_eq!(res2, "[bank=ja] R A A M E N");
    }
}
