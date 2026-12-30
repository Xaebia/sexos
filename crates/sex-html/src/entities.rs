// SPDX-License-Identifier: GPL-3.0-only
//! HTML character references (`&amp;`, `&#38;`, `&#x26;`, named Latin-1/Greek/symbol
//! entities) and Windows-1252 mapping. Shared by `sex-html::parse` and Kaleidoscope's
//! reader-mode text converter.
use alloc::string::String;

/// Windows-1252 0x80..=0x9F code points; `0` marks the five undefined slots.
const WIN1252: [u16; 32] = [
    0x20AC, 0, 0x201A, 0x0192, 0x201E, 0x2026, 0x2020, 0x2021, 0x02C6, 0x2030, 0x0160, 0x2039, 0x0152, 0, 0x017D, 0,
    0, 0x2018, 0x2019, 0x201C, 0x201D, 0x2022, 0x2013, 0x2014, 0x02DC, 0x2122, 0x0161, 0x203A, 0x0153, 0, 0x017E, 0x0178,
];

/// HTML5 numeric-reference Windows-1252 remapping for `0x80..=0x9F`.
pub fn windows_1252(v: u32) -> u32 {
    match WIN1252[(v - 0x80) as usize] {
        0 => v,
        mapped => mapped as u32,
    }
}

/// Windows-1252 (a superset of ISO-8859-1's printable range) byte to Unicode.
pub fn cp1252(b: u8) -> char {
    let code = if (0x80..0xA0).contains(&b) {
        match WIN1252[(b - 0x80) as usize] {
            0 => 0xFFFD,
            mapped => mapped as u32,
        }
    } else {
        b as u32
    };
    char::from_u32(code).unwrap_or('\u{FFFD}')
}

/// Common, Latin-1, and Greek named HTML character references (exact length-bucketed match).
/// Capitalized Greek names map to U+0391..=U+03A9 except `Sigmaf`, which is unassigned.
#[inline]
fn named_bytes(name: &[u8]) -> Option<char> {
    match name.len() {
        2 => Some(match name {
            b"lt" => '<', b"LT" => '<', b"gt" => '>', b"GT" => '>', b"le" => '≤', b"ge" => '≥', b"ne" => '≠',
            b"mu" => '\u{3BC}', b"nu" => '\u{3BD}', b"xi" => '\u{3BE}', b"pi" => '\u{3C0}', b"Mu" => '\u{39C}',
            b"Nu" => '\u{39D}', b"Xi" => '\u{39E}', b"Pi" => '\u{3A0}',
            _ => return None,
        }),
        3 => Some(match name {
            b"amp" => '&', b"AMP" => '&', b"reg" => '®', b"REG" => '®', b"deg" => '°', b"yen" => '¥',
            b"shy" => '\u{AD}', b"zwj" => '\u{200D}', b"sum" => '∑', b"cap" => '∩', b"cup" => '∪', b"loz" => '◊',
            b"uml" => '¨', b"sim" => '∼', b"sub" => '⊂', b"sup" => '⊃', b"ang" => '∠', b"int" => '∫',
            b"ETH" => '\u{D0}', b"eth" => '\u{F0}', b"eta" => '\u{3B7}', b"rho" => '\u{3C1}', b"tau" => '\u{3C4}',
            b"phi" => '\u{3C6}', b"chi" => '\u{3C7}', b"psi" => '\u{3C8}', b"Eta" => '\u{397}', b"Rho" => '\u{3A1}',
            b"Tau" => '\u{3A4}', b"Phi" => '\u{3A6}', b"Chi" => '\u{3A7}', b"Psi" => '\u{3A8}',
            _ => return None,
        }),
        4 => Some(match name {
            b"quot" => '"', b"QUOT" => '"', b"apos" => '\'', b"nbsp" => '\u{A0}', b"copy" => '©', b"COPY" => '©',
            b"bull" => '•', b"euro" => '€', b"cent" => '¢', b"sect" => '§', b"para" => '¶', b"larr" => '←',
            b"rarr" => '→', b"uarr" => '↑', b"darr" => '↓', b"harr" => '↔', b"rArr" => '⇒', b"lArr" => '⇐',
            b"hArr" => '⇔', b"uArr" => '⇑', b"dArr" => '⇓', b"zwnj" => '\u{200C}', b"ensp" => '\u{2002}',
            b"emsp" => '\u{2003}', b"sup1" => '¹', b"sup2" => '²', b"sup3" => '³', b"prod" => '∏', b"part" => '∂',
            b"isin" => '∈', b"star" => '☆', b"ordf" => 'ª', b"ordm" => 'º', b"macr" => '¯', b"cong" => '≅',
            b"perp" => '⊥', b"sdot" => '⋅', b"lang" => '⟨', b"rang" => '⟩', b"Yuml" => 'Ÿ', b"fnof" => 'ƒ',
            b"circ" => 'ˆ', b"prop" => '∝', b"Auml" => '\u{C4}', b"Euml" => '\u{CB}', b"Iuml" => '\u{CF}',
            b"Ouml" => '\u{D6}', b"Uuml" => '\u{DC}', b"auml" => '\u{E4}', b"euml" => '\u{EB}', b"iuml" => '\u{EF}',
            b"ouml" => '\u{F6}', b"uuml" => '\u{FC}', b"yuml" => '\u{FF}', b"beta" => '\u{3B2}',
            b"zeta" => '\u{3B6}', b"iota" => '\u{3B9}', b"Beta" => '\u{392}', b"Zeta" => '\u{396}',
            b"Iota" => '\u{399}',
            _ => return None,
        }),
        5 => Some(match name {
            b"trade" => '™', b"mdash" => '—', b"ndash" => '–', b"lsquo" => '‘', b"rsquo" => '’', b"ldquo" => '“',
            b"rdquo" => '”', b"laquo" => '«', b"raquo" => '»', b"pound" => '£', b"crarr" => '↵', b"iexcl" => '¡',
            b"micro" => 'µ', b"infin" => '∞', b"minus" => '−', b"asymp" => '≈', b"equiv" => '≡', b"radic" => '√',
            b"nabla" => '∇', b"notin" => '∉', b"exist" => '∃', b"empty" => '∅', b"prime" => '′', b"Prime" => '″',
            b"sbquo" => '‚', b"bdquo" => '„', b"clubs" => '♣', b"diams" => '♦', b"check" => '✓', b"starf" => '★',
            b"cross" => '✗', b"acute" => '´', b"cedil" => '¸', b"oline" => '‾', b"frasl" => '⁄', b"lceil" => '⌈',
            b"rceil" => '⌉', b"OElig" => 'Œ', b"oelig" => 'œ', b"tilde" => '˜', b"Acirc" => '\u{C2}',
            b"Aring" => '\u{C5}', b"AElig" => '\u{C6}', b"Ecirc" => '\u{CA}', b"Icirc" => '\u{CE}',
            b"Ocirc" => '\u{D4}', b"times" => '\u{D7}', b"Ucirc" => '\u{DB}', b"THORN" => '\u{DE}',
            b"szlig" => '\u{DF}', b"acirc" => '\u{E2}', b"aring" => '\u{E5}', b"aelig" => '\u{E6}',
            b"ecirc" => '\u{EA}', b"icirc" => '\u{EE}', b"ocirc" => '\u{F4}', b"ucirc" => '\u{FB}',
            b"thorn" => '\u{FE}', b"alpha" => '\u{3B1}', b"gamma" => '\u{3B3}', b"delta" => '\u{3B4}',
            b"theta" => '\u{3B8}', b"kappa" => '\u{3BA}', b"sigma" => '\u{3C3}', b"omega" => '\u{3C9}',
            b"Alpha" => '\u{391}', b"Gamma" => '\u{393}', b"Delta" => '\u{394}', b"Theta" => '\u{398}',
            b"Kappa" => '\u{39A}', b"Sigma" => '\u{3A3}', b"Omega" => '\u{3A9}',
            _ => return None,
        }),
        6 => Some(match name {
            b"hellip" => '…', b"middot" => '·', b"plusmn" => '±', b"iquest" => '¿', b"thinsp" => '\u{2009}',
            b"frac12" => '½', b"frac14" => '¼', b"frac34" => '¾', b"forall" => '∀', b"dagger" => '†',
            b"Dagger" => '‡', b"permil" => '‰', b"lsaquo" => '‹', b"rsaquo" => '›', b"spades" => '♠',
            b"hearts" => '♥', b"curren" => '¤', b"brvbar" => '¦', b"lowast" => '∗', b"lfloor" => '⌊',
            b"rfloor" => '⌋', b"Scaron" => 'Š', b"scaron" => 'š', b"hyphen" => '\u{2010}', b"there4" => '∴',
            b"Agrave" => '\u{C0}', b"Aacute" => '\u{C1}', b"Atilde" => '\u{C3}', b"Ccedil" => '\u{C7}',
            b"Egrave" => '\u{C8}', b"Eacute" => '\u{C9}', b"Igrave" => '\u{CC}', b"Iacute" => '\u{CD}',
            b"Ntilde" => '\u{D1}', b"Ograve" => '\u{D2}', b"Oacute" => '\u{D3}', b"Otilde" => '\u{D5}',
            b"Oslash" => '\u{D8}', b"Ugrave" => '\u{D9}', b"Uacute" => '\u{DA}', b"Yacute" => '\u{DD}',
            b"agrave" => '\u{E0}', b"aacute" => '\u{E1}', b"atilde" => '\u{E3}', b"ccedil" => '\u{E7}',
            b"egrave" => '\u{E8}', b"eacute" => '\u{E9}', b"igrave" => '\u{EC}', b"iacute" => '\u{ED}',
            b"ntilde" => '\u{F1}', b"ograve" => '\u{F2}', b"oacute" => '\u{F3}', b"otilde" => '\u{F5}',
            b"divide" => '\u{F7}', b"oslash" => '\u{F8}', b"ugrave" => '\u{F9}', b"uacute" => '\u{FA}',
            b"yacute" => '\u{FD}', b"lambda" => '\u{3BB}', b"sigmaf" => '\u{3C2}', b"Lambda" => '\u{39B}',
            _ => return None,
        }),
        7 => Some(match name {
            b"epsilon" => '\u{3B5}', b"omicron" => '\u{3BF}', b"upsilon" => '\u{3C5}', b"Epsilon" => '\u{395}',
            b"Omicron" => '\u{39F}', b"Upsilon" => '\u{3A5}',
            _ => return None,
        }),
        _ => None,
    }
}

pub fn named(name: &str) -> Option<char> {
    named_bytes(name.as_bytes())
}

/// Carry-free, borrow-free 32-byte-unrolled SWAR scan for `b'&'` (self-contained so
/// `apps/kaleidoscope/src/html_text.rs` can include `entities.rs` via `#[path]`).
#[inline]
fn find_amp(hay: &[u8]) -> Option<usize> {
    const LO7: u64 = 0x7F7F_7F7F_7F7F_7F7F;
    const AMP: u64 = 0x2626_2626_2626_2626;
    #[inline(always)]
    fn mask(w: u64) -> u64 {
        let x = w ^ AMP;
        !(((x & LO7).wrapping_add(LO7)) | x | LO7)
    }
    let len = hay.len();
    let mut i = 0;
    while i + 32 <= len {
        let m0 = mask(u64::from_le_bytes(hay[i..i + 8].try_into().unwrap()));
        let m1 = mask(u64::from_le_bytes(hay[i + 8..i + 16].try_into().unwrap()));
        let m2 = mask(u64::from_le_bytes(hay[i + 16..i + 24].try_into().unwrap()));
        let m3 = mask(u64::from_le_bytes(hay[i + 24..i + 32].try_into().unwrap()));
        if (m0 | m1 | m2 | m3) != 0 {
            if m0 != 0 { return Some(i + (m0.trailing_zeros() >> 3) as usize); }
            if m1 != 0 { return Some(i + 8 + (m1.trailing_zeros() >> 3) as usize); }
            if m2 != 0 { return Some(i + 16 + (m2.trailing_zeros() >> 3) as usize); }
            return Some(i + 24 + (m3.trailing_zeros() >> 3) as usize);
        }
        i += 32;
    }
    while i + 8 <= len {
        let m = mask(u64::from_le_bytes(hay[i..i + 8].try_into().unwrap()));
        if m != 0 { return Some(i + (m.trailing_zeros() >> 3) as usize); }
        i += 8;
    }
    while i < len {
        if hay[i] == b'&' { return Some(i); }
        i += 1;
    }
    None
}

/// Replaces character references (`&amp;`, `&#38;`, `&#x26;` and the common named ones).
pub fn decode(raw: &str) -> String {
    let bytes = raw.as_bytes();
    let Some(mut at) = find_amp(bytes) else {
        return String::from(raw);
    };
    let mut out = String::with_capacity(raw.len());
    let mut emitted = 0usize;
    loop {
        if at > emitted {
            out.push_str(&raw[emitted..at]);
        }
        let (ch, used) = reference(&raw[at..]);
        let next_scan = match ch {
            Some(c) => {
                out.push(c);
                at + used
            }
            None => {
                out.push('&');
                at + 1
            }
        };
        emitted = next_scan;
        match find_amp(&bytes[next_scan..]) {
            Some(rel) => at = next_scan + rel,
            None => break,
        }
    }
    if emitted < bytes.len() {
        out.push_str(&raw[emitted..]);
    }
    out
}

#[inline]
fn digit_val(b: u8, hex: bool) -> Option<u32> {
    match b {
        b'0'..=b'9' => Some((b - b'0') as u32),
        b'a'..=b'f' if hex => Some((b - b'a' + 10) as u32),
        b'A'..=b'F' if hex => Some((b - b'A' + 10) as u32),
        _ => None,
    }
}

fn reference(s: &str) -> (Option<char>, usize) {
    let b = s.as_bytes();
    if b.get(1) == Some(&b'#') {
        let (hex, start) = if matches!(b.get(2), Some(b'x' | b'X')) { (true, 3) } else { (false, 2) };
        let limit = b.len().min(start + 8);
        let radix = if hex { 16 } else { 10 };
        let mut end = start;
        let mut v = 0u32;
        let mut overflow = false;
        while end < limit {
            let Some(d) = digit_val(b[end], hex) else { break };
            if !overflow {
                match v.checked_mul(radix).and_then(|x| x.checked_add(d)) {
                    Some(nv) => v = nv,
                    None => overflow = true,
                }
            }
            end += 1;
        }
        if end == start { return (None, 0); }
        if overflow { v = 0xFFFD; }
        let v = match v { 0 | 0xD800..=0xDFFF => 0xFFFD, 0x80..=0x9F => windows_1252(v), v => v };
        let c = char::from_u32(v).unwrap_or('\u{FFFD}');
        let used = if b.get(end) == Some(&b';') { end + 1 } else { end };
        return (Some(c), used);
    }
    let limit = b.len().min(34);
    let mut end = 1;
    while end < limit && b[end].is_ascii_alphanumeric() { end += 1; }
    if end > 33 || end == 1 { return (None, 0); }
    let semi = b.get(end) == Some(&b';');
    match named_bytes(&b[1..end]) {
        Some(c) => (Some(c), if semi { end + 1 } else { end }),
        None => (None, 0),
    }
}

/// Decode one `;`-terminated character reference starting after `&` for plain-text
/// readers; returns `(bytes_written, input_bytes_consumed)`.
pub fn decode_entity_bytes(input: &[u8], out: &mut [u8; 4]) -> Option<(usize, usize)> {
    let limit = input.len().min(12);
    let mut end = 0;
    while end < limit && input[end] != b';' { end += 1; }
    if end == limit { return None; }
    let name = &input[..end];
    let ch = if let Some(num) = name.strip_prefix(b"#") {
        let (digits, hex, radix) = match num.first() {
            Some(b'x' | b'X') => (&num[1..], true, 16u32),
            _ => (num, false, 10u32),
        };
        if digits.is_empty() { return None; }
        let mut v: u32 = 0;
        for &d in digits {
            v = v.checked_mul(radix)?.checked_add(digit_val(d, hex)?)?;
        }
        char::from_u32(v).filter(|c| !c.is_control() || matches!(*c, '\n' | '\t'))?
    } else {
        match name {
            b"nbsp" => ' ',
            b"shy" | b"zwnj" | b"zwj" | b"lrm" | b"rlm" => return Some((0, end + 1)),
            _ => named_bytes(name)?,
        }
    };
    Some((ch.encode_utf8(out).len(), end + 1))
}
