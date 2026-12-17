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

/// Latin-1 letters U+00C0..U+00FF by entity name (plus `times` and `divide`).
const LATIN1: [&str; 64] = [
    "Agrave", "Aacute", "Acirc", "Atilde", "Auml", "Aring", "AElig", "Ccedil", "Egrave", "Eacute", "Ecirc", "Euml", "Igrave", "Iacute", "Icirc", "Iuml",
    "ETH", "Ntilde", "Ograve", "Oacute", "Ocirc", "Otilde", "Ouml", "times", "Oslash", "Ugrave", "Uacute", "Ucirc", "Uuml", "Yacute", "THORN", "szlig",
    "agrave", "aacute", "acirc", "atilde", "auml", "aring", "aelig", "ccedil", "egrave", "eacute", "ecirc", "euml", "igrave", "iacute", "icirc", "iuml",
    "eth", "ntilde", "ograve", "oacute", "ocirc", "otilde", "ouml", "divide", "oslash", "ugrave", "uacute", "ucirc", "uuml", "yacute", "thorn", "yuml",
];

/// Greek lowercase U+03B1..U+03C9 (`sigmaf` is U+03C2); capitalized names map to U+0391..
const GREEK: [&str; 25] = [
    "alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota", "kappa", "lambda", "mu", "nu", "xi", "omicron", "pi", "rho", "sigmaf",
    "sigma", "tau", "upsilon", "phi", "chi", "psi", "omega",
];

/// Common named HTML character references outside Latin-1 and Greek.
const NAMED: &[(&str, char)] = &[
    ("amp", '&'), ("AMP", '&'), ("lt", '<'), ("LT", '<'), ("gt", '>'), ("GT", '>'), ("quot", '"'), ("QUOT", '"'), ("apos", '\''),
    ("nbsp", '\u{A0}'), ("copy", '©'), ("COPY", '©'), ("reg", '®'), ("REG", '®'), ("trade", '™'), ("hellip", '…'),
    ("mdash", '—'), ("ndash", '–'), ("lsquo", '‘'), ("rsquo", '’'), ("ldquo", '“'), ("rdquo", '”'), ("laquo", '«'), ("raquo", '»'),
    ("bull", '•'), ("middot", '·'), ("deg", '°'), ("plusmn", '±'), ("euro", '€'), ("pound", '£'), ("yen", '¥'), ("cent", '¢'),
    ("sect", '§'), ("para", '¶'), ("larr", '←'), ("rarr", '→'), ("uarr", '↑'), ("darr", '↓'), ("harr", '↔'), ("rArr", '⇒'),
    ("lArr", '⇐'), ("hArr", '⇔'), ("uArr", '⇑'), ("dArr", '⇓'), ("crarr", '↵'), ("iexcl", '¡'), ("iquest", '¿'), ("shy", '\u{AD}'),
    ("zwj", '\u{200D}'), ("zwnj", '\u{200C}'), ("thinsp", '\u{2009}'), ("ensp", '\u{2002}'), ("emsp", '\u{2003}'),
    ("frac12", '½'), ("frac14", '¼'), ("frac34", '¾'), ("sup1", '¹'), ("sup2", '²'), ("sup3", '³'), ("micro", 'µ'),
    ("le", '≤'), ("ge", '≥'), ("ne", '≠'), ("infin", '∞'), ("minus", '−'), ("asymp", '≈'), ("equiv", '≡'), ("sum", '∑'),
    ("prod", '∏'), ("radic", '√'), ("part", '∂'), ("nabla", '∇'), ("isin", '∈'), ("notin", '∉'), ("cap", '∩'), ("cup", '∪'),
    ("forall", '∀'), ("exist", '∃'), ("empty", '∅'), ("prime", '′'), ("Prime", '″'), ("dagger", '†'), ("Dagger", '‡'),
    ("permil", '‰'), ("lsaquo", '‹'), ("rsaquo", '›'), ("sbquo", '‚'), ("bdquo", '„'), ("loz", '◊'), ("spades", '♠'),
    ("clubs", '♣'), ("hearts", '♥'), ("diams", '♦'), ("check", '✓'), ("star", '☆'), ("starf", '★'), ("cross", '✗'),
    ("curren", '¤'), ("brvbar", '¦'), ("uml", '¨'), ("ordf", 'ª'), ("ordm", 'º'), ("macr", '¯'), ("acute", '´'), ("cedil", '¸'),
    ("oline", '‾'), ("frasl", '⁄'), ("lowast", '∗'), ("sim", '∼'), ("cong", '≅'), ("sub", '⊂'), ("sup", '⊃'), ("perp", '⊥'),
    ("sdot", '⋅'), ("lceil", '⌈'), ("rceil", '⌉'), ("lfloor", '⌊'), ("rfloor", '⌋'), ("lang", '⟨'), ("rang", '⟩'),
    ("OElig", 'Œ'), ("oelig", 'œ'), ("Scaron", 'Š'), ("scaron", 'š'), ("Yuml", 'Ÿ'), ("fnof", 'ƒ'), ("circ", 'ˆ'), ("tilde", '˜'),
    ("hyphen", '\u{2010}'), ("ang", '∠'), ("there4", '∴'), ("prop", '∝'), ("int", '∫'),
];

pub fn named(name: &str) -> Option<char> {
    if let Some((_, c)) = NAMED.iter().find(|(n, _)| *n == name) { return Some(*c); }
    if let Some(i) = LATIN1.iter().position(|n| *n == name) { return char::from_u32(0xC0 + i as u32); }
    if let Some(i) = GREEK.iter().position(|n| *n == name) { return char::from_u32(0x3B1 + i as u32); }
    let nb = name.as_bytes();
    if let Some(i) = GREEK.iter().position(|n| {
        let gb = n.as_bytes();
        gb.len() == nb.len() && gb[0].to_ascii_uppercase() == nb[0] && gb[1..] == nb[1..]
    }) {
        return (i != 17).then(|| char::from_u32(0x391 + i as u32)).flatten();
    }
    None
}

/// Replaces character references (`&amp;`, `&#38;`, `&#x26;` and the common named ones).
pub fn decode(raw: &str) -> String {
    if !raw.contains('&') { return String::from(raw); }
    let mut out = String::with_capacity(raw.len());
    let mut rest = raw;
    while let Some(at) = rest.find('&') {
        out.push_str(&rest[..at]);
        rest = &rest[at..];
        let (ch, used) = reference(rest);
        match ch {
            Some(c) => { out.push(c); rest = &rest[used..]; }
            None => { out.push('&'); rest = &rest[1..]; }
        }
    }
    out.push_str(rest);
    out
}

fn reference(s: &str) -> (Option<char>, usize) {
    let b = s.as_bytes();
    if b.get(1) == Some(&b'#') {
        let (hex, start) = if matches!(b.get(2), Some(b'x' | b'X')) { (true, 3) } else { (false, 2) };
        let mut end = start;
        while end < b.len() && (if hex { b[end].is_ascii_hexdigit() } else { b[end].is_ascii_digit() }) && end - start < 8 { end += 1; }
        if end == start { return (None, 0); }
        let v = u32::from_str_radix(&s[start..end], if hex { 16 } else { 10 }).unwrap_or(0xFFFD);
        let v = match v { 0 | 0xD800..=0xDFFF => 0xFFFD, 0x80..=0x9F => windows_1252(v), v => v };
        let c = char::from_u32(v).unwrap_or('\u{FFFD}');
        let used = if b.get(end) == Some(&b';') { end + 1 } else { end };
        return (Some(c), used);
    }
    let end = b[1..].iter().position(|c| !c.is_ascii_alphanumeric()).map_or(b.len(), |p| p + 1);
    if end > 33 || end == 1 { return (None, 0); }
    let name = &s[1..end];
    let semi = b.get(end) == Some(&b';');
    match named(name) {
        Some(c) => (Some(c), if semi { end + 1 } else { end }),
        None => (None, 0),
    }
}

/// Decode one `;`-terminated character reference starting after `&` for plain-text
/// readers; returns `(bytes_written, input_bytes_consumed)`.
pub fn decode_entity_bytes(input: &[u8], out: &mut [u8; 4]) -> Option<(usize, usize)> {
    let end = input.iter().take(12).position(|&b| b == b';')?;
    let name = &input[..end];
    let ch = if let Some(num) = name.strip_prefix(b"#") {
        let (digits, radix) = match num.first() { Some(b'x' | b'X') => (&num[1..], 16), _ => (num, 10) };
        if digits.is_empty() { return None; }
        let mut v: u32 = 0;
        for &d in digits { v = v.checked_mul(radix)?.checked_add((d as char).to_digit(radix)?)?; }
        char::from_u32(v).filter(|c| !c.is_control() || matches!(*c, '\n' | '\t'))?
    } else {
        match name {
            b"nbsp" => ' ',
            b"shy" | b"zwnj" | b"zwj" | b"lrm" | b"rlm" => return Some((0, end + 1)),
            _ => named(core::str::from_utf8(name).ok()?)?,
        }
    };
    Some((ch.encode_utf8(out).len(), end + 1))
}
