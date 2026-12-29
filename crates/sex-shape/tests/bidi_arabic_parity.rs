//! Zero-dependency integration and exhaustive parity tests for `sex_shape::bidi`,
//! `sex_shape::arabic`, and `sex_shape::cells`.
//!
//! All tests live under `tests/` (never inline in `src/`) because host display gates
//! include `crates/sex-shape/src/lib.rs` via `#[path]` and assert exact test counts.
use sex_shape::bidi::{self, Class, Class::*, MAX};
use sex_shape::{arabic, cells};

#[path = "../src/bidi_classes.rs"]
mod bidi_classes;
#[path = "../src/arabic_forms.rs"]
mod arabic_forms;

const ALL: [Class; 14] = [L, R, AL, EN, ES, ET, AN, CS, NSM, BN, B, S, WS, ON];
const MAX_PAIRS: usize = 64;
const TATWEEL: u32 = 0x0640;
const ZWJ: u32 = 0x200D;

fn dir(c: Class) -> Option<Class> {
    match c {
        L => Some(L),
        R | EN | AN => Some(R),
        _ => None,
    }
}

/// Exact reference implementation of original `bidi::class`.
fn class_ref(c: char) -> Class {
    let i = bidi_classes::RUNS.partition_point(|r| r.0 <= c as u32).saturating_sub(1);
    ALL[bidi_classes::RUNS[i].1 as usize]
}

/// Exact reference implementation of original `bidi::needs_reorder`.
fn needs_reorder_ref(text: &str) -> bool {
    text.chars().any(|c| matches!(class_ref(c), R | AL) || c == '\u{200F}')
}

/// Exact reference implementation of original `bidi::is_rtl`.
fn is_rtl_ref(line: &str) -> bool {
    line.chars().map(class_ref).find(|c| matches!(c, L | R | AL)).is_some_and(|c| c != L)
}

/// Exact reference implementation of original `bidi::levels_into` on arbitrary slice length.
fn levels_ref_slice(line: &str, max_pairs: usize) -> Vec<u8> {
    let chars: Vec<char> = line.chars().collect();
    let n = chars.len();
    let mut t: Vec<Class> = chars.iter().map(|&c| class_ref(c)).collect();
    let orig = t.clone();
    let para: u8 = if is_rtl_ref(line) { 1 } else { 0 };
    let e = if para == 1 { R } else { L };
    let live = |i: usize, t: &[Class]| t[i] != BN;
    // W1
    let mut prev = e;
    for i in 0..n {
        if !live(i, &t) { continue; }
        if t[i] == NSM { t[i] = prev; }
        prev = t[i];
    }
    // W2 + W3
    let mut strong = e;
    for i in 0..n {
        match t[i] { L | R | AL => strong = t[i], EN if strong == AL => t[i] = AN, _ => {} }
    }
    for i in 0..n { if t[i] == AL { t[i] = R; } }
    // W4
    let neighbours = |i: usize, t: &[Class]| -> (Option<Class>, Option<Class>) {
        let p = (0..i).rev().find(|&j| live(j, t)).map(|j| t[j]);
        let q = (i + 1..n).find(|&j| live(j, t)).map(|j| t[j]);
        (p, q)
    };
    for i in 0..n {
        let (p, q) = neighbours(i, &t);
        match t[i] {
            ES if p == Some(EN) && q == Some(EN) => t[i] = EN,
            CS if p == Some(EN) && q == Some(EN) => t[i] = EN,
            CS if p == Some(AN) && q == Some(AN) => t[i] = AN,
            _ => {}
        }
    }
    // W5
    let mut i = 0;
    while i < n {
        if t[i] == ET || (t[i] == BN && i > 0 && t[i - 1] == ET) {
            let start = i;
            while i < n && (t[i] == ET || t[i] == BN) { i += 1; }
            let before = (0..start).rev().find(|&j| live(j, &t)).map(|j| t[j]) == Some(EN);
            let after = i < n && t[i] == EN;
            if before || after { for k in start..i { if t[k] == ET { t[k] = EN; } } }
        } else { i += 1; }
    }
    // W6 + W7
    for i in 0..n { if matches!(t[i], ES | ET | CS) { t[i] = ON; } }
    let mut strong = e;
    for i in 0..n { match t[i] { L | R => strong = t[i], EN if strong == L => t[i] = L, _ => {} } }
    // N0
    let opening = |c: char| matches!(c, '(' | '[' | '{');
    let closing_for = |c: char| match c { '(' => ')', '[' => ']', '{' => '}', _ => '\0' };
    let mut stack = [(0usize, '\0'); 63];
    let mut depth = 0;
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    for i in 0..n {
        if t[i] != ON { continue; }
        let c = chars[i];
        if opening(c) {
            if depth == stack.len() { break; }
            stack[depth] = (i, closing_for(c));
            depth += 1;
        } else if let Some(k) = (0..depth).rev().find(|&k| stack[k].1 == c) {
            if pairs.len() < max_pairs { pairs.push((stack[k].0, i)); }
            depth = k;
        }
    }
    pairs.sort_unstable();
    for &(open, close) in &pairs {
        let inside = (open + 1..close).filter_map(|j| dir(t[j]));
        let mut found = None;
        for d in inside { if d == e { found = Some(e); break; } found = Some(d); }
        let to = match found {
            Some(d) if d == e => Some(e),
            Some(d) => {
                let before = (0..open).rev().find_map(|j| dir(t[j])).unwrap_or(e);
                Some(if before == d { d } else { e })
            }
            None => None,
        };
        if let Some(d) = to {
            t[open] = d;
            t[close] = d;
            for k in [open, close] {
                let mut j = k + 1;
                while j < n && orig[j] == NSM { t[j] = d; j += 1; }
            }
        }
    }
    // N1/N2
    let neutral = |c: Class| matches!(c, B | S | WS | ON | BN);
    let mut i = 0;
    while i < n {
        if !neutral(t[i]) { i += 1; continue; }
        let start = i;
        while i < n && neutral(t[i]) { i += 1; }
        let before = if start == 0 { e } else { dir(t[start - 1]).unwrap_or(e) };
        let after = if i < n { dir(t[i]).unwrap_or(e) } else { e };
        let to = if before == after { before } else { e };
        for k in start..i { t[k] = to; }
    }
    // I1/I2
    let mut out = vec![0u8; n];
    for i in 0..n {
        out[i] = match (para, t[i]) {
            (0, R) => 1, (0, AN | EN) => 2, (0, _) => 0,
            (_, L | EN | AN) => 2, _ => 1,
        };
    }
    // L1
    let mut trailing = true;
    for i in (0..n).rev() {
        match orig[i] {
            S | B => { out[i] = para; trailing = true; }
            WS | BN if trailing => out[i] = para,
            _ => trailing = false,
        }
    }
    out
}

fn levels_ref(line: &str, out: &mut [u8]) -> Option<usize> {
    let n = line.chars().count();
    if n > MAX || n > out.len() {
        return None;
    }
    let v = levels_ref_slice(line, MAX_PAIRS);
    out[..n].copy_from_slice(&v);
    Some(n)
}

fn visual_order_ref(line: &str, order: &mut [u16]) -> Option<usize> {
    if !needs_reorder_ref(line) { return None; }
    let mut levels = [0u8; MAX];
    let n = levels_ref(line, &mut levels)?;
    if order.len() < n { return None; }
    for (i, o) in order[..n].iter_mut().enumerate() { *o = i as u16; }
    let high = levels[..n].iter().copied().max().unwrap_or(0);
    let low_odd = levels[..n].iter().copied().filter(|l| l % 2 == 1).min().unwrap_or(high + 1);
    let mut level = high;
    while level >= low_odd && level > 0 {
        let mut i = 0;
        while i < n {
            if levels[order[i] as usize] >= level {
                let start = i;
                while i < n && levels[order[i] as usize] >= level { i += 1; }
                order[start..i].reverse();
            } else { i += 1; }
        }
        level -= 1;
    }
    Some(n)
}

fn levels_core_arbitrary(line: &str, max_pairs: usize) -> Vec<u8> {
    let n = line.chars().count();
    if n == 0 {
        return Vec::new();
    }
    let mut t = vec![ON; n];
    let mut orig = vec![ON; n];
    let mut pair_close = vec![0u16; n];
    let mut pref = vec![(0u16, 0u16); n + 1];
    let mut out = vec![0u8; n];
    let got = bidi::resolve_levels_with_scratch(
        line,
        &mut t,
        &mut orig,
        &mut pair_close,
        &mut pref,
        max_pairs,
        &mut out,
    )
    .expect("scratch sized to n");
    assert_eq!(got, n);
    out
}

fn assert_full_parity(line: &str) {
    assert_eq!(bidi::needs_reorder(line), needs_reorder_ref(line), "needs_reorder mismatch: {line:?}");
    assert_eq!(bidi::is_rtl(line), is_rtl_ref(line), "is_rtl mismatch: {line:?}");
    let mut got_l = [0xAAu8; MAX];
    let mut want_l = [0xAAu8; MAX];
    let gn = bidi::levels_into(line, &mut got_l);
    let wn = levels_ref(line, &mut want_l);
    assert_eq!(gn, wn, "levels_into len mismatch: {line:?}");
    if let Some(n) = gn {
        assert_eq!(&got_l[..n], &want_l[..n], "levels_into values mismatch: {line:?}");
    }
    let mut got_o = [0xFFFFu16; MAX];
    let mut want_o = [0xFFFFu16; MAX];
    let go = bidi::visual_order_into(line, &mut got_o);
    let wo = visual_order_ref(line, &mut want_o);
    assert_eq!(go, wo, "visual_order_into len mismatch: {line:?}");
    if let Some(n) = go {
        assert_eq!(&got_o[..n], &want_o[..n], "visual_order_into values mismatch: {line:?}");
    }
}

fn forms_ref(c: u32) -> Option<(u16, u16, u16, u16)> {
    if !(0x0600..=0x06FF).contains(&c) {
        return None;
    }
    arabic_forms::FORMS
        .binary_search_by_key(&(c as u16), |f| f.0)
        .ok()
        .map(|i| {
            let f = arabic_forms::FORMS[i];
            (f.1, f.2, f.3, f.4)
        })
}

fn transparent_ref(c: u32) -> bool {
    matches!(
        c,
        0x0610..=0x061A
            | 0x064B..=0x065F
            | 0x0670
            | 0x06D6..=0x06DC
            | 0x06DF..=0x06E4
            | 0x06E7
            | 0x06E8
            | 0x06EA..=0x06ED
    )
}

fn joins_forward_ref(c: u32) -> bool {
    c == TATWEEL || c == ZWJ || forms_ref(c).is_some_and(|f| f.2 != 0)
}

fn joins_back_ref(c: u32) -> bool {
    c == TATWEEL || c == ZWJ || forms_ref(c).is_some_and(|f| f.1 != 0)
}

fn form_ref(before: u32, c: u32, after: u32) -> u32 {
    let Some((iso, fin, ini, med)) = forms_ref(c) else { return c };
    let back = joins_forward_ref(before) && fin != 0;
    let fwd = joins_back_ref(after) && ini != 0;
    let pick = match (back, fwd) {
        (true, true) if med != 0 => med,
        (true, _) => fin,
        (false, true) => ini,
        _ => iso,
    };
    if pick != 0 { pick as u32 } else { c }
}

fn decode_ref(text: &[u8], at: usize) -> Option<(u32, usize)> {
    let n = match *text.get(at)? {
        0..=0x7F => 1,
        0xC2..=0xDF => 2,
        0xE0..=0xEF => 3,
        0xF0..=0xF4 => 4,
        _ => return None,
    };
    let s = core::str::from_utf8(text.get(at..at + n)?).ok()?;
    Some((s.chars().next()? as u32, at + n))
}

fn form_at_ref(text: &[u8], at: usize) -> Option<u32> {
    let (c, end) = decode_ref(text, at)?;
    if forms_ref(c).is_none() { return Some(c); }
    let mut after = 0;
    let mut i = end;
    while let Some((n, e)) = decode_ref(text, i) {
        if n == 10 { break; }
        if !transparent_ref(n) { after = n; break; }
        i = e;
    }
    let mut before = 0;
    let mut j = at;
    while j > 0 {
        let mut k = j - 1;
        while k > 0 && text[k] & 0xC0 == 0x80 { k -= 1; }
        let Some((p, _)) = decode_ref(text, k) else { break };
        if p == 10 { break; }
        if !transparent_ref(p) { before = p; break; }
        j = k;
    }
    Some(form_ref(before, c, after))
}

fn visual(line: &str) -> String {
    let chars: Vec<char> = line.chars().collect();
    let mut order = [0u16; bidi::MAX];
    match bidi::visual_order_into(line, &mut order) {
        Some(n) => order[..n].iter().map(|&i| chars[i as usize]).collect(),
        None => line.into(),
    }
}

#[test]
fn exhaustive_all_unicode_scalars_class_needs_reorder_is_rtl() {
    let mut buf = [0u8; 4];
    let mut count = 0u32;
    for u in 0u32..=0x10_FFFF {
        let Some(c) = char::from_u32(u) else { continue };
        assert_eq!(bidi::class(c), class_ref(c), "class mismatch at U+{u:04X}");
        let s = c.encode_utf8(&mut buf);
        assert_eq!(bidi::needs_reorder(s), needs_reorder_ref(s), "needs_reorder mismatch at U+{u:04X}");
        assert_eq!(bidi::is_rtl(s), is_rtl_ref(s), "is_rtl mismatch at U+{u:04X}");
        count += 1;
    }
    assert_eq!(count, 1_112_064);
}

#[test]
fn swar_boundary_lengths_and_positions() {
    for len in 0..=96 {
        let pure: String = (0..len).map(|i| (b' ' + (i as u8 % 95)) as char).collect();
        assert_full_parity(&pure);
        for ch in ['é', 'Ω', 'Ж', '日', '—', '😀', '\u{2329}', '\u{3008}', '\u{232A}', '\u{3009}'] {
            let mut s = pure.clone();
            s.push(ch);
            s.push_str("abc123");
            assert_full_parity(&s);
        }
        for rtl in ['ש', 'ب', '\u{200F}', '\u{FB50}', '\u{1EE00}'] {
            let mut s = pure.clone();
            s.push(rtl);
            assert_full_parity(&s);
        }
    }
    for len in [0, 1, 7, 8, 9, 31, 32, 33, 64, 255, 256, 257, 4096] {
        let s: String = "a".repeat(len);
        assert_full_parity(&s);
    }
}

#[test]
fn parity_mixed_rtl_numbers_isolates_and_brackets() {
    let cases = [
        "",
        "plain English (1)",
        "123",
        "٠١٢",
        "abc שלום def",
        "שלום world",
        "שלום 123 עולם",
        "ספר SexOS חדש",
        "hello, שלום!",
        "שלום, hello!",
        "مرحبا بالعالم",
        "العربية 2024 نص",
        "قیمت ۱۲۳ تومان",
        "price: 12.50 שקל",
        "שקל 12.50",
        "a (b) ג (ד) e",
        "גרסה 1.2.3 של SexOS",
        "תאריך 13/11/2026",
        "email: a@b.c בדיקה",
        "  שלום  ",
        "x - y = 5% מ",
        "ש 5% ב",
        "ملف test.txt جديد",
        "١٢٣ عربي",
        "Hebrew: עברית, Arabic: عربي.",
        "עברית\tטאב",
        "a\u{200F}b",
        "1 + 2 = ש",
        "a (a א) (א)",
        "a (א a) (א)",
        "א (א a) (a)",
        "א (a א) (a)",
        "a ((א))",
        "a ((\u{0301}א))",
        "a (\u{0301}(א))",
        "a (א)\u{0301}(א)",
        "א (a)\u{05B0}(a)",
        "a [א (b] א)",
        "א { [ (a) ] } b",
        "a () (א) () [ב] {}",
        "a \u{2329}א\u{232A} b",
        "a \u{3008}א\u{3009} b",
        "a \u{2329}א\u{3009} b",
        "א \u{3008}a\u{232A} ב",
        "א (\u{2329}a\u{3009}) [b] \u{3008}ג\u{232A}",
        "a \u{2067}שלום\u{2069} b",
        "\u{202B}שלום \u{202A}abc\u{202C} 123\u{202C}",
        "\u{2068}1\u{2066}.\u{2069}2\u{2069} א",
        "عربي \u{200B}\u{00AD} 1\u{200B}.\u{200B}2 + \u{200B}3%\u{200B}4",
        "א 1\u{200B}+\u{200B}2 1\u{200B},\u{200B}2 ١\u{200B},\u{200B}٢",
        "א #\u{200B}$\u{200B}%\u{200B}1 2\u{200B}%\u{200B}$",
        "א 1\u{200B}++\u{200B}2 1\u{200B},,\u{200B}2 ١\u{200B}.\u{200B}2",
    ];
    for s in cases {
        assert_full_parity(s);
    }
    let mut small_g = [0u8; 4];
    let mut small_w = [0u8; 4];
    assert_eq!(bidi::levels_into("שלום world", &mut small_g), levels_ref("שלום world", &mut small_w));
    assert_eq!(bidi::levels_into("abcd", &mut small_g), levels_ref("abcd", &mut small_w));
    assert_eq!(bidi::levels_into("abcde", &mut small_g), levels_ref("abcde", &mut small_w));
    let mut empty = [];
    assert_eq!(bidi::levels_into("", &mut empty), levels_ref("", &mut empty));
    assert_eq!(bidi::levels_into("a", &mut empty), levels_ref("a", &mut empty));
}

#[test]
fn parity_adversarial_nested_brackets_63_plus_and_mismatched() {
    let mut d63 = String::from("a ");
    for i in 0..63 { d63.push(['(', '[', '{'][i % 3]); }
    d63.push_str("א 1");
    for i in (0..63).rev() { d63.push([')', ']', '}'][i % 3]); }
    assert!(d63.chars().count() <= MAX);
    assert_full_parity(&d63);

    let mut d64 = String::from("a (א) ");
    for _ in 0..64 { d64.push('('); }
    d64.push('ב');
    for _ in 0..64 { d64.push(')'); }
    assert!(d64.chars().count() <= MAX);
    assert_full_parity(&d64);

    let mut flat70 = String::from("a ש ");
    for _ in 0..70 { flat70.push_str("(ש)"); }
    assert!(flat70.chars().count() <= MAX);
    assert_full_parity(&flat70);

    let mut mismatch = String::from("א ");
    for i in 0..60 { mismatch.push(['(', '[', '{'][i % 3]); }
    mismatch.push_str("a ) ] } ) ] } ב ( [ ) { ] }");
    assert!(mismatch.chars().count() <= MAX);
    assert_full_parity(&mismatch);
}

#[test]
fn parity_adversarial_bn_runs_256_and_4096() {
    let mut bn256 = String::from("א 1");
    for _ in 0..124 { bn256.push('\u{200B}'); }
    bn256.push('.');
    for _ in 0..124 { bn256.push('\u{00AD}'); }
    bn256.push_str("2 ב");
    assert!(bn256.chars().count() <= MAX);
    assert_full_parity(&bn256);

    let mut bn4096 = String::from("عربي 1");
    for _ in 0..1020 { bn4096.push('\u{200B}'); }
    bn4096.push('+');
    for _ in 0..1020 { bn4096.push('\u{00AD}'); }
    bn4096.push_str("2 ١");
    for _ in 0..1020 { bn4096.push('\u{2066}'); }
    bn4096.push(',');
    for _ in 0..1020 { bn4096.push('\x01'); }
    bn4096.push_str("٢ $");
    let mut out = [0u8; MAX];
    assert_eq!(bidi::levels_into(&bn4096, &mut out), None);
    assert!(bidi::needs_reorder(&bn4096));

    assert_eq!(
        levels_core_arbitrary(&bn4096, 2048),
        levels_ref_slice(&bn4096, 2048),
        "4096-char BN run parity mismatch"
    );

    let mut br2000 = String::from("a ש ");
    for block in 0..17 {
        for k in 0..60 { br2000.push(['(', '[', '{'][(block + k) % 3]); }
        br2000.push_str(if block % 2 == 0 { "א\u{05B0}1.2" } else { "a\u{0301}ب" });
        for k in (0..60).rev() { br2000.push([')', ']', '}'][(block + k) % 3]); }
        br2000.push('\u{0301}');
    }
    assert!(br2000.chars().count() > 2000);
    assert_eq!(
        levels_core_arbitrary(&br2000, 2048),
        levels_ref_slice(&br2000, 2048),
        "2000-char nested bracket parity mismatch"
    );
}

#[test]
fn parity_deterministic_fuzz_2000_cases() {
    const ALPHABET: &[char] = &[
        'a', 'Z', ' ', '\t', '0', '9', '+', '-', ',', '.', '$', '%', '(', ')', '[', ']', '{', '}',
        'א', 'ש', 'ب', 'س', '١', '٢', '\u{0301}', '\u{05B0}', '\u{200B}', '\u{00AD}', '\u{200F}',
        '\u{2066}', '\u{2067}', '\u{2069}', '\u{2329}', '\u{3008}', '\u{232A}', '\u{3009}', '日',
    ];
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next = || -> usize {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state as usize
    };
    for case in 0..2000 {
        let len = if case < 200 { case } else { next() % (MAX + 16) };
        let mut s = String::with_capacity(len * 2);
        for _ in 0..len {
            s.push(ALPHABET[next() % ALPHABET.len()]);
        }
        assert_full_parity(&s);
    }
}

#[test]
fn arabic_forms_lut_exhaustive_all_unicode_scalars() {
    let mut checked = 0u32;
    let mut mapped = 0u32;
    for u in 0u32..=0x10_FFFF {
        assert_eq!(arabic::transparent(u), transparent_ref(u), "transparent mismatch at U+{u:04X}");
        let iso = arabic::form(0, u, 0);
        let fin = arabic::form(TATWEEL, u, 0);
        let ini = arabic::form(0, u, TATWEEL);
        let med = arabic::form(TATWEEL, u, TATWEEL);
        assert_eq!(iso, form_ref(0, u, 0), "iso mismatch at U+{u:04X}");
        assert_eq!(fin, form_ref(TATWEEL, u, 0), "fin mismatch at U+{u:04X}");
        assert_eq!(ini, form_ref(0, u, TATWEEL), "ini mismatch at U+{u:04X}");
        assert_eq!(med, form_ref(TATWEEL, u, TATWEEL), "med mismatch at U+{u:04X}");
        if iso != u {
            mapped += 1;
        }
        checked += 1;
    }
    assert_eq!(checked, 0x11_0000);
    assert_eq!(mapped as usize, arabic_forms::FORMS.len());
}

#[test]
fn arabic_decode_exhaustive_1_and_2_byte_plus_3_4_byte() {
    for b0 in 0u8..=255 {
        let buf = [b0];
        assert_eq!(arabic::form_at(&buf, 0), form_at_ref(&buf, 0), "1-byte mismatch 0x{b0:02X}");
        for b1 in 0u8..=255 {
            let buf2 = [b0, b1];
            assert_eq!(
                arabic::form_at(&buf2, 0),
                form_at_ref(&buf2, 0),
                "2-byte mismatch 0x{b0:02X} 0x{b1:02X}"
            );
        }
    }
    for sample in ["€", "日", "😀", "\u{200D}", "ب", "بب", "a", ""].iter() {
        let bytes = sample.as_bytes();
        assert_eq!(arabic::form_at(bytes, 0), form_at_ref(bytes, 0));
    }
    for bad in [&[0xE0, 0x80, 0x80][..], &[0xED, 0xA0, 0x80], &[0xF4, 0x90, 0x80, 0x80], &[0xE2, 0x80]] {
        assert_eq!(arabic::form_at(bad, 0), form_at_ref(bad, 0));
    }
}

#[test]
fn arabic_joining_contexts_and_tatweel_zwj() {
    let word = "سلام";
    let got: Vec<u32> = word
        .char_indices()
        .map(|(i, _)| arabic::form_at(word.as_bytes(), i).unwrap())
        .collect();
    assert_eq!(got, vec![0xFEB3, 0xFEE0, 0xFE8E, 0xFEE1]);
    let marked = "بِب";
    assert_eq!(arabic::form_at(marked.as_bytes(), 0), Some(0xFE91));
    assert_eq!(arabic::form_at(marked.as_bytes(), 4), Some(0xFE90));
    assert_eq!(arabic::form(TATWEEL, 0x0628, TATWEEL), 0xFE92);
    assert_eq!(arabic::form(ZWJ, 0x0628, 0), 0xFE90);
    assert_eq!(arabic::form(0, 0x0628, ZWJ), 0xFE91);
    assert_eq!(arabic::form_at("ب\nب".as_bytes(), 0), Some(0xFE8F));
}

#[test]
fn public_bidi_reorder_and_levels() {
    assert!(!bidi::needs_reorder(""));
    assert!(!bidi::needs_reorder("plain English (1) + 2 = 3; [ok] {yes}"));
    assert!(!bidi::needs_reorder(&"a".repeat(4096)));
    assert!(!bidi::needs_reorder("café Ω Ж 日本語 — arrow → 😀"));
    assert!(bidi::needs_reorder("hello שלום"));
    assert!(bidi::needs_reorder(&format!("{}ب", "x".repeat(4095))));
    assert!(bidi::needs_reorder("a\u{200F}b"));

    assert_eq!(visual("abc שלום def"), "abc םולש def");
    assert_eq!(visual("שלום world"), "world םולש");
    assert_eq!(visual("שלום 123 עולם"), "םלוע 123 םולש");
    assert_eq!(visual("ספר SexOS חדש"), "שדח SexOS רפס");
    assert!(bidi::is_rtl("שלום world"));
    assert!(!bidi::is_rtl("hello שלום"));

    let mut out = [0xFFu8; bidi::MAX];
    assert_eq!(bidi::levels_into("plain ASCII 123 (test)", &mut out), Some(22));
    assert!(out[..22].iter().all(|&l| l == 0));
    let ascii256 = "z".repeat(bidi::MAX);
    assert_eq!(bidi::levels_into(&ascii256, &mut out), Some(bidi::MAX));
    assert!(out.iter().all(|&l| l == 0));
    let ascii257 = "z".repeat(bidi::MAX + 1);
    assert_eq!(bidi::levels_into(&ascii257, &mut out), None);
}

#[test]
fn public_bidi_adversarial_brackets_and_bn() {
    let mut d63 = String::from("a ");
    for i in 0..63 {
        d63.push(['(', '[', '{'][i % 3]);
    }
    d63.push_str("שלום");
    for i in (0..63).rev() {
        d63.push([')', ']', '}'][i % 3]);
    }
    let mut out = [0u8; bidi::MAX];
    let n = bidi::levels_into(&d63, &mut out).expect("63-deep fits in MAX");
    assert_eq!(n, d63.chars().count());

    let mut d64 = String::from("a ");
    for _ in 0..64 {
        d64.push('(');
    }
    d64.push('ש');
    for _ in 0..64 {
        d64.push(')');
    }
    let n64 = bidi::levels_into(&d64, &mut out).expect("64-deep fits in MAX");
    assert_eq!(n64, d64.chars().count());

    let angle = "a \u{2329}א\u{3009} \u{3008}ב\u{232A} b";
    assert_eq!(bidi::levels_into(angle, &mut out), Some(angle.chars().count()));

    let mut bn = String::from("א 1");
    for _ in 0..124 {
        bn.push('\u{200B}');
    }
    bn.push('.');
    for _ in 0..124 {
        bn.push('\u{00AD}');
    }
    bn.push_str("2 ב");
    let n_bn = bidi::levels_into(&bn, &mut out).expect("bn run fits in MAX");
    assert_eq!(out[2], 2);
    assert_eq!(out[127], 2);
    assert_eq!(out[252], 2);
    assert_eq!(n_bn, bn.chars().count());

    let bn4096 = format!("א 1{}.{}2 ב", "\u{200B}".repeat(2048), "\u{00AD}".repeat(2048));
    assert_eq!(bidi::levels_into(&bn4096, &mut out), None);
    assert!(bidi::needs_reorder(&bn4096));
}

#[test]
fn public_arabic_and_cells_integration() {
    let word = "سلام";
    let got: Vec<u32> = word
        .char_indices()
        .map(|(i, _)| arabic::form_at(word.as_bytes(), i).unwrap())
        .collect();
    assert_eq!(got, vec![0xFEB3, 0xFEE0, 0xFE8E, 0xFEE1]);
    assert_eq!(cells::shown(word.as_bytes(), 0, 0x0633), 0xFEB3);
    assert_eq!(cells::shown(b"hello", 0, b'h' as u32), b'h' as u32);
    assert!(arabic::transparent(0x0650));
    assert!(!arabic::transparent('a' as u32));

    let text = "ab שלום\nעולם x";
    let mut cell_offsets: Vec<u16> = text.char_indices().map(|(i, _)| i as u16).collect();
    let count = cell_offsets.len();
    cells::reorder_lines(text.as_bytes(), &mut cell_offsets, &[0, 8], count);
    let shown: String = cell_offsets
        .iter()
        .map(|&b| text[b as usize..].chars().next().unwrap())
        .collect();
    assert_eq!(shown, "ab םולש\nx םלוע");
}
