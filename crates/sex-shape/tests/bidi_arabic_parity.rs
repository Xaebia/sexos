//! Zero-dependency integration tests for `sex_shape::bidi`, `sex_shape::arabic`,
//! and `sex_shape::cells` parity across ASCII SWAR boundaries, adversarial BN runs,
//! BD16 nested/mismatched/canonical brackets, and Arabic joining forms.
use sex_shape::{arabic, bidi, cells};

fn visual(line: &str) -> String {
    let chars: Vec<char> = line.chars().collect();
    let mut order = [0u16; bidi::MAX];
    match bidi::visual_order_into(line, &mut order) {
        Some(n) => order[..n].iter().map(|&i| chars[i as usize]).collect(),
        None => line.into(),
    }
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

    // Pure-ASCII levels_into fast path returns all-zero levels up to MAX and None above MAX.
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
    // 63-deep nested brackets with RTL payload.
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

    // 64-deep exceeds BD16 stack limit cleanly without panic.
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

    // Canonical angle brackets U+2329/U+3008 & U+232A/U+3009 stay well-defined.
    let angle = "a \u{2329}א\u{3009} \u{3008}ב\u{232A} b";
    assert_eq!(bidi::levels_into(angle, &mut out), Some(angle.chars().count()));

    // 256-char BN run between EN/CS/EN resolves separator to EN -> level 2 in RTL para.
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
    assert_eq!(out[2], 2); // '1'
    assert_eq!(out[127], 2); // '.' joined to EN across 124 BNs each side
    assert_eq!(out[252], 2); // '2'
    assert_eq!(n_bn, bn.chars().count());

    // 4,096-char BN run returns None from MAX-bounded levels_into cleanly.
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
