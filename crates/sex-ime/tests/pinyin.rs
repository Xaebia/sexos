use sex_ime::{syllables, Input, Outcome, Pinyin};

fn typed(p: &mut Pinyin, letters: &str) { for c in letters.bytes() { assert_eq!(p.key(Input::Letter(c)), Outcome::Changed); } }

#[test]
fn syllables_split_the_way_people_type() {
    let split = |s: &str| { let mut e = [0; 48]; let n = syllables::split(s, &mut e); e[..n].to_vec() };
    assert_eq!(split("nihao"), vec![2, 5]);
    assert_eq!(split("zhongguo"), vec![5, 8]);
    assert_eq!(split("xian"), vec![4]);
    assert_eq!(split("woaini"), vec![2, 4, 6]);
    assert_eq!(split("zh"), vec![2]);
}

#[test]
fn nihao_space_commits_nihao() {
    let mut p = Pinyin::new();
    typed(&mut p, "nihao");
    assert_eq!(p.preedit(), "nihao");
    assert_eq!(p.candidates().next(), Some("你好"));
    assert_eq!(p.key(Input::Space), Outcome::Commit);
    assert_eq!(p.committed(), "你好");
    assert!(!p.active());
    // Keys with nothing composed are the program's.
    assert_eq!(p.key(Input::Space), Outcome::Pass);
    assert_eq!(p.key(Input::Digit(1)), Outcome::Pass);
}

#[test]
fn longer_strings_commit_word_by_word_and_digits_choose() {
    let mut p = Pinyin::new();
    typed(&mut p, "zhongguoren");
    assert_eq!(p.key(Input::Space), Outcome::Commit);
    assert_eq!(p.committed(), "中国");
    assert_eq!(p.preedit(), "ren");
    assert_eq!(p.candidates().next(), Some("人"));
    assert_eq!(p.key(Input::Space), Outcome::Commit);
    assert_eq!(p.committed(), "人");
    typed(&mut p, "ma");
    let second = p.candidates().nth(1).unwrap();
    assert_eq!(p.key(Input::Digit(2)), Outcome::Commit);
    assert_eq!(p.committed(), second);
}

#[test]
fn enter_escape_backspace_and_pages() {
    let mut p = Pinyin::new();
    typed(&mut p, "shi");
    let first: Vec<_> = p.candidates().collect();
    assert_eq!(first.len(), 9);
    assert_eq!(p.key(Input::NextPage), Outcome::Changed);
    assert_eq!(p.page(), 1);
    assert_ne!(p.candidates().next(), Some(first[0]));
    p.key(Input::PrevPage);
    assert_eq!(p.candidates().next(), Some(first[0]));
    p.key(Input::Backspace);
    assert_eq!(p.preedit(), "sh");
    assert_eq!(p.key(Input::Enter), Outcome::Commit);
    assert_eq!(p.committed(), "sh");
    typed(&mut p, "abc");
    p.key(Input::Escape);
    assert!(!p.active());
}

#[test]
fn syllables_split_handles_multibyte_utf8_and_bounds() {
    let mut e = [0usize; 48];
    // Must not panic on non-ASCII / multibyte UTF-8 byte offsets.
    assert_eq!(syllables::split("é", &mut e), 1);
    assert_eq!(syllables::split("你好", &mut e), 1);
    let n = syllables::split("nihao你好", &mut e);
    assert_eq!(&e[..n], &["nihao你好".len()]);
    assert_eq!(syllables::split("", &mut e), 0);
    assert_eq!(syllables::split("nihao", &mut []), 0);
    assert_eq!(syllables::split(&"a".repeat(sex_ime::PREEDIT_MAX + 1), &mut e), 0);
}

#[test]
fn hostile_inputs_and_caps_never_panic() {
    let mut p = Pinyin::new();
    for b in 0u8..=255 {
        let _ = p.key(Input::Letter(b));
        let _ = p.key(Input::Digit(b));
    }
    for _ in 0..100 {
        let _ = p.key(Input::NextPage);
        let _ = p.key(Input::PrevPage);
        let _ = p.key(Input::Backspace);
    }
    assert!(!p.active());

    // Hangul and Telex hostile byte sweeps + overflow commit.
    let mut h = sex_ime::hangul::Hangul::new();
    for b in 0u8..=255 {
        let _ = h.letter(b, b & 1 == 1);
        if b % 17 == 0 { let _ = h.backspace(); }
        if b % 31 == 0 { let _ = h.other(); }
    }
    let mut t = sex_ime::telex::Telex::new();
    for b in 0u8..=255 {
        let _ = t.letter(b);
    }
    for _ in 0..40 { let _ = t.letter(b'a'); }
    let _ = t.other();
    assert!(!t.active());
}

#[test]
fn next_page_does_not_advance_past_exact_page_boundary() {
    // Find a real syllable with an exact non-zero multiple of PAGE candidates if present.
    let mut p = Pinyin::new();
    for c1 in b'a'..=b'z' {
        for c2 in b'a'..=b'z' {
            let key = [c1, c2];
            let s = core::str::from_utf8(&key).unwrap();
            if let Some(words) = sex_ime::lookup(s) {
                let total = words.split(' ').filter(|w| !w.is_empty()).count();
                if total == sex_ime::PAGE {
                    p.key(Input::Escape);
                    typed(&mut p, s);
                    assert_eq!(p.candidates().count(), sex_ime::PAGE);
                    p.key(Input::NextPage);
                    assert_eq!(p.page(), 0, "must not advance to empty page for {s}");
                    return;
                }
            }
        }
    }
}
