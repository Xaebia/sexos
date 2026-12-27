// SPDX-License-Identifier: GPL-3.0-only
use sex_ime::{japanese::hiragana_to_katakana, Input, Japanese, Outcome};

fn type_letters(ime: &mut Japanese, letters: &str) {
    for b in letters.bytes() {
        assert_eq!(ime.key(Input::Letter(b)), Outcome::Changed);
    }
}

#[test]
fn nihongo_space_commits_japanese_kanji() {
    let mut ime = Japanese::new();
    type_letters(&mut ime, "nihongo");
    assert_eq!(ime.hiragana(), "にほんご");
    assert_eq!(ime.preedit(), "にほんご");
    let ul = ime.preedit_underline();
    assert_eq!(ul.text, "にほんご");
    assert_eq!((ul.underline_start, ul.underline_end), (0, "にほんご".len()));

    let popup = ime.candidate_popup();
    assert_eq!(popup.get(0), Some("日本語"));
    assert_eq!(popup.get(1), Some("にほんご"));
    assert_eq!(popup.get(2), Some("ニホンゴ"));

    assert_eq!(ime.key(Input::Space), Outcome::Commit);
    assert_eq!(ime.committed(), "日本語");
    assert!(!ime.active());
}

#[test]
fn watashi_space_commits_watashi_kanji_and_digit_selects_katakana() {
    let mut ime = Japanese::new();
    type_letters(&mut ime, "watashi");
    assert_eq!(ime.hiragana(), "わたし");
    let popup = ime.candidate_popup();
    assert_eq!(popup.get(0), Some("私"));
    assert_eq!(popup.get(1), Some("わたし"));
    assert_eq!(popup.get(2), Some("ワタシ"));
    assert_eq!(popup.get(3), Some("渡し"));

    assert_eq!(ime.key(Input::Space), Outcome::Commit);
    assert_eq!(ime.committed(), "私");
    assert!(!ime.active());

    // Digit 3 selects Katakana candidate directly.
    type_letters(&mut ime, "watashi");
    assert_eq!(ime.key(Input::Digit(3)), Outcome::Commit);
    assert_eq!(ime.committed(), "ワタシ");
}

#[test]
fn double_consonant_small_tsu_katakana_mode_enter_backspace_escape() {
    let mut ime = Japanese::new();
    type_letters(&mut ime, "kitte");
    assert_eq!(ime.hiragana(), "きって");
    assert_eq!(ime.key(Input::Enter), Outcome::Commit);
    assert_eq!(ime.committed(), "きって");

    // Katakana conversion helper + mode
    let mut kbuf = [0u8; 64];
    assert_eq!(hiragana_to_katakana("にほんご", &mut kbuf), "ニホンゴ");

    ime.set_katakana_mode(true);
    type_letters(&mut ime, "tokyo");
    assert_eq!(ime.preedit(), "トキョ");
    // Backspace deletes last kana ('ョ'), then 'キ'
    assert_eq!(ime.key(Input::Backspace), Outcome::Changed);
    assert_eq!(ime.preedit(), "トキ");
    assert_eq!(ime.key(Input::Backspace), Outcome::Changed);
    assert_eq!(ime.preedit(), "ト");
    assert_eq!(ime.key(Input::Escape), Outcome::Changed);
    assert!(!ime.active());
}

#[test]
fn japanese_dictionary_is_strictly_byte_sorted() {
    let text = include_str!("../data/japanese.txt");
    assert!(sex_ime::japanese::lookup("#").is_none());
    let mut prev: Option<&str> = None;
    for line in text.lines().filter(|l| !l.is_empty() && !l.starts_with('#')) {
        let key = line.split_once(' ').map_or(line, |(k, _)| k);
        if let Some(p) = prev {
            assert!(p.as_bytes() < key.as_bytes(), "japanese.txt out of order: {p:?} >= {key:?}");
        }
        assert!(sex_ime::japanese::lookup(key).is_some(), "lookup failed for {key:?}");
        prev = Some(key);
    }
}

#[test]
fn long_hiragana_enter_snaps_commit_to_utf8_char_boundary() {
    let mut ime = Japanese::new();
    // 25 'a' -> 25 hiragana 'あ' (75 bytes > COMMIT_MAX = 64).
    type_letters(&mut ime, &"a".repeat(25));
    assert_eq!(ime.hiragana().chars().count(), 25);
    assert_eq!(ime.key(Input::Enter), Outcome::Commit);
    let committed = ime.committed();
    assert!(!committed.is_empty(), "committed must never collapse to empty");
    assert_eq!(committed.chars().count(), 21);
    assert_eq!(committed.len(), 63);
    assert!(committed.chars().all(|c| c == 'あ'));
}
