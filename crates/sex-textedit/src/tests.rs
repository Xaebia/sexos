// SPDX-License-Identifier: GPL-3.0-only
extern crate std;
use super::*;
use crate::find::{self, Options};
use crate::highlight::{line, Highlighter, Kind, Lang, Span, State};
use alloc::vec::Vec;

fn doc(s: &str) -> Doc { Doc::new(s.as_bytes().to_vec()) }
fn text(d: &Doc) -> &str { core::str::from_utf8(d.text()).unwrap() }
fn typed(d: &mut Doc, s: &str) { for c in s.chars() { let mut b = [0; 4]; if c == '\n' { d.newline() } else { d.insert(c.encode_utf8(&mut b).as_bytes()) } } }

#[test]
fn typing_merges_into_word_sized_undo_steps() {
    let mut d = doc("");
    typed(&mut d, "hello world again");
    assert_eq!(text(&d), "hello world again");
    // "hello ", "world ", "again": three steps.
    assert!(d.undo());
    assert_eq!(text(&d), "hello world ");
    assert!(d.undo());
    assert_eq!(text(&d), "hello ");
    assert!(d.undo());
    assert_eq!(text(&d), "");
    assert!(!d.undo());
    assert!(d.redo() && d.redo());
    assert_eq!(text(&d), "hello world ");
}

#[test]
fn the_gate_sequence_edit_undo_five_redo_two() {
    // What the Jot gate does: five separate edits, undo all five, redo two.
    let mut d = doc("base\n");
    d.move_to(Motion::End_, false);
    for w in ["one ", "two ", "three ", "four ", "five "] { typed(&mut d, w); d.seal(); }
    assert_eq!(text(&d), "base\none two three four five ");
    for _ in 0..5 { assert!(d.undo()); }
    assert_eq!(text(&d), "base\n");
    assert!(!d.modified());
    d.redo(); d.redo();
    assert_eq!(text(&d), "base\none two ");
    assert!(d.modified());
}

#[test]
fn backspace_and_delete_merge_and_restore_the_cursor() {
    let mut d = doc("abcdef");
    d.move_to(Motion::End_, false);
    for _ in 0..3 { d.backspace(); }
    assert_eq!(text(&d), "abc");
    d.undo();
    assert_eq!((text(&d), d.cursor), ("abcdef", 6));
    d.move_to(Motion::Start, false);
    d.delete(); d.delete();
    assert_eq!((text(&d), d.cursor), ("cdef", 0));
    d.undo();
    assert_eq!(text(&d), "abcdef");
}

#[test]
fn undo_tree_keeps_the_branch_a_new_edit_would_lose() {
    let mut d = doc("");
    typed(&mut d, "first ");
    d.undo();
    typed(&mut d, "second ");
    assert_eq!(text(&d), "second ");
    d.undo();
    assert_eq!(text(&d), "");
    // Redo follows the newest branch; switching reaches the older one.
    assert!(d.switch_branch());
    d.redo();
    assert_eq!(text(&d), "first ");
}

#[test]
fn saved_point_survives_undo_and_redo() {
    let mut d = doc("x");
    d.move_to(Motion::End_, false);
    typed(&mut d, "y ");
    d.mark_saved();
    assert!(!d.modified());
    d.undo();
    assert!(d.modified());
    d.redo();
    assert!(!d.modified());
}

#[test]
fn selection_typing_cut_and_movement() {
    let mut d = doc("hello world");
    d.move_to(Motion::WordRight, false);
    assert_eq!(d.cursor, 5);
    d.move_to(Motion::WordRight, true);
    assert_eq!(d.selected(), b" world");
    d.insert(b"!");
    assert_eq!(text(&d), "hello!");
    d.select_all();
    assert_eq!(d.cut(), b"hello!");
    assert_eq!(text(&d), "");
    d.undo();
    assert_eq!(text(&d), "hello!");
}

#[test]
fn up_and_down_keep_the_column_across_short_lines() {
    let mut d = doc("long line here\nab\nanother long one");
    d.move_to(Motion::To(10), false);
    d.move_to(Motion::Down, false);
    assert_eq!(d.cursor, 17); // end of "ab"
    d.move_to(Motion::Down, false);
    assert_eq!(d.column(d.cursor), 10);
    d.move_to(Motion::Up, false);
    d.move_to(Motion::Up, false);
    assert_eq!(d.cursor, 10);
}

#[test]
fn home_toggles_indent_and_newline_keeps_it() {
    let mut d = doc("    code");
    d.move_to(Motion::End_, false);
    d.move_to(Motion::Home, false);
    assert_eq!(d.cursor, 4);
    d.move_to(Motion::Home, false);
    assert_eq!(d.cursor, 0);
    d.move_to(Motion::End_, false);
    d.newline();
    typed(&mut d, "more");
    assert_eq!(text(&d), "    code\n    more");
}

#[test]
fn utf8_moves_by_characters() {
    let mut d = doc("aé→b");
    d.move_to(Motion::End_, false);
    d.backspace();
    d.backspace();
    assert_eq!(text(&d), "aé");
    d.move_to(Motion::Left, false);
    assert_eq!(d.cursor, 1);
}

#[test]
fn find_wraps_and_replace_all_is_one_step() {
    let mut d = doc("cat Cat cat concat");
    let o = Options::default();
    assert!(find::find_next(&mut d, b"cat", false, o));
    assert_eq!(d.selection(), Some((0, 3)));
    assert!(find::find_next(&mut d, b"cat", false, o));
    assert_eq!(d.selection(), Some((8, 11)));
    assert!(find::find_next(&mut d, b"cat", false, o));
    assert_eq!(d.selection(), Some((15, 18)));
    assert!(find::find_next(&mut d, b"cat", false, o));
    assert_eq!(d.selection(), Some((0, 3)));
    let ci = Options { ignore_case: true, whole_word: true };
    assert_eq!(find::all(d.text(), b"cat", ci).len(), 3);
    assert_eq!(find::replace_all(&mut d, b"cat", b"dog", ci), 3);
    assert_eq!(text(&d), "dog dog dog concat");
    d.undo();
    assert_eq!(text(&d), "cat Cat cat concat");
}

#[test]
fn replace_next_steps_through_matches() {
    let mut d = doc("a-a-a");
    let o = Options::default();
    find::find_next(&mut d, b"a", false, o);
    find::replace_next(&mut d, b"a", b"bb", o);
    assert_eq!(text(&d), "bb-a-a");
    assert_eq!(d.selected(), b"a");
    find::find_next(&mut d, b"a", true, o);
    assert_eq!(d.selection(), Some((5, 6)));
}

fn kinds(spans: &[Span], t: &str) -> Vec<(std::string::String, Kind)> {
    spans.iter().map(|s| (t[s.start..s.end].into(), s.kind)).collect()
}

#[test]
fn rust_tokens() {
    let t = r#"pub fn main() -> Result<u8, E> { let x = 42; println!("hi {x}"); 'a' } // done"#;
    let (spans, _) = line(Lang::Rust, t.as_bytes(), State::default());
    let k = kinds(&spans, t);
    for want in [("pub", Kind::Keyword), ("fn", Kind::Keyword), ("Result", Kind::Type), ("u8", Kind::Type), ("let", Kind::Keyword), ("42", Kind::Number), ("println!", Kind::Macro), ("\"hi {x}\"", Kind::String), ("'a'", Kind::String), ("// done", Kind::Comment)] {
        assert!(k.contains(&(want.0.into(), want.1)), "{want:?} in {k:?}");
    }
    let (spans, _) = line(Lang::Rust, b"fn f<'a>(x: &'a str)", State::default());
    assert!(kinds(&spans, "fn f<'a>(x: &'a str)").contains(&("'a".into(), Kind::Type)));
}

#[test]
fn block_comments_and_strings_cross_lines() {
    let mut h = Highlighter::new(Lang::Rust);
    let t = "let a = 1; /* start\nstill comment\nend */ let b = \"x\ny\";\nfn";
    let v = h.visible(t.as_bytes(), 0, 5);
    assert_eq!(v[1], [Span { start: 0, end: 13, kind: Kind::Comment }]);
    assert_eq!(v[2][0], Span { start: 0, end: 6, kind: Kind::Comment });
    assert_eq!(v[3][0], Span { start: 0, end: 2, kind: Kind::String });
    assert_eq!(v[4][0].kind, Kind::Keyword);
    // Asking for a later window alone gives the same answer.
    let mut h2 = Highlighter::new(Lang::Rust);
    assert_eq!(h2.visible(t.as_bytes(), 3, 2), v[3..5]);
}

#[test]
fn c_and_js_tokens() {
    let t = "#include <stdio.h>";
    assert_eq!(line(Lang::C, t.as_bytes(), State::default()).0[0].kind, Kind::Macro);
    let t = "static int count = 0x1F; // n";
    let k = kinds(&line(Lang::C, t.as_bytes(), State::default()).0, t);
    assert!(k.contains(&("static".into(), Kind::Keyword)) && k.contains(&("int".into(), Kind::Type)) && k.contains(&("0x1F".into(), Kind::Number)));
    let t = "const s = `a ${b}`; let c = 'x';";
    let k = kinds(&line(Lang::Js, t.as_bytes(), State::default()).0, t);
    assert!(k.contains(&("`a ${b}`".into(), Kind::String)) && k.contains(&("'x'".into(), Kind::String)) && k.contains(&("const".into(), Kind::Keyword)));
}

#[test]
fn markdown_and_toml() {
    let mut h = Highlighter::new(Lang::Markdown);
    let t = "# Title\nsome *em* and `code` and [link](http://x)\n```\nfn x\n```\n- item";
    let v = h.visible(t.as_bytes(), 0, 6);
    assert_eq!(v[0][0].kind, Kind::Heading);
    let l1 = "some *em* and `code` and [link](http://x)";
    let k = kinds(&v[1], l1);
    assert!(k.contains(&("*em*".into(), Kind::Emphasis)) && k.contains(&("`code`".into(), Kind::Code)) && k.contains(&("[link](http://x)".into(), Kind::Link)));
    assert_eq!(v[3][0].kind, Kind::Code);
    assert_eq!(v[5][0].kind, Kind::Punct);
    let t = "[package]\nname = \"jot\" # c\nversion = 1\nok = true";
    let mut h = Highlighter::new(Lang::Toml);
    let v = h.visible(t.as_bytes(), 0, 4);
    assert_eq!(v[0][0].kind, Kind::Heading);
    assert_eq!(kinds(&v[1], "name = \"jot\" # c"), [("name".into(), Kind::Key), ("\"jot\"".into(), Kind::String), ("# c".into(), Kind::Comment)]);
    assert_eq!(v[2][1].kind, Kind::Number);
    assert_eq!(v[3][1].kind, Kind::Keyword);
}

#[test]
fn languages_from_names() {
    assert_eq!(Lang::from_name(b"main.rs"), Lang::Rust);
    assert_eq!(Lang::from_name(b"a/b/README.md"), Lang::Markdown);
    assert_eq!(Lang::from_name(b"Cargo.toml"), Lang::Toml);
    assert_eq!(Lang::from_name(b"x.H"), Lang::C);
    assert_eq!(Lang::from_name(b"notes.txt"), Lang::Plain);
    assert_eq!(Lang::from_name(b"Makefile"), Lang::Plain);
}

// ---- Encodings, line ends, wrap, Markdown, sessions (O12) ----

use crate::encoding::{decode, encode, Encoding, Eol, Format};
use alloc::vec;

#[test]
fn files_round_trip_in_every_encoding_and_line_end() {
    let text = "Grüße, “quotes” and € — ok\nsecond line\n".as_bytes();
    for enc in [Encoding::Utf8, Encoding::Utf8Bom, Encoding::Utf16Le, Encoding::Utf16Be, Encoding::Windows1252] {
        for eol in [Eol::Lf, Eol::CrLf] {
            let f = Format { encoding: enc, eol };
            let (bytes, lost) = encode(text, f);
            assert_eq!(lost, 0, "{enc:?}");
            let (back, got) = decode(&bytes);
            // Windows-1252 without a mark reads back as itself only when not valid UTF-8.
            assert_eq!(back, text, "{enc:?} {eol:?}");
            assert_eq!(got, f, "{enc:?} {eol:?}");
        }
    }
}

#[test]
fn crlf_files_edit_as_lf_and_save_as_crlf() {
    let (t, f) = decode(b"a\r\nb\r\nc");
    assert_eq!((t.as_slice(), f.eol), (&b"a\nb\nc"[..], Eol::CrLf));
    let mut d = Doc::new(t);
    d.move_to(Motion::End_, false);
    d.newline();
    d.insert(b"d");
    assert_eq!(encode(d.text(), f).0, b"a\r\nb\r\nc\r\nd");
    // A lone \r is kept; mostly-LF files stay LF.
    assert_eq!(decode(b"x\ry\nz\n").1.eol, Eol::Lf);
    assert_eq!(encode("€ and ☃".as_bytes(), Format { encoding: Encoding::Windows1252, eol: Eol::Lf }), (b"\x80 and ?".to_vec(), 1));
    assert_eq!(decode(b"caf\xe9").0, "café".as_bytes());
}

#[test]
fn soft_wrap_breaks_after_spaces() {
    use crate::wrap::{row_of, rows};
    let line = b"the quick brown fox jumps";
    let r = rows(line, 10);
    let parts: Vec<&[u8]> = r.iter().map(|(a, b)| &line[*a..*b]).collect();
    assert_eq!(parts, vec![&b"the quick "[..], b"brown fox ", b"jumps"]);
    assert_eq!(row_of(&r, 0), 0);
    assert_eq!(row_of(&r, 10), 1);
    assert_eq!(row_of(&r, line.len()), 2);
    let long = b"abcdefghijklmnop";
    let r = rows(long, 5);
    assert_eq!(r, vec![(0, 5), (5, 10), (10, 15), (15, 16)]);
    assert_eq!(rows(b"", 5), vec![(0, 0)]);
    assert_eq!(rows("ééééé".as_bytes(), 2), vec![(0, 4), (4, 8), (8, 10)]);
}

#[test]
fn markdown_blocks_and_inline_styles() {
    use crate::markdown::{inline, parse, Style};
    let md = "# Title\n\nSome **bold** and *it* and `code`,\njoined line.\n\n- one\n- [x] done\n1. first\n\n> quoted\n> more\n\n```\nfn x() {}\n```\n\n---\nsnake_case_word and [a link](http://x)\n";
    let b = parse(md);
    assert_eq!(b[0].runs, vec![("Title".into(), Style::Heading(1))]);
    assert_eq!(b[1].runs, vec![("Some ".into(), Style::Plain), ("bold".into(), Style::Strong), (" and ".into(), Style::Plain), ("it".into(), Style::Emphasis),
        (" and ".into(), Style::Plain), ("code".into(), Style::Code), (", joined line.".into(), Style::Plain)]);
    assert_eq!((b[2].marker.as_str(), b[3].marker.as_str(), b[4].marker.as_str()), ("• ", "☑ ", "1. "));
    assert_eq!(b[5].runs[0].0, "quoted more");
    assert!(b[6].code && b[6].runs[0].0 == "fn x() {}");
    assert_eq!(b[7].runs[0].1, Style::Rule);
    assert_eq!(b[8].runs, vec![("snake_case_word and ".into(), Style::Plain), ("a link".into(), Style::Link)]);
    assert_eq!(b[8].line, 17);
    assert_eq!(inline("~~gone~~ **_both_**", Style::Plain), vec![("gone".into(), Style::Strike), (" ".into(), Style::Plain), ("both".into(), Style::Strong)]);
    assert_eq!(parse("Title\n=====\ntext")[0].runs[0].1, Style::Heading(1));
}

#[test]
fn sessions_survive_and_reject_damage() {
    use crate::session::{read, write, Saved};
    let tabs = vec![
        Saved { path: b"notes.txt".to_vec(), text: b"unsaved\nwork".to_vec(), cursor: 7, format: Format::default() },
        Saved { path: Vec::new(), text: "new ✓".as_bytes().to_vec(), cursor: 0, format: Format { encoding: Encoding::Utf16Le, eol: Eol::CrLf } },
    ];
    let bytes = write(&tabs);
    assert_eq!(read(&bytes), Some(tabs.clone()));
    assert_eq!(read(&bytes[..bytes.len() - 3]), None, "cut short by a crash");
    let mut bad = bytes.clone();
    bad[20] ^= 1;
    assert_eq!(read(&bad), None);
    assert_eq!(read(&write(&[])), Some(Vec::new()));
}

#[test]
fn edits_count_every_change() {
    let mut d = Doc::new(b"abc".to_vec());
    let e0 = d.edits();
    d.select(0, 3);
    d.insert(b"xyz"); // same length: still a change
    assert!(d.edits() > e0);
    let e1 = d.edits();
    d.undo();
    assert!(d.edits() > e1);
    let e2 = d.edits();
    d.move_to(Motion::End_, false);
    assert_eq!(d.edits(), e2);
}

// ---- RichEditor: shortcuts, mouse selection, spellcheck, ghost prediction, autocorrect, context menu ----

use crate::editor::{ContextAction, Key, Modifiers, RichEditor, TextMode};

fn type_str(ed: &mut RichEditor, s: &str) {
    for c in s.chars() {
        ed.handle_key(Key::Char(c), Modifiers::NONE, None);
    }
}

#[test]
fn rich_editor_supports_both_super_and_ctrl_shortcuts() {
    for primary in [
        Modifiers { super_cmd: true, ..Modifiers::NONE },
        Modifiers { ctrl: true, ..Modifiers::NONE },
    ] {
        let mut ed = RichEditor::from_str("hello world", TextMode::Prose);
        ed.handle_key(Key::Letter(b'a'), primary, None);
        assert_eq!(ed.doc.selection(), Some((0, 11)));

        let copy = ed.handle_key(Key::Letter(b'c'), primary, None);
        assert_eq!(copy.copied.as_deref(), Some(&b"hello world"[..]));

        let cut = ed.handle_key(Key::Letter(b'x'), primary, None);
        assert_eq!(cut.cut.as_deref(), Some(&b"hello world"[..]));
        assert_eq!(ed.text_str(), "");

        ed.handle_key(Key::Letter(b'v'), primary, Some(b"noir ui"));
        assert_eq!(ed.text_str(), "noir ui");

        // Undo
        assert!(ed.handle_key(Key::Letter(b'z'), primary, None).text_changed);
        assert_eq!(ed.text_str(), "");

        // Redo via Shift+Z
        let shift_primary = Modifiers { shift: true, ..primary };
        assert!(ed.handle_key(Key::Letter(b'z'), shift_primary, None).text_changed);
        assert_eq!(ed.text_str(), "noir ui");

        // Undo then Redo via Y
        ed.handle_key(Key::Letter(b'z'), primary, None);
        assert!(ed.handle_key(Key::Letter(b'y'), primary, None).text_changed);
        assert_eq!(ed.text_str(), "noir ui");
    }
}

#[test]
fn rich_editor_navigation_alt_word_super_line_and_shift_select() {
    let mut ed = RichEditor::from_str("first line\nalpha beta gamma", TextMode::Prose);
    ed.doc.click_at(ed.text_str().len(), false);

    let cmd = Modifiers { super_cmd: true, ..Modifiers::NONE };
    let opt = Modifiers { alt: true, ..Modifiers::NONE };
    let opt_shift = Modifiers { alt: true, shift: true, ..Modifiers::NONE };
    let shift = Modifiers { shift: true, ..Modifiers::NONE };

    // Cmd+Left jumps to line start
    ed.handle_key(Key::Left, cmd, None);
    assert_eq!(ed.doc.cursor, 11);

    // Cmd+Right jumps to line end
    ed.handle_key(Key::Right, cmd, None);
    assert_eq!(ed.doc.cursor, 27);

    // Opt+Left jumps by word; Opt+Shift+Left selects by word
    ed.handle_key(Key::Left, opt, None);
    assert_eq!(ed.doc.cursor, 22);
    ed.handle_key(Key::Left, opt_shift, None);
    assert_eq!(ed.doc.selected(), b"beta ");

    // Shift+Home / Shift+Up extend selection
    ed.doc.click_at(16, false);
    ed.handle_key(Key::Up, shift, None);
    assert!(ed.doc.selected().len() > 5);

    // Opt+Backspace deletes previous word
    ed.doc.click_at(ed.text_str().len(), false);
    ed.handle_key(Key::Backspace, opt, None);
    assert_eq!(ed.text_str(), "first line\nalpha beta ");

    // Cmd+Backspace deletes to line start
    ed.handle_key(Key::Backspace, cmd, None);
    assert_eq!(ed.text_str(), "first line\n");
}

#[test]
fn rich_editor_mouse_click_drag_double_triple_click_and_ctrl_click() {
    let mut ed = RichEditor::from_str("one two three\nsecond line", TextMode::Prose);

    // Double-click inside "two" selects "two"
    ed.on_primary_click(5, 2, Modifiers::NONE, true);
    assert_eq!(ed.doc.selected(), b"two");

    // Drag while in word granularity extends by whole words ("two three")
    ed.on_primary_drag(10);
    assert_eq!(ed.doc.selected(), b"two three");

    // Triple-click selects whole line without trailing newline
    ed.on_primary_click(16, 3, Modifiers::NONE, true);
    assert_eq!(ed.doc.selected(), b"second line");

    // Click and drag selects exact range
    ed.on_primary_click(0, 1, Modifiers::NONE, true);
    ed.on_primary_drag(3);
    assert_eq!(ed.doc.selected(), b"one");

    // Shift+Click extends selection
    ed.on_primary_click(7, 1, Modifiers { shift: true, ..Modifiers::NONE }, true);
    assert_eq!(ed.doc.selected(), b"one two");
}

#[test]
fn rich_editor_ghost_completion_accepts_on_tab_and_right_arrow() {
    let mut ed = RichEditor::from_str("", TextMode::Prose);
    type_str(&mut ed, "pref");
    assert_eq!(ed.ghost_suffix(), Some("erences"));

    // Tab accepts ghost completion
    let res = ed.handle_key(Key::Tab, Modifiers::NONE, None);
    assert!(res.handled && res.text_changed);
    assert_eq!(ed.text_str(), "preferences");
    assert_eq!(ed.ghost_suffix(), None);

    // Right Arrow at end of word accepts ghost completion
    type_str(&mut ed, " avail");
    assert_eq!(ed.ghost_suffix(), Some("able"));
    let res = ed.handle_key(Key::Right, Modifiers::NONE, None);
    assert!(res.handled && res.text_changed);
    assert_eq!(ed.text_str(), "preferences available");
    assert_eq!(ed.ghost_suffix(), None);
}

#[test]
fn rich_editor_space_autocorrect_and_single_backspace_revert() {
    let mut ed = RichEditor::from_str("", TextMode::Prose);
    type_str(&mut ed, "teh ");
    assert_eq!(ed.text_str(), "the ");
    assert_eq!(ed.autocorrect_underline(), Some((0, 3)));

    // 1 Backspace immediately reverts to original typed letters ("teh ")
    let res = ed.handle_key(Key::Backspace, Modifiers::NONE, None);
    assert!(res.handled && res.text_changed);
    assert_eq!(ed.text_str(), "teh ");
    assert_eq!(ed.autocorrect_underline(), None);

    // Second Backspace behaves normally (deletes trailing space)
    ed.handle_key(Key::Backspace, Modifiers::NONE, None);
    assert_eq!(ed.text_str(), "teh");

    // Disabled automatically in Code mode
    let mut code = RichEditor::from_str("", TextMode::Code);
    type_str(&mut code, "teh ");
    assert_eq!(code.text_str(), "teh ");
    assert_eq!(code.autocorrect_underline(), None);
    assert!(code.misspelled_spans().is_empty());
}

#[test]
fn rich_editor_context_menu_right_click_and_ctrl_click_with_spell_actions() {
    let mut ed = RichEditor::from_str("hello recieve world", TextMode::Prose);
    assert_eq!(ed.misspelled_spans().len(), 1);

    // Ctrl+Left-Click inside "recieve" selects target word & opens menu with top suggestion
    let opened = ed.on_primary_click(8, 1, Modifiers { ctrl: true, ..Modifiers::NONE }, true);
    assert!(opened);
    assert_eq!(ed.doc.selected(), b"recieve");
    let menu = ed.context_menu.as_ref().unwrap();
    assert!(menu.misspelled);
    assert!(menu.divider_after.is_some());
    assert_eq!(menu.items[0].label, "receive");
    assert!(menu.items[0].prominent);
    assert!(menu.items.iter().any(|i| i.label == "Cut" && i.shortcut == "Ctrl+X" && i.enabled));
    assert!(menu.items.iter().any(|i| i.label == "Copy" && i.shortcut == "Ctrl+C" && i.enabled));
    assert!(menu.items.iter().any(|i| i.label == "Paste" && i.shortcut == "Ctrl+V" && i.enabled));
    assert!(menu.items.iter().any(|i| i.label == "Select All" && i.shortcut == "Ctrl+A" && i.enabled));

    let fix_action = menu.items[0].action.clone();
    ed.execute_context_action(fix_action, None);
    assert_eq!(ed.text_str(), "hello receive world");
    assert!(ed.misspelled_spans().is_empty());

    // Secondary right-click on another misspelling -> Learn Spelling clears squiggle
    ed.set_text("hello zqxword");
    assert_eq!(ed.misspelled_spans().len(), 1);
    ed.on_secondary_click(8, false);
    let learn = ed.context_menu.as_ref().unwrap().items.iter()
        .find(|i| matches!(i.action, ContextAction::LearnWord(_)))
        .unwrap()
        .action
        .clone();
    ed.execute_context_action(learn, None);
    assert!(ed.misspelled_spans().is_empty());
}

#[test]
fn rich_editor_ime_composition_and_bidi_cursor_mapping() {
    let mut ed = RichEditor::from_str("", TextMode::Prose);
    ed.set_ime_composition("にほんご", (0, "にほんご".len()), &["日本語", "にほんご", "ニホンゴ"], 0, 0);
    let ime = ed.ime.as_ref().unwrap();
    assert_eq!(ime.preedit, "にほんご");
    assert_eq!(ime.candidates, vec!["日本語", "にほんご", "ニホンゴ"]);

    ed.commit_ime_composition("日本語");
    assert!(ed.ime.is_none());
    assert_eq!(ed.text_str(), "日本語");

    // Arabic BiDi visual shaping and logical/visual cursor round-trip
    let ar = "سلام 2026";
    let vis = RichEditor::visual_line_text(ar, true);
    assert!(vis.contains("2026"));
    assert!(vis.contains('\u{FEFC}'));
    assert_eq!(RichEditor::visual_cursor_in_line("أبج", true, 0), 3);
    assert_eq!(RichEditor::logical_cursor_in_line("أبج", true, 3), 0);
}

// ---- Adversarial Fuzz & Parity Tests (MW13 Kintsugi) ----

fn ref_word(b: u8) -> bool { b.is_ascii_alphanumeric() || b == b'_' }
fn ref_eq(a: u8, b: u8, o: Options) -> bool { if o.ignore_case { a.eq_ignore_ascii_case(&b) } else { a == b } }

fn ref_find_all(hay: &[u8], needle: &[u8], o: Options) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    if needle.is_empty() || needle.len() > hay.len() { return out; }
    let mut i = 0;
    while i + needle.len() <= hay.len() {
        if hay[i..i + needle.len()].iter().zip(needle).all(|(a, b)| ref_eq(*a, *b, o))
            && (!o.whole_word || ((i == 0 || !ref_word(hay[i - 1])) && hay.get(i + needle.len()).is_none_or(|b| !ref_word(*b))))
        {
            out.push((i, i + needle.len()));
            i += needle.len();
        } else {
            i += 1;
        }
    }
    out
}

fn ref_find_next(hay: &[u8], needle: &[u8], from: usize, back: bool, o: Options) -> Option<(usize, usize)> {
    let hits = ref_find_all(hay, needle, o);
    if back { hits.iter().rev().find(|h| h.0 < from).or(hits.last()).copied() }
    else { hits.iter().find(|h| h.0 >= from).or(hits.first()).copied() }
}

fn check_find_parity(hay: &[u8], needle: &[u8], froms: &[usize]) {
    for ignore_case in [false, true] {
        for whole_word in [false, true] {
            let o = Options { ignore_case, whole_word };
            let want_all = ref_find_all(hay, needle, o);
            let got_all = find::all(hay, needle, o);
            assert_eq!(got_all, want_all, "all mismatch hay={hay:?} needle={needle:?} o={o:?}");
            for &from in froms {
                for back in [false, true] {
                    let want = ref_find_next(hay, needle, from, back, o);
                    let got = find::next(hay, needle, from, back, o);
                    assert_eq!(got, want, "next mismatch hay={hay:?} needle={needle:?} from={from} back={back} o={o:?}");
                }
            }
        }
    }
}

#[test]
fn find_self_overlapping_and_boundary_cases() {
    let cases: &[(&[u8], &[u8])] = &[
        (b"", b""),
        (b"", b"a"),
        (b"abc", b""),
        (b"a", b"ab"),
        (b"aaa", b"aa"),
        (b"aaaa", b"aa"),
        (b"aaaaa", b"aa"),
        (b"ababa", b"aba"),
        (b"abababa", b"ababa"),
        (b"a a a", b"a a"),
        (b"AaAaAa", b"aA"),
        (b"xxxaaxxxaaa", b"aa"),
        (b"aaaxaa", b"aa"),
        // Verify bit-5 ASCII trick never conflates '@'(0x40)/'`'(0x60) or '['(0x5B)/'{'(0x7B).
        (b"@[`{A_a_Z_z_0_9_\x80\xa0\xc1\xe1", b"@"),
        (b"@[`{A_a_Z_z_0_9_\x80\xa0\xc1\xe1", b"`"),
        (b"@[`{A_a_Z_z_0_9_\x80\xa0\xc1\xe1", b"["),
        (b"@[`{A_a_Z_z_0_9_\x80\xa0\xc1\xe1", b"{"),
        (b"@[`{A_a_Z_z_0_9_\x80\xa0\xc1\xe1", b"a_"),
        (b"@[`{A_a_Z_z_0_9_\x80\xa0\xc1\xe1", b"\xc1"),
        // 8-byte SWAR chunk boundary positions (7, 8, 9, 15, 16, 17).
        (b"0123456a89abcdefA1234567", b"a"),
        (b"0123456aa9abcdefAA234567", b"aa"),
    ];
    for &(hay, needle) in cases {
        let froms: Vec<usize> = (0..=hay.len() + 2).collect();
        check_find_parity(hay, needle, &froms);
    }

    // Long self-overlapping needle (> 128 bytes) to exercise conservative clean-break path.
    let long_needle = b"ab".repeat(70); // 140 bytes
    let long_hay = [b"xx".as_slice(), &b"ab".repeat(145), b"yy"].concat();
    check_find_parity(&long_hay, &long_needle, &[0, 1, 2, 3, 4, 140, 142, 143, 144, long_hay.len(), long_hay.len() + 5]);
}

#[test]
fn find_randomized_adversarial_fuzz_4000() {
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut next_u64 = || -> u64 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };

    let alphabets: &[&[u8]] = &[
        b"ab",
        b"aAbB",
        b"aA ",
        b"ab_",
        b"aAbB _0@",
        b"abcABC123 _[]`{\x80\xa0",
    ];

    for case in 0..1000usize {
        let alpha = alphabets[case % alphabets.len()];
        let hay_len = (next_u64() as usize) % 48;
        let needle_len = if case % 25 == 0 { 0 } else { 1 + (next_u64() as usize) % 8 };
        let mut hay = Vec::with_capacity(hay_len);
        for _ in 0..hay_len {
            hay.push(alpha[(next_u64() as usize) % alpha.len()]);
        }
        let mut needle = Vec::with_capacity(needle_len);
        for _ in 0..needle_len {
            needle.push(alpha[(next_u64() as usize) % alpha.len()]);
        }
        let froms = [
            0,
            1,
            hay_len / 3,
            hay_len / 2,
            hay_len.saturating_sub(1),
            hay_len,
            hay_len + 3,
        ];
        // Each case checks 4 Options * 7 froms * 2 directions = 56 next() queries (56,000 total!).
        check_find_parity(&hay, &needle, &froms);
    }
}

#[test]
fn highlight_all_keywords_types_and_visible_edge_cases() {
    let rust_kw = ["as", "async", "await", "break", "const", "continue", "crate", "dyn", "else", "enum", "extern", "false", "fn", "for", "if", "impl", "in", "let", "loop", "match", "mod", "move", "mut", "pub", "ref", "return", "self", "Self", "static", "struct", "super", "trait", "true", "type", "unsafe", "use", "where", "while", "yield"];
    let rust_ty = ["u8", "u16", "u32", "u64", "u128", "usize", "i8", "i16", "i32", "i64", "i128", "isize", "f32", "f64", "bool", "char", "str", "String", "Vec", "Option", "Result", "Box", "Some", "None", "Ok", "Err"];
    let c_kw = ["auto", "break", "case", "class", "const", "continue", "default", "delete", "do", "else", "enum", "extern", "for", "goto", "if", "inline", "namespace", "new", "nullptr", "private", "protected", "public", "register", "return", "sizeof", "static", "struct", "switch", "template", "this", "typedef", "union", "using", "virtual", "volatile", "while", "true", "false", "NULL"];
    let c_ty = ["void", "char", "short", "int", "long", "float", "double", "signed", "unsigned", "bool", "size_t", "uint8_t", "uint16_t", "uint32_t", "uint64_t", "int8_t", "int16_t", "int32_t", "int64_t", "FILE"];
    let js_kw = ["async", "await", "break", "case", "catch", "class", "const", "continue", "debugger", "default", "delete", "do", "else", "export", "extends", "false", "finally", "for", "function", "if", "import", "in", "instanceof", "let", "new", "null", "of", "return", "static", "super", "switch", "this", "throw", "true", "try", "typeof", "undefined", "var", "void", "while", "with", "yield"];
    let js_ty = ["Array", "Object", "String", "Number", "Boolean", "Promise", "Map", "Set", "Math", "JSON", "console", "window", "document"];

    for kw in rust_kw { assert_eq!(line(Lang::Rust, kw.as_bytes(), State::default()).0, [Span { start: 0, end: kw.len(), kind: Kind::Keyword }], "rust kw {kw}"); }
    for ty in rust_ty { assert_eq!(line(Lang::Rust, ty.as_bytes(), State::default()).0, [Span { start: 0, end: ty.len(), kind: Kind::Type }], "rust ty {ty}"); }
    for kw in c_kw { assert_eq!(line(Lang::C, kw.as_bytes(), State::default()).0, [Span { start: 0, end: kw.len(), kind: Kind::Keyword }], "c kw {kw}"); }
    for ty in c_ty { assert_eq!(line(Lang::C, ty.as_bytes(), State::default()).0, [Span { start: 0, end: ty.len(), kind: Kind::Type }], "c ty {ty}"); }
    for kw in js_kw { assert_eq!(line(Lang::Js, kw.as_bytes(), State::default()).0, [Span { start: 0, end: kw.len(), kind: Kind::Keyword }], "js kw {kw}"); }
    for ty in js_ty { assert_eq!(line(Lang::Js, ty.as_bytes(), State::default()).0, [Span { start: 0, end: ty.len(), kind: Kind::Type }], "js ty {ty}"); }

    // Invalid UTF-8 bytes in identifier must not panic.
    let _ = line(Lang::Rust, b"\xff\xfe fn", State::default());

    // Highlighter::visible edge cases: empty, trailing newline, out-of-range, Plain, invalidate.
    let mut hp = Highlighter::new(Lang::Plain);
    assert_eq!(hp.visible(b"", 0, 5), vec![Vec::new()]);
    assert_eq!(hp.visible(b"a\n", 0, 5), vec![Vec::new(), Vec::new()]);
    assert_eq!(hp.visible(b"a\nb", 5, 5), Vec::<Vec<Span>>::new());
    assert_eq!(hp.visible(b"a\nb", 0, 0), Vec::<Vec<Span>>::new());

    let mut hr = Highlighter::new(Lang::Rust);
    let src = b"/* start\nmid\n*/\nlet x = 1;\n";
    let v_jump = hr.visible(src, 3, 5);
    assert_eq!(v_jump.len(), 2); // line 3 ("let x = 1;") and trailing empty line 4
    assert_eq!(v_jump[0][0], Span { start: 0, end: 3, kind: Kind::Keyword });
    assert!(v_jump[1].is_empty());
    // Invalidate line 0 after changing comment to normal code
    hr.invalidate(0);
    let src2 = b"let a = 0;\nmid\n// end\nlet x = 1;\n";
    let v2 = hr.visible(src2, 0, 4);
    assert_eq!(v2[0][0], Span { start: 0, end: 3, kind: Kind::Keyword });
    assert_eq!(v2[2][0], Span { start: 0, end: 6, kind: Kind::Comment });

    // P1-2 regression: huge `count` (e.g. usize::MAX) must never overflow Vec::with_capacity.
    let mut hr_max = Highlighter::new(Lang::Rust);
    let v_max = hr_max.visible(b"let x = 1;", 0, usize::MAX);
    assert_eq!(v_max.len(), 1);
    assert_eq!(v_max[0][0], Span { start: 0, end: 3, kind: Kind::Keyword });
    let mut hp_max = Highlighter::new(Lang::Plain);
    assert_eq!(hp_max.visible(b"a\nb", 0, usize::MAX), vec![Vec::new(), Vec::new()]);
    assert_eq!(hr_max.visible(b"let x = 1;", 0, 0), Vec::<Vec<Span>>::new());
}

#[test]
fn rich_editor_revision_gated_analysis_stays_exact() {
    // "pref" is misspelled AND triggers ghost completion when cursor is at its end (offset 10).
    let mut ed = RichEditor::from_str("hello pref recieve", TextMode::Prose);
    // Initially cursor is at 0 -> no ghost -> both "pref" and "recieve" (or at least "recieve") flagged.
    let at_zero = ed.misspelled_spans().to_vec();
    assert!(at_zero.iter().any(|s| &ed.text_str()[s.start..s.end] == "recieve"));

    // Move cursor to end of "pref" (offset 10) via pure navigation -> ghost "erences" appears.
    ed.on_primary_click(10, 1, Modifiers::NONE, false);
    assert_eq!(ed.ghost_suffix(), Some("erences"));
    let at_ghost = ed.misspelled_spans().to_vec();
    // Active ghost word must NOT be flagged while ghost is shown!
    assert!(!at_ghost.iter().any(|s| s.end == 10));
    assert!(at_ghost.iter().any(|s| &ed.text_str()[s.start..s.end] == "recieve"));

    // Move cursor away via arrow key -> ghost disappears and misspelled spans return to exact `at_zero`.
    ed.handle_key(Key::Home, Modifiers::NONE, None);
    assert_eq!(ed.ghost_suffix(), None);
    assert_eq!(ed.misspelled_spans(), at_zero.as_slice());

    // Toggle spellcheck_enabled directly + refresh_analysis must update immediately.
    ed.spellcheck_enabled = false;
    ed.refresh_analysis();
    assert!(ed.misspelled_spans().is_empty());
    ed.spellcheck_enabled = true;
    ed.refresh_analysis();
    assert_eq!(ed.misspelled_spans(), at_zero.as_slice());

    // set_text with same byte length must invalidate cache!
    ed.set_text("hello good recieve");
    assert_eq!(ed.misspelled_spans().len(), 1);
    assert_eq!(&ed.text_str()[ed.misspelled_spans()[0].start..ed.misspelled_spans()[0].end], "recieve");
    ed.set_text("hello good morning");
    assert!(ed.misspelled_spans().is_empty());

    // P1-1 regression: direct clear + reinsert of the same count into `spell.learned`/`ignored`
    // must invalidate the cached misspelled spans even when `len < 64`.
    let mut ed2 = RichEditor::from_str("hello zqxfoo zqxbar", TextMode::Prose);
    assert_eq!(ed2.misspelled_spans().len(), 2);
    ed2.spell.learn_word("zqxfoo");
    ed2.refresh_analysis();
    assert_eq!(ed2.misspelled_spans().len(), 1);
    assert_eq!(&ed2.text_str()[ed2.misspelled_spans()[0].start..ed2.misspelled_spans()[0].end], "zqxbar");
    // Clear learned and insert a different word (same len = 1!): must flip which word is flagged.
    ed2.spell.learned.clear();
    ed2.spell.learn_word("zqxbar");
    ed2.refresh_analysis();
    assert_eq!(ed2.misspelled_spans().len(), 1);
    assert_eq!(&ed2.text_str()[ed2.misspelled_spans()[0].start..ed2.misspelled_spans()[0].end], "zqxfoo");
    // Same check for `spell.ignored`: clear + reinsert same count.
    ed2.spell.learned.clear();
    ed2.spell.ignore_word("zqxfoo");
    ed2.refresh_analysis();
    assert_eq!(ed2.misspelled_spans().len(), 1);
    assert_eq!(&ed2.text_str()[ed2.misspelled_spans()[0].start..ed2.misspelled_spans()[0].end], "zqxbar");
    ed2.spell.ignored.clear();
    ed2.spell.ignore_word("zqxbar");
    ed2.refresh_analysis();
    assert_eq!(ed2.misspelled_spans().len(), 1);
    assert_eq!(&ed2.text_str()[ed2.misspelled_spans()[0].start..ed2.misspelled_spans()[0].end], "zqxfoo");
}

#[test]
#[ignore]
fn bench_mw13_textedit_velocity() {
    use core::hint::black_box;
    use std::time::Instant;

    fn measure<F: FnMut()>(name: &str, warmups: usize, iters: usize, mut f: F) {
        for _ in 0..warmups { f(); }
        let mut times = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            f();
            times.push(t0.elapsed().as_nanos() as u64);
        }
        times.sort_unstable();
        let min = times[0];
        let p50 = times[iters / 2];
        let p99 = times[(iters * 99) / 100];
        std::eprintln!(
            "BENCH {:<38} min={:>9.2} us  p50={:>9.2} us  p99={:>9.2} us",
            name,
            min as f64 / 1000.0,
            p50 as f64 / 1000.0,
            p99 as f64 / 1000.0,
        );
    }

    // 1. Build a 4 MiB realistic code/prose buffer.
    let chunk = b"pub fn render_glyph_atlas(ctx: &mut Context, stride: usize) -> Result<usize, Error> {\n    let mut total = 0usize;\n    for row in 0..stride { total += row.wrapping_mul(31); }\n    Ok(total)\n}\n";
    let mut hay = Vec::with_capacity(4 * 1024 * 1024 + 256);
    while hay.len() < 4 * 1024 * 1024 {
        hay.extend_from_slice(chunk);
    }
    // Insert unique markers at ~1 KiB, ~2 MiB, and near end.
    let near_pos = 1024;
    let mid_pos = 2 * 1024 * 1024;
    hay[near_pos..near_pos + 11].copy_from_slice(b"NEAR_MARKER");
    hay[mid_pos..mid_pos + 10].copy_from_slice(b"MID_MARKER");

    let opt_exact = Options { ignore_case: false, whole_word: false };
    let opt_ci = Options { ignore_case: true, whole_word: false };
    let opt_ci_ww = Options { ignore_case: true, whole_word: true };

    measure("find::next 4MiB near (exact)", 3, 25, || {
        black_box(find::next(black_box(&hay), black_box(b"NEAR_MARKER"), 0, false, opt_exact));
    });
    measure("find::next 4MiB mid (exact)", 3, 25, || {
        black_box(find::next(black_box(&hay), black_box(b"MID_MARKER"), 0, false, opt_exact));
    });
    measure("find::next 4MiB mid back (exact)", 3, 25, || {
        black_box(find::next(black_box(&hay), black_box(b"MID_MARKER"), hay.len(), true, opt_exact));
    });
    measure("find::next 4MiB absent (exact)", 3, 25, || {
        black_box(find::next(black_box(&hay), black_box(b"ABSENT_NEEDLE"), 0, false, opt_exact));
    });
    measure("find::next 4MiB mid (ignore_case)", 3, 25, || {
        black_box(find::next(black_box(&hay), black_box(b"mid_marker"), 0, false, opt_ci));
    });
    measure("find::next 4MiB absent (ignore_case)", 3, 25, || {
        black_box(find::next(black_box(&hay), black_box(b"absent_needle"), 0, false, opt_ci));
    });
    measure("find::all 4MiB (exact, ~22k hits)", 3, 25, || {
        black_box(find::all(black_box(&hay), black_box(b"wrapping_mul"), opt_exact).len());
    });
    measure("find::all 4MiB (ci+ww, ~22k hits)", 3, 25, || {
        black_box(find::all(black_box(&hay), black_box(b"WRAPPING_MUL"), opt_ci_ww).len());
    });

    // 2. Highlight 10,000 Rust lines + Highlighter::visible viewport on 10,000 lines.
    let sample_lines: [&[u8]; 8] = [
        b"pub fn compute_layout(nodes: &[Node], width: usize) -> Result<Vec<Rect>, LayoutError> {",
        b"    let mut out = Vec::with_capacity(nodes.len()); // preallocate output buffer",
        b"    for (idx, item) in nodes.iter().enumerate() {",
        b"        if item.visible && item.width <= width { println!(\"node {idx}: {}\", item.id); }",
        b"        let rect = Rect { x: 0, y: (idx as i32) * 16, w: item.width, h: 16 };",
        b"        out.push(rect);",
        b"    }",
        b"    Ok(out)",
    ];
    let mut rust_doc = Vec::with_capacity(10_000 * 70);
    for i in 0..10_000 {
        rust_doc.extend_from_slice(sample_lines[i % sample_lines.len()]);
        rust_doc.push(b'\n');
    }
    let rust_lines: Vec<&[u8]> = rust_doc.split(|b| *b == b'\n').take(10_000).collect();

    measure("highlight::line 10k Rust lines", 2, 20, || {
        let mut st = State::default();
        let mut total = 0usize;
        for &l in &rust_lines {
            let (spans, next) = line(Lang::Rust, black_box(l), st);
            total += spans.len();
            st = next;
        }
        black_box(total);
    });

    let mut hl = Highlighter::new(Lang::Rust);
    let _ = hl.visible(&rust_doc, 5000, 40); // warm up starts cache to line 5000
    measure("Highlighter::visible 40L @5000/10k", 3, 50, || {
        black_box(hl.visible(black_box(&rust_doc), 5000, 40).len());
    });

    // 3. RichEditor cursor-navigation loop on ~16 KiB prose doc.
    let para = "The quick brown fox jumps over the lazy dog while recieve and teh appear occasionally in long prose paragraphs for editing.\n";
    let mut prose = std::string::String::with_capacity(16 * 1024);
    while prose.len() < 16 * 1024 {
        prose.push_str(para);
    }
    let mut ed = RichEditor::from_str(&prose, TextMode::Prose);
    measure("RichEditor 200 cursor-nav keys (16KiB)", 2, 20, || {
        for step in 0..200 {
            let key = if step % 2 == 0 { Key::Right } else { Key::Down };
            black_box(ed.handle_key(key, Modifiers::NONE, None));
        }
        ed.doc.move_to(Motion::Start, false);
    });

    // 4. wrap::rows on 1,000 long lines (240B @ 80 cols)
    let wrap_line = b"The quick brown fox jumps over the lazy dog while packing five dozen liquor jugs into a crate for rapid typography rendering across multiple wrapped display rows in SexOS Jot editor.";
    measure("wrap::rows 1000 lines (180B @ 80c)", 3, 30, || {
        let mut total = 0usize;
        for _ in 0..1000 {
            let r = crate::wrap::rows(black_box(wrap_line), 80);
            total += r.len() + crate::wrap::row_of(&r, 120);
        }
        black_box(total);
    });
}

// ---- Polish20 B4: Newline Index Oracle, Fuzz, UTF-8 Hardening & 100k-Line Microbench ----

fn oracle_newlines(text: &[u8]) -> Vec<usize> {
    text.iter().enumerate().filter_map(|(i, &b)| (b == b'\n').then_some(i)).collect()
}
fn oracle_line_start(text: &[u8], at: usize) -> usize {
    text[..at.min(text.len())].iter().rposition(|b| *b == b'\n').map_or(0, |i| i + 1)
}
fn oracle_line_end(text: &[u8], at: usize) -> usize {
    let c = at.min(text.len());
    text[c..].iter().position(|b| *b == b'\n').map_or(text.len(), |i| c + i)
}
fn oracle_line_of(text: &[u8], at: usize) -> usize {
    text[..at.min(text.len())].iter().filter(|b| **b == b'\n').count()
}
fn oracle_line_count(text: &[u8]) -> usize {
    text.iter().filter(|b| **b == b'\n').count() + 1
}
fn oracle_offset_of_line(text: &[u8], n: usize) -> usize {
    if n == 0 { return 0; }
    let mut seen = 0;
    for (i, b) in text.iter().enumerate() {
        if *b == b'\n' {
            seen += 1;
            if seen == n { return i + 1; }
        }
    }
    text.len()
}
fn oracle_column(text: &[u8], at: usize) -> usize {
    let c = at.min(text.len());
    chars(&text[oracle_line_start(text, c)..c])
}

fn assert_doc_matches_oracle(d: &Doc, step: usize) {
    let text = d.text();
    let expected_nls = oracle_newlines(text);
    assert_eq!(d.newlines, expected_nls, "step {step}: newlines table drifted");
    assert_eq!(d.line_count(), oracle_line_count(text), "step {step}: line_count mismatch");

    let lc = d.line_count();
    let probe_lines = [0, 1, lc / 2, lc.saturating_sub(1), lc, lc + 3, usize::MAX];
    for &ln in &probe_lines {
        assert_eq!(
            d.offset_of_line(ln),
            oracle_offset_of_line(text, ln),
            "step {step}: offset_of_line({ln}) mismatch"
        );
    }

    let len = text.len();
    let mut probe_offs = vec![0, 1, d.cursor, len / 3, len / 2, len.saturating_sub(1), len, len + 1, usize::MAX];
    for &nl in expected_nls.iter().take(4).chain(expected_nls.iter().rev().take(4)) {
        probe_offs.push(nl);
        probe_offs.push(nl.saturating_sub(1));
        probe_offs.push(nl + 1);
    }
    for off in probe_offs {
        assert_eq!(d.line_of(off), oracle_line_of(text, off), "step {step}: line_of({off}) mismatch");
        assert_eq!(d.line_start(off), oracle_line_start(text, off), "step {step}: line_start({off}) mismatch");
        assert_eq!(d.line_end(off), oracle_line_end(text, off), "step {step}: line_end({off}) mismatch");
        assert_eq!(d.column(off), oracle_column(text, off), "step {step}: column({off}) mismatch");
        let clamped_char = floor_char(text, off.min(len));
        assert_eq!(
            d.line_bounds_at(off),
            (oracle_line_start(text, clamped_char), oracle_line_end(text, clamped_char)),
            "step {step}: line_bounds_at({off}) mismatch"
        );
    }
}

#[test]
fn swar_newline_scanner_carry_and_alignment_edge_cases() {
    // Exhaustive adjacent-byte check: ensure `\n` (0x0A) paired with ANY byte 0..=255
    // (especially 0x0B which triggers a false positive in naive Mycroft `(x - LO) & !x & HI`)
    // yields exact newline positions at every alignment across 32-byte and 8-byte chunks.
    let mut buf = Vec::new();
    for b in 0u8..=255 {
        buf.push(b'\n');
        buf.push(b);
        buf.push(b);
        buf.push(b'\n');
    }
    for lead in 0..=40usize {
        let mut padded = vec![b'x'; lead];
        padded.extend_from_slice(&buf);
        padded.extend_from_slice(&vec![b'\n'; lead % 9]);
        let mut got = Vec::new();
        push_newlines_swar(&padded, 0, &mut got);
        assert_eq!(got, oracle_newlines(&padded), "lead={lead}");

        let mut got_base = Vec::new();
        push_newlines_swar(&padded, 137, &mut got_base);
        let want_base: Vec<usize> = oracle_newlines(&padded).into_iter().map(|i| i + 137).collect();
        assert_eq!(got_base, want_base, "base lead={lead}");
    }

    // All-newline and zero-newline buffers across lengths 0..=96.
    for len in 0..=96usize {
        let all_nl = vec![b'\n'; len];
        let d1 = Doc::new(all_nl.clone());
        assert_doc_matches_oracle(&d1, len);

        let no_nl = vec![0x0Bu8; len];
        let d2 = Doc::new(no_nl);
        assert_eq!(d2.newlines.capacity(), 0, "single-line doc should not heap-allocate newlines");
        assert_doc_matches_oracle(&d2, len);
    }
}

#[test]
fn doc_newline_index_differential_fuzz_oracle_2000() {
    let mut seed = 0xD1B5_4A32_D192_ED03u64;
    let mut rng = || -> u64 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };

    let payloads: &[&[u8]] = &[
        b"",
        b"a",
        b"\n",
        b"\n\n",
        b"  \t",
        b"hello\nworld",
        b"\n\x0b\n\x0b\n",
        "café\n→🦀\n🔥\n".as_bytes(),
        b"0123456789abcdef\n0123456789abcdef\n0123456789abcdef\n0123456789abcdef\n",
        b"long single line payload exceeding thirty two bytes without any line break inside it at all",
        b"    indented line one\n\tindented line two\n\nline four after blank line\nline five",
    ];

    let initial_docs: &[&[u8]] = &[
        b"",
        b"single line without newline",
        b"\n\n\n",
        "line0\n  café→🦀\nline2\n".as_bytes(),
    ];

    for (doc_idx, &init) in initial_docs.iter().enumerate() {
        let mut d = Doc::new(init.to_vec());
        assert_doc_matches_oracle(&d, doc_idx * 1000);

        for step in 0..600usize {
            let op = (rng() as usize) % 20;
            let len = d.len();
            match op {
                0..=3 => {
                    let p = payloads[(rng() as usize) % payloads.len()];
                    d.insert(p);
                }
                4..=5 => {
                    let a = if len == 0 { 0 } else { (rng() as usize) % (len + 1) };
                    let b = if len == 0 { 0 } else { (rng() as usize) % (len + 1) };
                    let (from, to) = if a <= b { (a, b) } else { (b, a) };
                    let p = payloads[(rng() as usize) % payloads.len()];
                    d.replace(from, to, p);
                }
                6 => d.newline(),
                7 => d.backspace(),
                8 => d.delete(),
                9 => d.delete_word_back(),
                10 => d.delete_word_forward(),
                11 => d.delete_to_line_start(),
                12 => d.delete_to_line_end(),
                13 => { let _ = d.cut(); }
                14 => { let _ = d.undo(); }
                15 => { let _ = d.redo(); }
                16 => { let _ = d.switch_branch(); let _ = d.redo(); }
                17 => {
                    let pos = if len == 0 { 0 } else { (rng() as usize) % (len + 4) };
                    let extend = (rng() & 1) == 1;
                    d.click_at(pos, extend);
                }
                18 => {
                    let motions = [
                        Motion::Left, Motion::Right, Motion::WordLeft, Motion::WordRight,
                        Motion::Up, Motion::Down, Motion::Home, Motion::End,
                        Motion::LineStart, Motion::LineEnd, Motion::PageUp(3), Motion::PageDown(3),
                        Motion::Start, Motion::End_, Motion::To((rng() as usize) % (len + 5)),
                    ];
                    let m = motions[(rng() as usize) % motions.len()];
                    d.move_to(m, (rng() & 1) == 1);
                }
                _ => {
                    if step % 3 == 0 {
                        let _ = find::replace_all(&mut d, b"\n", b"\n\n", Options::default());
                    } else if step % 3 == 1 {
                        let _ = find::replace_all(&mut d, b"\n\n", b"\n", Options::default());
                    } else {
                        d.seal();
                    }
                }
            }
            // Keep document size bounded so 2,400 full-oracle steps stay fast (< 100 ms).
            if d.len() > 4096 {
                let cut_to = d.len() / 2;
                d.replace(0, cut_to, b"");
            }
            assert_doc_matches_oracle(&d, doc_idx * 1000 + step + 1);
        }
    }
}

#[test]
fn utf8_multibyte_empty_doc_and_oob_cursor_no_panic() {
    // 1. Empty doc: all queries, motions, and edits must never panic.
    let mut empty = Doc::new(Vec::new());
    assert_doc_matches_oracle(&empty, 0);
    assert_eq!(prev_char(b"", 0), 0);
    assert_eq!(prev_char(b"", 99), 0);
    assert_eq!(next_char(b"", 0), 0);
    assert_eq!(next_char(b"", 99), 0);
    empty.cursor = 42;
    empty.anchor = Some(99);
    assert_eq!(empty.selection(), None);
    assert_eq!(empty.selected(), b"");
    assert_eq!(empty.column(42), 0);
    assert_eq!(empty.word_bounds_at(42), (0, 0));
    assert_eq!(empty.line_bounds_at(42), (0, 0));
    empty.backspace();
    empty.delete();
    empty.delete_word_back();
    empty.delete_word_forward();
    empty.delete_to_line_start();
    empty.delete_to_line_end();
    assert_eq!(empty.cut(), Vec::<u8>::new());
    empty.move_to(Motion::PageDown(usize::MAX), false);
    empty.move_to(Motion::PageUp(usize::MAX), false);
    empty.move_to(Motion::Home, false);
    empty.move_to(Motion::Left, true);
    empty.newline();
    assert_eq!(empty.text(), b"\n");
    assert_doc_matches_oracle(&empty, 1);
    assert!(empty.undo());
    assert_eq!(empty.text(), b"");
    assert_doc_matches_oracle(&empty, 2);

    // 2. Multibyte UTF-8 with OOB cursor/anchor, mid-char offsets, and inverted replace ranges.
    let mut d = doc("aé→🔥\n  🦀b");
    let len = d.len();
    d.cursor = len + 50;
    d.anchor = Some(len + 100);
    assert_eq!(d.selection(), None);
    assert_eq!(d.column(len + 50), 4); // "  🦀b" has 4 chars
    d.move_to(Motion::Left, false);
    assert!(d.text_str().is_char_boundary(d.cursor));
    d.move_to(Motion::PageDown(usize::MAX), false);
    assert_eq!(d.cursor, d.len());
    d.move_to(Motion::PageUp(usize::MAX), false);
    assert_eq!(d.line_of(d.cursor), 0);
    assert!(d.text_str().is_char_boundary(d.cursor));
    d.move_to(Motion::PageUp(usize::MAX), false);
    assert_eq!(d.cursor, 0);

    // Inverted and out-of-bounds replace must clamp cleanly and never panic or drift.
    d.replace(999, 500, b"\nend");
    assert!(d.text().ends_with(b"\nend"));
    assert_doc_matches_oracle(&d, 3);
    assert!(d.undo());
    assert_eq!(text(&d), "aé→🔥\n  🦀b");
    assert_doc_matches_oracle(&d, 4);
    assert!(d.redo());
    assert!(d.text().ends_with(b"\nend"));
    assert_doc_matches_oracle(&d, 5);

    // 3. RichEditor::clamp_cursor & open_context_menu_at with mid-UTF-8 byte index.
    let mut ed = RichEditor::from_str("aé🔥 test", TextMode::Prose);
    ed.doc.cursor = 2; // middle of 'é' (bytes 1..3)
    ed.clamp_cursor();
    assert_eq!(ed.doc.cursor, 1);
    ed.doc.cursor = 999;
    ed.clamp_cursor();
    assert_eq!(ed.doc.cursor, ed.doc.len());
    let _ = ed.open_context_menu_at(4, false); // middle of '🔥' (bytes 3..7)
    assert!(ed.text_str().is_char_boundary(ed.doc.cursor));
}

#[test]
#[ignore]
fn bench_polish20_newline_index_speedup() {
    use core::hint::black_box;
    use std::time::Instant;

    fn bench_ns<F: FnMut()>(warmups: usize, iters: usize, mut f: F) -> f64 {
        for _ in 0..warmups { f(); }
        let mut times = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            f();
            times.push(t0.elapsed().as_nanos() as u64);
        }
        times.sort_unstable();
        times[iters / 2] as f64
    }

    // Build a 100,000-line realistic source document (~6.5 MiB).
    let line_template = b"    let score = compute_metric(node.id, stride.wrapping_mul(31));\n";
    let n_lines = 100_000usize;
    let mut buf = Vec::with_capacity(n_lines * line_template.len());
    for _ in 0..n_lines {
        buf.extend_from_slice(line_template);
    }
    let doc_bytes = buf.len();
    let d = Doc::new(buf.clone());
    assert_eq!(d.line_count(), n_lines + 1);

    let mid_off = doc_bytes / 2;
    let end_off = doc_bytes - 10;

    let pairs: &[(&str, f64, f64)] = &[
        (
            "line_count (100k lines, x100)",
            bench_ns(2, 11, || {
                let mut s = 0usize;
                for _ in 0..100 { s += oracle_line_count(black_box(d.text())); }
                black_box(s);
            }),
            bench_ns(5, 31, || {
                let mut s = 0usize;
                for _ in 0..100 { s += black_box(&d).line_count(); }
                black_box(s);
            }),
        ),
        (
            "offset_of_line(50k) (x100)",
            bench_ns(2, 11, || {
                let mut s = 0usize;
                for i in 0..100 { s += oracle_offset_of_line(black_box(d.text()), black_box(50_000 + i)); }
                black_box(s);
            }),
            bench_ns(5, 31, || {
                let mut s = 0usize;
                for i in 0..100 { s += black_box(&d).offset_of_line(black_box(50_000 + i)); }
                black_box(s);
            }),
        ),
        (
            "line_of(mid_off) (x100)",
            bench_ns(2, 11, || {
                let mut s = 0usize;
                for i in 0..100 { s += oracle_line_of(black_box(d.text()), black_box(mid_off + i)); }
                black_box(s);
            }),
            bench_ns(5, 31, || {
                let mut s = 0usize;
                for i in 0..100 { s += black_box(&d).line_of(black_box(mid_off + i)); }
                black_box(s);
            }),
        ),
        (
            "line_start(mid_off) (x100)",
            bench_ns(2, 11, || {
                let mut s = 0usize;
                for i in 0..100 { s += oracle_line_start(black_box(d.text()), black_box(mid_off + i)); }
                black_box(s);
            }),
            bench_ns(5, 31, || {
                let mut s = 0usize;
                for i in 0..100 { s += black_box(&d).line_start(black_box(mid_off + i)); }
                black_box(s);
            }),
        ),
        (
            "line_end(mid_off) (x100)",
            bench_ns(2, 11, || {
                let mut s = 0usize;
                for i in 0..100 { s += oracle_line_end(black_box(d.text()), black_box(mid_off + i)); }
                black_box(s);
            }),
            bench_ns(5, 31, || {
                let mut s = 0usize;
                for i in 0..100 { s += black_box(&d).line_end(black_box(mid_off + i)); }
                black_box(s);
            }),
        ),
        (
            "Jot 40-row viewport frame @50k/100k",
            bench_ns(2, 11, || {
                let text = black_box(d.text());
                let mut acc = oracle_line_count(text);
                let mut start = oracle_offset_of_line(text, 50_000);
                for _ in 0..40 {
                    acc += oracle_line_count(text);
                    let ls = oracle_line_start(text, start);
                    let le = oracle_line_end(text, ls);
                    acc += ls + le;
                    start = (le + 1).min(text.len());
                }
                acc += oracle_line_of(text, black_box(end_off));
                black_box(acc);
            }),
            bench_ns(5, 31, || {
                let doc = black_box(&d);
                let mut acc = doc.line_count();
                let mut start = doc.offset_of_line(50_000);
                for _ in 0..40 {
                    acc += doc.line_count();
                    let ls = doc.line_start(start);
                    let le = doc.line_end(ls);
                    acc += ls + le;
                    start = (le + 1).min(doc.len());
                }
                acc += doc.line_of(black_box(end_off));
                black_box(acc);
            }),
        ),
    ];

    std::eprintln!("=== POLISH20 B4 100k-LINE ({:.2} MiB) BEFORE -> AFTER ===", doc_bytes as f64 / (1024.0 * 1024.0));
    for &(name, before_ns, after_ns) in pairs {
        let speedup = before_ns / after_ns.max(1.0);
        std::eprintln!(
            "BENCH {:<38} BEFORE={:>10.2} us  AFTER={:>8.3} us  SPEEDUP={:>9.1}x",
            name,
            before_ns / 1000.0,
            after_ns / 1000.0,
            speedup,
        );
    }

    // 10 MiB SWAR indexing speed test (Doc::new vs naive byte scan).
    let mut ten_mib = Vec::with_capacity(10 * 1024 * 1024 + 128);
    while ten_mib.len() < 10 * 1024 * 1024 {
        ten_mib.extend_from_slice(line_template);
    }
    let naive_10m_ns = bench_ns(2, 11, || {
        black_box(oracle_newlines(black_box(&ten_mib)).len());
    });
    let swar_10m_ns = bench_ns(2, 11, || {
        let mut out = Vec::new();
        push_newlines_swar(black_box(&ten_mib), 0, &mut out);
        black_box(out.len());
    });
    std::eprintln!(
        "BENCH {:<38} BEFORE={:>10.2} us  AFTER={:>8.2} us  SPEEDUP={:>9.1}x",
        "10 MiB newline index build (SWAR)",
        naive_10m_ns / 1000.0,
        swar_10m_ns / 1000.0,
        naive_10m_ns / swar_10m_ns.max(1.0),
    );
}
