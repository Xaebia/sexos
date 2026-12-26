// SPDX-License-Identifier: GPL-3.0-only
use crate::buffer::{Buffer, Source, BLOCK};
use crate::editor::{Editor, Motion, Sel};
use crate::fuzzy;
use crate::highlight::{self, Kind, Lang};
use crate::keymap::{Command, Keymap, Keys, Lookup, Named, Press, K};
use crate::project::{self, Entry, Fs, Query, Tree};
use crate::vim::{Action, Mode, VKey, Vim};
use crate::workspace::{Tab, Tabs};
use std::boxed::Box;
use std::cell::Cell;
use std::collections::BTreeMap;
use std::rc::Rc;
use std::string::String;
use std::vec::Vec;
use std::{format, vec};

fn s(ed: &Editor) -> String { String::from_utf8(ed.text()).unwrap() }

// ---- Buffer ----

#[test]
fn buffer_matches_a_plain_vec_through_random_edits() {
    let mut model: Vec<u8> = b"hello\nworld\n".to_vec();
    let mut b = Buffer::from_bytes(&model);
    let mut seed = 12345u64;
    let mut rnd = |n: usize| { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; (seed as usize) % n.max(1) };
    for step in 0..3000 {
        let len = model.len();
        let a = rnd(len + 1);
        let e = (a + rnd(8)).min(len);
        let text: Vec<u8> = (0..rnd(6)).map(|i| if (i + step) % 5 == 0 { b'\n' } else { b'a' + (rnd(26) as u8) }).collect();
        model.splice(a..e, text.iter().copied());
        b.replace(a..e, &text);
        assert_eq!(b.len(), model.len());
        if step % 97 == 0 {
            assert_eq!(b.to_vec(), model, "step {step}");
            let nl = model.iter().filter(|c| **c == b'\n').count();
            assert_eq!(b.line_count(), Some(nl + 1));
            let at = rnd(len + 1).min(model.len());
            let want = model[..at].iter().filter(|c| **c == b'\n').count();
            assert_eq!(b.line_of(at), Some(want));
            let ln = rnd(nl + 1);
            let want_off = if ln == 0 { 0 } else { model.iter().enumerate().filter(|x| *x.1 == b'\n').nth(ln - 1).map(|x| x.0 + 1).unwrap() };
            assert_eq!(b.offset_of_line(ln), Some(want_off), "line {ln}");
        }
    }
    assert_eq!(b.to_vec(), model);
}

#[test]
fn snapshots_restore_the_text_exactly() {
    let mut b = Buffer::from_bytes(b"abc");
    let s0 = b.snapshot();
    b.insert(1, b"XYZ");
    let s1 = b.snapshot();
    b.delete(0..4);
    assert_eq!(b.to_vec(), b"bc");
    b.restore(&s1);
    assert_eq!(b.to_vec(), b"aXYZbc");
    b.restore(&s0);
    assert_eq!(b.to_vec(), b"abc");
}

/// A file that only exists as a formula, counting how many bytes were read from it.
struct Synthetic { len: usize, reads: Rc<Cell<usize>> }
fn synth_byte(i: usize) -> u8 { if i % 80 == 79 { b'\n' } else { b'a' + (i % 26) as u8 } }
impl Source for Synthetic {
    fn len(&self) -> usize { self.len }
    fn read(&self, at: usize, out: &mut [u8]) -> usize {
        let n = out.len().min(self.len.saturating_sub(at));
        for (k, o) in out[..n].iter_mut().enumerate() { *o = synth_byte(at + k); }
        self.reads.set(self.reads.get() + n);
        n
    }
}

#[test]
fn a_one_gigabyte_file_opens_jumps_to_the_end_and_edits_reading_only_a_few_blocks() {
    let reads = Rc::new(Cell::new(0));
    let len = 1usize << 30;
    let mut ed = Editor::new(Buffer::new(Box::new(Synthetic { len, reads: reads.clone() })));
    assert_eq!(reads.get(), 0, "opening reads nothing");
    ed.move_all(Motion::DocEnd, false);
    assert_eq!(ed.cursor(), len);
    ed.type_text(b"THE END");
    ed.move_all(Motion::DocStart, false);
    ed.type_text(b"START ");
    assert!(reads.get() <= 4 * BLOCK, "read {} bytes", reads.get());
    assert_eq!(ed.buf.len(), len + 13);
    assert_eq!(ed.buf.slice(0..8), b"START ab");
    assert_eq!(ed.buf.slice(len + 6..len + 13), b"THE END");
    // Line numbers are unknown until the index has seen every block, then exact.
    assert_eq!(ed.buf.line_count(), None);
    while !ed.buf.index_step(1024) {}
    assert_eq!(ed.buf.line_count(), Some(len / 80 + 1));
    ed.undo();
    assert_eq!(ed.buf.slice(0..6), b"abcdef");
}

#[test]
fn a_200_mb_file_saves_byte_for_byte() {
    let reads = Rc::new(Cell::new(0));
    let len = 200 << 20;
    let mut ed = Editor::new(Buffer::new(Box::new(Synthetic { len, reads })));
    ed.move_all(Motion::DocEnd, false);
    ed.type_text(b"\nend\n");
    // Stream it out as a save would, hashing as we go, and compare with the formula.
    let (mut h, mut n) = (0xcbf29ce484222325u64, 0usize);
    ed.buf.chunks::<()>(|c| { for b in c { h = (h ^ *b as u64).wrapping_mul(0x100000001b3); } n += c.len(); Ok(()) }).unwrap();
    let mut want = 0xcbf29ce484222325u64;
    for i in 0..len { want = (want ^ synth_byte(i) as u64).wrapping_mul(0x100000001b3); }
    for b in b"\nend\n" { want = (want ^ *b as u64).wrapping_mul(0x100000001b3); }
    assert_eq!((n, h), (len + 5, want));
}

#[test]
fn find_and_rfind_cross_block_edges() {
    let mut t = vec![b'x'; BLOCK * 3];
    t[BLOCK - 2..BLOCK + 3].copy_from_slice(b"Hello");
    t[2 * BLOCK + 10..2 * BLOCK + 15].copy_from_slice(b"hello");
    let b = Buffer::from_bytes(&t);
    assert_eq!(b.find(b"Hello", 0, false), Some(BLOCK - 2));
    assert_eq!(b.find(b"hello", 0, false), Some(2 * BLOCK + 10));
    assert_eq!(b.find(b"hello", 0, true), Some(BLOCK - 2));
    assert_eq!(b.rfind(b"hello", b.len(), true), Some(2 * BLOCK + 10));
    assert_eq!(b.rfind(b"hello", 2 * BLOCK + 10, true), Some(BLOCK - 2));
    assert_eq!(b.rfind(b"Hello", BLOCK - 2, false), None);
}

#[test]
fn characters_and_lines_handle_utf8() {
    let b = Buffer::from_bytes("aé€😀\nz".as_bytes());
    assert_eq!(b.next_char(1), 3);
    assert_eq!(b.next_char(3), 6);
    assert_eq!(b.next_char(6), 10);
    assert_eq!(b.prev_char(10), 6);
    assert_eq!(b.prev_char(6), 3);
    assert_eq!(b.column(10), 4);
    assert_eq!(b.at_column(11, 5), 12);
    assert_eq!(b.char_at(6), Some('😀'));
}

// ---- Editor ----

#[test]
fn several_cursors_type_and_delete_together() {
    let mut ed = Editor::from_bytes(b"one\ntwo\nthree\n");
    ed.add_cursor(true);
    ed.add_cursor(true);
    assert_eq!(ed.sels.len(), 3);
    ed.type_text(b"> ");
    assert_eq!(s(&ed), "> one\n> two\n> three\n");
    ed.move_all(Motion::End, false);
    ed.type_text(b";");
    assert_eq!(s(&ed), "> one;\n> two;\n> three;\n");
    ed.backspace();
    ed.backspace();
    assert_eq!(s(&ed), "> on\n> tw\n> thre\n");
    ed.undo();
    assert_eq!(s(&ed), "> one;\n> two;\n> three;\n");
    ed.collapse();
    assert_eq!(ed.sels.len(), 1);
}

#[test]
fn ctrl_d_selects_the_word_then_each_next_occurrence() {
    let mut ed = Editor::from_bytes(b"let foo = foo + bar(foo);");
    ed.set_cursor(5);
    assert!(ed.add_next_occurrence());
    assert_eq!(ed.selected(&ed.primary_sel()), b"foo");
    assert!(ed.add_next_occurrence());
    assert!(ed.add_next_occurrence());
    assert!(!ed.add_next_occurrence());
    assert_eq!(ed.sels.len(), 3);
    ed.type_text(b"x");
    assert_eq!(s(&ed), "let x = x + bar(x);");
}

#[test]
fn ctrl_d_skips_selected_hits_after_wrapping() {
    let mut ed = Editor::from_bytes(b"foo foo foo foo\n");
    ed.set_cursor(9); // third word
    for expected in 1..=4 {
        assert!(ed.add_next_occurrence());
        assert_eq!(ed.sels.len(), expected);
    }
    assert!(!ed.add_next_occurrence());
    ed.type_text(b"bar");
    assert_eq!(s(&ed), "bar bar bar bar\n");
    ed.undo();
    assert_eq!(s(&ed), "foo foo foo foo\n");
}

#[test]
fn select_all_occurrences_and_paste_one_line_per_cursor() {
    let mut ed = Editor::from_bytes(b"a1 a2 a3");
    ed.set_selection(0, 1);
    assert_eq!(ed.select_all_occurrences(), 3);
    ed.paste(b"X\nY\nZ", false);
    assert_eq!(s(&ed), "X1 Y2 Z3");
}

#[test]
fn column_selection_with_shift_extends_every_line() {
    let mut ed = Editor::from_bytes(b"abcd\nefgh\nijkl\n");
    ed.set_selection(1, 3);
    ed.add_cursor(true);
    ed.add_cursor(true);
    let picked: Vec<Vec<u8>> = ed.sels.iter().map(|x| ed.selected(x)).collect();
    assert_eq!(picked, vec![b"bc".to_vec(), b"fg".to_vec(), b"jk".to_vec()]);
    ed.delete_forward();
    assert_eq!(s(&ed), "ad\neh\nil\n");
}

#[test]
fn split_selection_into_lines() {
    let mut ed = Editor::from_bytes(b"aa\nbb\ncc");
    ed.select_all();
    ed.split_into_lines();
    assert_eq!(ed.sels.len(), 3);
    ed.move_all(Motion::End, false);
    ed.type_text(b",");
    assert_eq!(s(&ed), "aa,\nbb,\ncc,");
}

#[test]
fn line_commands() {
    let mut ed = Editor::from_bytes(b"fn a() {\n    x();\n}\n");
    ed.set_cursor(10);
    ed.toggle_comment(b"//");
    assert_eq!(s(&ed), "fn a() {\n    // x();\n}\n");
    ed.toggle_comment(b"//");
    assert_eq!(s(&ed), "fn a() {\n    x();\n}\n");
    ed.duplicate_lines();
    assert_eq!(s(&ed), "fn a() {\n    x();\n    x();\n}\n");
    ed.delete_lines();
    assert_eq!(s(&ed), "fn a() {\n    x();\n}\n");
    ed.set_cursor(10);
    ed.move_lines(false);
    assert_eq!(s(&ed), "    x();\nfn a() {\n}\n");
    ed.move_lines(true);
    assert_eq!(s(&ed), "fn a() {\n    x();\n}\n");
    ed.outdent_lines();
    assert_eq!(s(&ed), "fn a() {\nx();\n}\n");
    ed.indent_lines();
    assert_eq!(s(&ed), "fn a() {\n    x();\n}\n");
    ed.set_cursor(0);
    ed.join_lines();
    assert_eq!(s(&ed), "fn a() { x();\n}\n");
}

#[test]
fn enter_keeps_indent_and_typing_undoes_as_one_step() {
    let mut ed = Editor::from_bytes(b"    let a;");
    ed.move_all(Motion::DocEnd, false);
    ed.type_text(b"\n");
    for c in b"let b;" { ed.type_text(&[*c]); }
    assert_eq!(s(&ed), "    let a;\n    let b;");
    ed.undo();
    assert_eq!(s(&ed), "    let a;\n    ");
    ed.undo();
    assert_eq!(s(&ed), "    let a;");
    ed.redo();
    ed.redo();
    assert_eq!(s(&ed), "    let a;\n    let b;");
    assert!(ed.modified());
}

#[test]
fn copy_without_selection_copies_the_line_and_pastes_it_above() {
    let mut ed = Editor::from_bytes(b"one\ntwo\n");
    ed.set_cursor(5);
    let (t, whole) = ed.copy();
    assert_eq!((t.as_slice(), whole), (&b"two\n"[..], true));
    ed.set_cursor(1);
    ed.paste(&t, whole);
    assert_eq!(s(&ed), "two\none\ntwo\n");
}

#[test]
fn word_motions_and_smart_home() {
    let mut ed = Editor::from_bytes(b"  foo.bar baz");
    ed.move_all(Motion::End, false);
    ed.move_all(Motion::WordLeft, false);
    assert_eq!(ed.cursor(), 10);
    ed.move_all(Motion::WordLeft, false);
    assert_eq!(ed.cursor(), 6);
    ed.move_all(Motion::Home, false);
    assert_eq!(ed.cursor(), 2);
    ed.move_all(Motion::Home, false);
    assert_eq!(ed.cursor(), 0);
    ed.move_all(Motion::WordRight, true);
    assert_eq!(ed.primary_sel(), Sel { anchor: 0, head: 2, col: None });
}

// ---- Vim ----

fn vim(text: &str, at: usize, keys: &str) -> (Editor, Vim) {
    let mut ed = Editor::from_bytes(text.as_bytes());
    ed.set_cursor(at);
    let mut v = Vim::new();
    feed(&mut v, &mut ed, keys);
    (ed, v)
}
/// Keys as Vim writes them: <Esc>, <CR>, <C-r>, <BS>.
fn feed(v: &mut Vim, ed: &mut Editor, keys: &str) -> Vec<Action> {
    let mut acts = Vec::new();
    let mut rest = keys;
    while !rest.is_empty() {
        let (k, n) = if let Some(r) = rest.strip_prefix("<Esc>") { (VKey::Esc, keys.len() - r.len()) }
            else if let Some(r) = rest.strip_prefix("<CR>") { (VKey::Enter, keys.len() - r.len()) }
            else if let Some(r) = rest.strip_prefix("<BS>") { (VKey::Backspace, keys.len() - r.len()) }
            else if rest.starts_with("<C-") { let c = rest.chars().nth(3).unwrap(); (VKey::Ctrl(c), keys.len() - rest.len() + 5) }
            else { let c = rest.chars().next().unwrap(); (VKey::Char(c), keys.len() - rest.len() + c.len_utf8()) };
        let a = v.key(ed, k);
        if a != Action::None { acts.push(a); }
        rest = &keys[n..];
    }
    acts
}

#[test]
fn vim_dd_deletes_a_line_and_p_puts_it_back() {
    let (ed, _) = vim("one\ntwo\nthree\n", 5, "dd");
    assert_eq!(s(&ed), "one\nthree\n");
    let (ed, _) = vim("one\ntwo\nthree\n", 0, "ddp");
    assert_eq!(s(&ed), "two\none\nthree\n");
    let (ed, _) = vim("one\ntwo\nthree", 9, "dd");
    assert_eq!(s(&ed), "one\ntwo");
    let (ed, _) = vim("a\nb\nc\nd\n", 0, "2dd");
    assert_eq!(s(&ed), "c\nd\n");
    let (ed, _) = vim("a\nb\nc\nd\n", 2, "yyjp");
    assert_eq!(s(&ed), "a\nb\nc\nb\nd\n");
}

#[test]
fn vim_operators_with_motions_and_text_objects() {
    assert_eq!(s(&vim("foo bar baz", 0, "dw").0), "bar baz");
    assert_eq!(s(&vim("foo bar baz", 0, "d2w").0), "baz");
    assert_eq!(s(&vim("foo bar baz", 4, "cwXY<Esc>").0), "foo XY baz");
    assert_eq!(s(&vim("foo bar baz", 5, "ciwQ<Esc>").0), "foo Q baz");
    assert_eq!(s(&vim("foo bar baz", 5, "daw").0), "foo baz");
    assert_eq!(s(&vim("call(a, b)", 6, "di(").0), "call()");
    assert_eq!(s(&vim("x = \"hello\";", 6, "ci\"bye<Esc>").0), "x = \"bye\";");
    assert_eq!(s(&vim("abc def", 1, "D").0), "a");
    assert_eq!(s(&vim("abc def", 0, "x").0), "bc def");
    assert_eq!(s(&vim("abc def", 0, "3x").0), " def");
    assert_eq!(s(&vim("a,b,c", 0, "dt,").0), ",b,c");
    assert_eq!(s(&vim("a,b,c", 0, "df,").0), "b,c");
    assert_eq!(s(&vim("one two", 0, "de").0), " two");
    assert_eq!(s(&vim("one two", 4, "d0").0), "two");
    assert_eq!(s(&vim("x\n    y\n", 0, ">>").0), "    x\n    y\n");
    assert_eq!(s(&vim("    x\n", 4, "<<").0), "x\n");
}

#[test]
fn vim_insert_commands_and_dot_repeat() {
    assert_eq!(s(&vim("ab", 0, "ix<Esc>").0), "xab");
    assert_eq!(s(&vim("ab", 0, "ax<Esc>").0), "axb");
    assert_eq!(s(&vim("  ab", 3, "I-<Esc>").0), "  -ab");
    assert_eq!(s(&vim("ab", 0, "A;<Esc>").0), "ab;");
    assert_eq!(s(&vim("  ab", 0, "onew<Esc>").0), "  ab\n  new");
    assert_eq!(s(&vim("ab", 0, "Onew<Esc>").0), "new\nab");
    assert_eq!(s(&vim("a b c d", 0, "x..").0), " c d");
    assert_eq!(s(&vim("one\ntwo\nthree\n", 0, "A!<Esc>j.j.").0), "one!\ntwo!\nthree!\n");
    assert_eq!(s(&vim("foo foo foo", 0, "cwbar<Esc>w.w.").0), "bar bar bar");
    assert_eq!(s(&vim("a\nb\nc\n", 0, "dd.").0), "c\n");
}

#[test]
fn vim_undo_takes_a_whole_change() {
    let (ed, _) = vim("foo bar", 0, "cwhello<Esc>u");
    assert_eq!(s(&ed), "foo bar");
    let (ed, _) = vim("foo bar", 0, "cwhello<Esc>u<C-r>");
    assert_eq!(s(&ed), "hello bar");
}

#[test]
fn vim_motions_counts_and_finds() {
    let (ed, _) = vim("one two three four", 0, "2w");
    assert_eq!(ed.cursor(), 8);
    let (ed, _) = vim("one two three four", 0, "$");
    assert_eq!(ed.cursor(), 17);
    let (ed, _) = vim("one two three four", 17, "b0");
    assert_eq!(ed.cursor(), 0);
    let (ed, _) = vim("a\nb\nc\nd\n", 0, "G");
    assert_eq!(ed.cursor(), 8);
    let (ed, _) = vim("a\nb\nc\nd\n", 6, "gg");
    assert_eq!(ed.cursor(), 0);
    let (ed, _) = vim("a\nb\nc\nd\n", 0, "3G");
    assert_eq!(ed.cursor(), 4);
    let (ed, _) = vim("a.b.c.d", 0, "f.;;");
    assert_eq!(ed.cursor(), 5);
    let (ed, _) = vim("a.b.c.d", 6, "F.;");
    assert_eq!(ed.cursor(), 3);
    let (ed, _) = vim("f(a[b]c)", 1, "%");
    assert_eq!(ed.cursor(), 7);
    let (ed, _) = vim("abc\nabcdef\nab", 2, "jj");
    assert_eq!(ed.cursor(), 12, "j clamps to the line's last char");
}

#[test]
fn vim_visual_modes() {
    assert_eq!(s(&vim("hello world", 0, "vllld").0), "o world");
    assert_eq!(s(&vim("hello world", 0, "veyP").0), "hellohello world");
    assert_eq!(s(&vim("a\nb\nc\n", 0, "Vjd").0), "c\n");
    assert_eq!(s(&vim("abc", 0, "vlU").0), "ABc");
    assert_eq!(s(&vim("one\ntwo\n", 0, "Vj>").0), "    one\n    two\n");
    // Ctrl+V then j makes a cursor per line; I types on each.
    assert_eq!(s(&vim("ab\ncd\nef\n", 0, "<C-v>jjI# <Esc>").0), "# ab\n# cd\n# ef\n");
}

#[test]
fn vim_search_and_ex_commands() {
    let (ed, _) = vim("alpha beta alpha gamma", 0, "/alpha<CR>");
    assert_eq!(ed.cursor(), 11);
    let (ed, _) = vim("alpha beta alpha gamma", 0, "/alpha<CR>n");
    assert_eq!(ed.cursor(), 0);
    let (ed, _) = vim("ab ab ab", 0, "*");
    assert_eq!(ed.cursor(), 3);
    let (ed, _) = vim("a b a\na\n", 0, ":%s/a/X/g<CR>");
    assert_eq!(s(&ed), "X b X\nX\n");
    let (ed, _) = vim("a b a\na\n", 0, ":s/a/X/<CR>");
    assert_eq!(s(&ed), "X b a\na\n");
    let (ed, _) = vim("1\n2\n3\n", 0, ":3<CR>");
    assert_eq!(ed.cursor(), 4);
    let mut ed = Editor::from_bytes(b"x");
    let mut v = Vim::new();
    assert_eq!(feed(&mut v, &mut ed, ":w<CR>"), vec![Action::Save]);
    assert_eq!(feed(&mut v, &mut ed, ":wq<CR>"), vec![Action::SaveQuit]);
    feed(&mut v, &mut ed, "x");
    assert!(matches!(feed(&mut v, &mut ed, ":q<CR>")[0], Action::Message(_)));
    assert_eq!(feed(&mut v, &mut ed, ":q!<CR>"), vec![Action::ForceQuit]);
    assert_eq!(v.mode, Mode::Normal);
}

#[test]
fn vim_works_with_several_cursors() {
    let mut ed = Editor::from_bytes(b"foo 1\nfoo 2\nfoo 3\n");
    ed.add_cursor(true);
    ed.add_cursor(true);
    let mut v = Vim::new();
    feed(&mut v, &mut ed, "cwbar<Esc>");
    assert_eq!(s(&ed), "bar 1\nbar 2\nbar 3\n");
    feed(&mut v, &mut ed, "A!<Esc>");
    assert_eq!(s(&ed), "bar 1!\nbar 2!\nbar 3!\n");
}

// ---- Keymaps ----

#[test]
fn vscode_and_emacs_keys() {
    let mut k = Keys::default();
    assert_eq!(k.lookup(Keymap::VsCode, Press::ctrl_shift('p')), Lookup::Run(Command::Palette));
    assert_eq!(k.lookup(Keymap::VsCode, Press::ctrl('d')), Lookup::Run(Command::AddNextOccurrence));
    assert_eq!(k.lookup(Keymap::VsCode, Press { k: K::Named(Named::Down), ctrl: true, shift: true, alt: false }), Lookup::Run(Command::AddCursorBelow));
    assert_eq!(k.lookup(Keymap::Emacs, Press::ctrl('x')), Lookup::Pending);
    assert_eq!(k.lookup(Keymap::Emacs, Press::ctrl('s')), Lookup::Run(Command::Save));
    assert_eq!(k.lookup(Keymap::Emacs, Press::ctrl('s')), Lookup::Run(Command::Find));
    assert_eq!(k.lookup(Keymap::Emacs, Press::named(Named::Esc)), Lookup::Pending);
    assert_eq!(k.lookup(Keymap::Emacs, Press::ch('x')), Lookup::Run(Command::Palette));
    assert_eq!(k.lookup(Keymap::Emacs, Press::ctrl_shift('p')), Lookup::Run(Command::Palette));
    // Every command has a palette name, and names are unique.
    let mut names: Vec<&str> = Command::ALL.iter().map(|c| c.name()).collect();
    names.sort();
    let n = names.len();
    names.dedup();
    assert_eq!(names.len(), n);
}

// ---- Fuzzy ----

#[test]
fn fuzzy_prefers_file_names_word_starts_and_runs() {
    let files = ["src/main.rs", "src/buffer.rs", "crates/quil-core/src/buffer.rs", "docs/build.md", "apps/quil/src/main.rs", "README.md"];
    let r = fuzzy::rank("buf", &files, 10);
    assert_eq!(files[r[0].0], "src/buffer.rs");
    let r = fuzzy::rank("qmain", &files, 10);
    assert_eq!(files[r[0].0], "apps/quil/src/main.rs");
    assert!(fuzzy::score("xyz", b"src/main.rs").is_none());
    let cmds: Vec<&str> = Command::ALL.iter().map(|c| c.name()).collect();
    let r = fuzzy::rank("togcom", &cmds, 3);
    assert_eq!(cmds[r[0].0], "Edit: Toggle Line Comment");
    let r = fuzzy::rank("save", &cmds, 3);
    assert_eq!(cmds[r[0].0], "File: Save");
    let (_, pos) = fuzzy::score("mr", b"main.rs").unwrap();
    assert_eq!(pos, vec![0, 5]);
}

// ---- Project ----

#[derive(Default)]
struct MemFs { files: BTreeMap<Vec<u8>, Vec<u8>> }
impl Fs for MemFs {
    fn list(&mut self, path: &[u8]) -> Option<Vec<Entry>> {
        let prefix = if path.is_empty() { Vec::new() } else { let mut p = path.to_vec(); p.push(b'/'); p };
        let mut seen = BTreeMap::new();
        for (k, v) in &self.files {
            if !k.starts_with(&prefix) { continue; }
            let rest = &k[prefix.len()..];
            match rest.iter().position(|b| *b == b'/') {
                Some(i) => { seen.insert(rest[..i].to_vec(), (true, 0)); }
                None => { seen.insert(rest.to_vec(), (false, v.len() as u64)); }
            }
        }
        if seen.is_empty() && !path.is_empty() { return None; }
        Some(seen.into_iter().map(|(name, (dir, size))| Entry { name, dir, size }).collect())
    }
    fn read(&mut self, path: &[u8]) -> Option<Vec<u8>> { self.files.get(path).cloned() }
    fn write(&mut self, path: &[u8], data: &[u8]) -> bool { self.files.insert(path.to_vec(), data.to_vec()); true }
}

fn sample() -> MemFs {
    let mut fs = MemFs::default();
    for (p, t) in [("proj/src/main.rs", "fn main() {\n    hello();\n}\n"), ("proj/src/lib.rs", "pub fn hello() {}\n// Hello again\n"),
                   ("proj/README.md", "Say hello.\n"), ("proj/target/debug/out", "hello build output\n"), ("proj/.git/HEAD", "hello\n"),
                   ("proj/bin.dat", "hello\0binary")] {
        fs.files.insert(p.as_bytes().to_vec(), t.as_bytes().to_vec());
    }
    fs
}

#[test]
fn project_walk_skips_build_and_vcs_folders() {
    let mut fs = sample();
    let files: Vec<String> = project::walk(&mut fs, b"proj", 100).into_iter().map(|(p, _)| String::from_utf8(p).unwrap()).collect();
    assert_eq!(files, vec!["README.md", "bin.dat", "src/lib.rs", "src/main.rs"]);
}

#[test]
fn project_search_and_replace() {
    let mut fs = sample();
    let q = Query { needle: b"hello".to_vec(), fold_case: false, whole_word: true };
    let (hits, _) = project::search(&mut fs, b"proj", &q, 100);
    let got: Vec<(String, usize, usize)> = hits.iter().map(|h| (String::from_utf8(h.path.clone()).unwrap(), h.line, h.col)).collect();
    assert_eq!(got, vec![("README.md".into(), 0, 4), ("src/lib.rs".into(), 0, 7), ("src/main.rs".into(), 1, 4)]);
    let q2 = Query { needle: b"hello".to_vec(), fold_case: true, whole_word: false };
    assert_eq!(project::search(&mut fs, b"proj", &q2, 100).0.len(), 4);
    let (files, n) = project::replace_all(&mut fs, b"proj", &q, b"greet");
    assert_eq!((files, n), (3, 3));
    assert_eq!(fs.files[&b"proj/src/main.rs"[..]], b"fn main() {\n    greet();\n}\n");
    assert_eq!(fs.files[&b"proj/target/debug/out"[..]], b"hello build output\n");
}

#[test]
fn project_search_covers_ten_thousand_files_in_under_a_second() {
    let mut fs = MemFs::default();
    for i in 0..10_000 {
        let body = format!("// file {i}\nfn f{i}() -> u32 {{ {i} }}\n{}", if i % 1000 == 7 { "let needle_here = 1;\n" } else { "" });
        fs.files.insert(format!("p/m{}/f{i}.rs", i % 50).into_bytes(), body.into_bytes());
    }
    let t = std::time::Instant::now();
    let (hits, read) = project::search(&mut fs, b"p", &Query { needle: b"needle_here".to_vec(), ..Query::default() }, 1000);
    let took = t.elapsed();
    assert_eq!((hits.len(), read), (10, 10_000));
    assert!(took.as_millis() < 1000, "took {took:?}");
    let names: Vec<Vec<u8>> = project::walk(&mut fs, b"p", 20_000).into_iter().map(|x| x.0).collect();
    let t = std::time::Instant::now();
    let r = fuzzy::rank("m7f1007", &names, 20);
    assert!(t.elapsed().as_millis() < 1000);
    assert_eq!(names[r[0].0], b"m7/f1007.rs");
}

#[test]
fn file_tree_opens_folders_and_reveals_files() {
    let mut fs = sample();
    let mut t = Tree::new(b"proj");
    t.refresh(&mut fs);
    let names: Vec<&[u8]> = t.rows.iter().map(|r| &r.name[..]).collect();
    assert_eq!(names, vec![&b"src"[..], b"target", b"bin.dat", b"README.md"]);
    t.selected = 0;
    assert_eq!(t.activate(&mut fs), None);
    assert_eq!(t.rows.len(), 6);
    t.down();
    assert_eq!(t.activate(&mut fs), Some(b"src/lib.rs".to_vec()));
    let mut t2 = Tree::new(b"proj");
    t2.reveal(&mut fs, b"target/debug/out");
    assert_eq!(t2.rows[t2.selected].path, b"target/debug/out");
}

// ---- Highlight and tabs ----

#[test]
fn highlighting_marks_keywords_strings_and_block_comments() {
    let mut out = Vec::new();
    let cont = highlight::line(Lang::Rust, b"let s = \"hi\"; /* start", false, &mut out);
    assert!(cont);
    assert_eq!(out[0], (0, 3, Kind::Keyword));
    assert!(out.contains(&(8, 12, Kind::String)));
    let cont = highlight::line(Lang::Rust, b"end */ fn", true, &mut out);
    assert!(!cont);
    assert_eq!(out[0], (0, 6, Kind::Comment));
    assert_eq!(out[1], (7, 9, Kind::Keyword));
    highlight::line(Lang::Python, b"def f(): # note", false, &mut out);
    assert_eq!(out[0], (0, 3, Kind::Keyword));
    assert_eq!(*out.last().unwrap(), (9, 15, Kind::Comment));
    assert_eq!(Lang::from_path(b"a/b.rs"), Lang::Rust);
}

#[test]
fn rust_inline_raw_strings_keep_comment_markers_inside_string() {
    let text = b"let a = r#\"// note\"#; let b = br##\"/* note */\"##;";
    let mut out = Vec::new();
    assert!(!highlight::line(Lang::Rust, text, false, &mut out));
    for token in [b"r#\"// note\"#".as_slice(), b"br##\"/* note */\"##".as_slice()] {
        let start = text.windows(token.len()).position(|part| part == token).unwrap();
        assert!(out.contains(&(start, start + token.len(), Kind::String)));
    }
    assert!(!out.iter().any(|(_, _, kind)| *kind == Kind::Comment));
    highlight::line(Lang::Rust, b"let read = 1;", false, &mut out);
    assert!(!out.iter().any(|(_, _, kind)| *kind == Kind::String));
}

#[test]
fn rust_multiline_raw_string_carries_hash_delimiter_across_lines() {
    let mut out = Vec::new();
    let state = highlight::line_state(Lang::Rust, b"let text = br##\" // /*", highlight::State::Normal, &mut out);
    assert_eq!(state, highlight::State::RustRawString(2));
    assert_eq!(*out.last().unwrap(), (11, 22, Kind::String));
    let state = highlight::line_state(Lang::Rust, b"fn fake() {} \"# still raw", state, &mut out);
    assert_eq!(state, highlight::State::RustRawString(2));
    assert_eq!(out, [(0, b"fn fake() {} \"# still raw".len(), Kind::String)]);
    let state = highlight::line_state(Lang::Rust, b"close\"##; fn real() {}", state, &mut out);
    assert_eq!(state, highlight::State::Normal);
    assert_eq!(out[0], (0, 8, Kind::String));
    assert!(out.contains(&(10, 12, Kind::Keyword)));
    let state = highlight::line_state(Lang::Rust, b"// comment", state, &mut out);
    assert_eq!(state, highlight::State::Normal);
    assert_eq!(out, [(0, 10, Kind::Comment)]);
}

#[test]
fn syntax_state_survives_scroll_and_invalidates_after_edit() {
    fn line_at(bytes: &[u8], line: usize) -> usize {
        bytes.iter().enumerate().filter(|(_, byte)| **byte == b'\n').nth(line - 1).unwrap().0 + 1
    }
    let mut text = b"let s = br##\"begin\n".to_vec();
    for _ in 0..40_000 { text.extend_from_slice(b"raw body\n"); }
    text.extend_from_slice(b"end\"##; fn real() {}\n");
    let mut tab = Tab::new(b"a.rs", Editor::from_bytes(&text));
    tab.top = line_at(&text, 39_999);
    assert_eq!(tab.syntax_state_at_top(), crate::workspace::SyntaxAt::Pending);
    let mut state = crate::workspace::SyntaxAt::Pending;
    for _ in 0..12 {
        state = tab.syntax_state_at_top();
        if matches!(state, crate::workspace::SyntaxAt::Ready(_)) { break; }
    }
    assert_eq!(state, crate::workspace::SyntaxAt::Ready(highlight::State::RustRawString(2)));
    tab.scroll(1);
    assert_eq!(tab.syntax_state_at_top(), crate::workspace::SyntaxAt::Ready(highlight::State::RustRawString(2)));
    tab.ed.set_cursor(0);
    tab.ed.type_text(b"// ");
    tab.top = line_at(&tab.ed.text(), 40_000);
    let mut after_edit = crate::workspace::SyntaxAt::Pending;
    for _ in 0..12 {
        after_edit = tab.syntax_state_at_top();
        if !matches!(after_edit, crate::workspace::SyntaxAt::Pending) { break; }
    }
    assert_eq!(after_edit, crate::workspace::SyntaxAt::Ready(highlight::State::Normal));
}

#[test]
fn syntax_scan_sees_raw_openers_past_drawn_columns() {
    let mut text = vec![b' '; 5000];
    text.extend_from_slice(b"br##\"begin\nbody\nend\"##\n");
    let mut tab = Tab::new(b"a.rs", Editor::from_bytes(&text));
    tab.top = text.iter().position(|byte| *byte == b'\n').unwrap() + 1;
    assert_eq!(tab.syntax_state_at_top(), crate::workspace::SyntaxAt::Ready(highlight::State::RustRawString(2)));
}

#[test]
fn syntax_scan_reports_unavailable_for_oversized_line() {
    let mut text = vec![b' '; crate::workspace::SYNTAX_LINE_MAX + 1];
    text.extend_from_slice(b"\nfn real() {}\n");
    let mut tab = Tab::new(b"a.rs", Editor::from_bytes(&text));
    tab.top = crate::workspace::SYNTAX_LINE_MAX + 2;
    assert_eq!(tab.syntax_state_at_top(), crate::workspace::SyntaxAt::Unavailable);
    assert!(!tab.syntax_pending);
}

#[test]
fn python_inline_f_string_prefixes_are_colored_with_the_string() {
    let text = b"label = f\"#value\"; path = rf'//name'; other = Fr\"ok\"";
    let mut out = Vec::new();
    assert!(!highlight::line(Lang::Python, text, false, &mut out));
    for token in [b"f\"#value\"".as_slice(), b"rf'//name'".as_slice(), b"Fr\"ok\"".as_slice()] {
        let start = text.windows(token.len()).position(|part| part == token).unwrap();
        assert!(out.contains(&(start, start + token.len(), Kind::String)));
    }
    assert!(!out.iter().any(|(_, _, kind)| *kind == Kind::Comment));
    highlight::line(Lang::Python, b"format = 1", false, &mut out);
    assert!(!out.iter().any(|(_, _, kind)| *kind == Kind::String));
}

#[test]
fn python_f_string_colors_simple_references() {
    let text = b"label = f\"Hello {name}, {True}!\"";
    let mut out = Vec::new();
    assert!(!highlight::line(Lang::Python, text, false, &mut out));
    for (token, kind) in [(b"name".as_slice(), Kind::Plain), (b"True".as_slice(), Kind::Keyword)] {
        let start = text.windows(token.len()).position(|part| part == token).unwrap();
        assert!(out.contains(&(start, start + token.len(), kind)));
        assert!(out.contains(&(start - 1, start, Kind::Punct)));
        assert!(out.contains(&(start + token.len(), start + token.len() + 1, Kind::Punct)));
    }
    for fallback in [b"f\"{{name}}\"".as_slice(), b"f\"{person.name}\"".as_slice()] {
        highlight::line(Lang::Python, fallback, false, &mut out);
        assert_eq!(out, vec![(0, fallback.len(), Kind::String)]);
    }
}

#[test]
fn js_inline_template_colors_simple_identifier_substitutions() {
    let text = b"const greeting = `Hello ${name}, ${this}!`;";
    let mut out = Vec::new();
    assert!(!highlight::line(Lang::Js, text, false, &mut out));
    let name = text.windows(4).position(|part| part == b"name").unwrap();
    let this = text.windows(4).position(|part| part == b"this").unwrap();
    assert!(out.contains(&(name, name + 4, Kind::Plain)));
    assert!(out.contains(&(this, this + 4, Kind::Keyword)));
    assert!(out.contains(&(name - 2, name, Kind::Punct)));
    assert!(out.contains(&(name + 4, name + 5, Kind::Punct)));
    let escaped = b"const s = `\\${name}`;";
    highlight::line(Lang::Js, escaped, false, &mut out);
    let ticks: Vec<usize> = escaped.iter().enumerate().filter_map(|(i, b)| (*b == b'`').then_some(i)).collect();
    assert!(out.contains(&(ticks[0], ticks[1] + 1, Kind::String)));
    let complex = b"const s = `${person.name}`;";
    highlight::line(Lang::Js, complex, false, &mut out);
    let ticks: Vec<usize> = complex.iter().enumerate().filter_map(|(i, b)| (*b == b'`').then_some(i)).collect();
    assert!(out.contains(&(ticks[0], ticks[1] + 1, Kind::String)));
}

#[test]
fn tabs_open_close_and_cycle() {
    let mut t = Tabs::default();
    t.add(Tab::new(b"a.rs", Editor::from_bytes(b"a")));
    t.add(Tab::new(b"b.rs", Editor::from_bytes(b"b")));
    t.add(Tab::new(b"c.rs", Editor::from_bytes(b"c")));
    assert_eq!(t.active, 2);
    assert_eq!(t.find(b"a.rs"), Some(0));
    t.next();
    assert_eq!(t.active, 0);
    t.prev();
    t.close(2);
    assert_eq!(t.active, 1);
    assert_eq!(t.current().unwrap().name(), b"b.rs");
    t.shift(false);
    assert_eq!(t.list[0].name(), b"b.rs");
}

#[test]
fn view_follows_the_cursor() {
    let text: String = (0..100).map(|i| format!("line {i}\n")).collect();
    let mut tab = Tab::new(b"x.txt", Editor::from_bytes(text.as_bytes()));
    tab.ed.set_cursor(tab.ed.buf.offset_of_line(50).unwrap());
    tab.follow(10);
    assert_eq!(tab.ed.buf.line_of(tab.top), Some(41));
    tab.ed.set_cursor(0);
    tab.follow(10);
    assert_eq!(tab.top, 0);
}

#[test]
fn word_line_selection_and_line_delete_helpers() {
    let mut ed = Editor::from_bytes(b"first\n  alpha beta gamma\nthird");
    ed.select_word_at(10);
    assert_eq!(ed.selected(&ed.primary_sel()), b"alpha");

    ed.select_line_at(10);
    assert_eq!(ed.selected(&ed.primary_sel()), b"  alpha beta gamma");

    ed.set_cursor(14);
    ed.move_all(Motion::LineStart, false);
    assert_eq!(ed.cursor(), 6);

    ed.set_cursor(14);
    ed.delete_word_forward();
    assert_eq!(ed.text(), b"first\n  alpha gamma\nthird");

    ed.set_cursor(14);
    ed.delete_to_line_start();
    assert_eq!(ed.text(), b"first\ngamma\nthird");
}

#[test]
fn kde_keys_are_kates() {
    let mut k = Keys::default();
    let run = |k: &mut Keys, p| k.lookup(Keymap::Kde, p);
    assert_eq!(run(&mut k, Press::ctrl('r')), Lookup::Run(Command::Replace));
    assert_eq!(run(&mut k, Press::ctrl('g')), Lookup::Run(Command::GotoLine));
    assert_eq!(run(&mut k, Press::ctrl('d')), Lookup::Run(Command::ToggleComment));
    assert_eq!(run(&mut k, Press::ctrl_shift('z')), Lookup::Run(Command::Redo));
    assert_eq!(run(&mut k, Press::ctrl('y')), Lookup::Unbound);
    assert_eq!(run(&mut k, Press::ctrl_alt('i')), Lookup::Run(Command::Palette));
    assert_eq!(run(&mut k, Press::key(Named::Down, true, false, true)), Lookup::Run(Command::DuplicateLine));
    assert_eq!(run(&mut k, Press::key(Named::Down, false, true, true)), Lookup::Run(Command::AddCursorBelow));
    // Ctrl+Shift+Home selects to the top, so it is not a command.
    assert_eq!(run(&mut k, Press::key(Named::Home, true, true, false)), Lookup::Unbound);
    assert_eq!(run(&mut k, Press::ctrl('=')), Lookup::Run(Command::ZoomIn));
    assert_eq!(crate::keymap::describe(Keys::binding(Keymap::Kde, Command::Palette).unwrap()), "Ctrl+Alt+I");
    assert_eq!(crate::keymap::describe(Press::key(Named::F(3), false, true, false)), "Shift+F3");
}

#[test]
fn gitignore_and_zero_alloc_case_insensitive_search_work() {
    let mut fs = MemFs::default();
    fs.files.insert(b"ws/.gitignore".to_vec(), b"# logs\n*.log\n!keep.log\nbuild/\n".to_vec());
    fs.files.insert(b"ws/src/main.rs".to_vec(), b"pub fn HelloWorld() {}\nfn hello() {}\n".to_vec());
    fs.files.insert(b"ws/debug.log".to_vec(), b"helloworld\n".to_vec());
    fs.files.insert(b"ws/keep.log".to_vec(), b"HelloWorld\n".to_vec());
    fs.files.insert(b"ws/build/gen.rs".to_vec(), b"HelloWorld\n".to_vec());

    let files: Vec<Vec<u8>> = project::walk(&mut fs, b"ws", 100).into_iter().map(|(p, _)| p).collect();
    assert!(files.contains(&b"src/main.rs".to_vec()));
    assert!(files.contains(&b"keep.log".to_vec()));
    assert!(!files.contains(&b"debug.log".to_vec()));
    assert!(!files.contains(&b"build/gen.rs".to_vec()));

    let q = Query { needle: b"helloworld".to_vec(), fold_case: true, whole_word: true };
    let (hits, read) = project::search_filtered(&mut fs, b"ws", &q, Some(b"*.rs"), 50);
    assert_eq!(read, 1);
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].path, b"src/main.rs");
    assert_eq!(hits[0].line, 0);

    let overlap = project::matches(b"aAaAa", &Query { needle: b"aa".to_vec(), fold_case: true, whole_word: false });
    assert_eq!(overlap, [0, 2]);
}

#[test]
fn workspace_symbol_index_ranks_and_updates_incrementally() {
    use crate::index::{DiagnosticsStore, WorkspaceIndex};
    use crate::lsp::{Diagnostic, Severity};

    let mut fs = MemFs::default();
    fs.files.insert(b"repo/crates/alpha/src/lib.rs".to_vec(), b"pub fn shared_helper() {}\npub struct AlphaCtx {}\n".to_vec());
    fs.files.insert(b"repo/crates/beta/src/lib.rs".to_vec(), b"fn shared_helper() {}\npub const BETA_CAP: usize = 8;\n".to_vec());
    fs.files.insert(b"repo/crates/alpha/src/util.rs".to_vec(), b"pub(crate) fn alpha_util() {}\n".to_vec());

    let mut idx = WorkspaceIndex::new();
    assert_eq!(idx.index_workspace(&mut fs, b"repo", 100), 3);
    assert_eq!(idx.symbol_count(), 5);

    // Same-file > same-crate > pub > other.
    let defs = idx.resolve_definition("shared_helper", b"crates/beta/src/lib.rs");
    assert_eq!(defs[0].path, b"crates/beta/src/lib.rs");
    assert_eq!(defs[1].path, b"crates/alpha/src/lib.rs");

    let q = idx.query("BETA_CAP", 10);
    assert_eq!(q[0].name, "BETA_CAP");
    assert_eq!(q[0].kind, 13);

    // Incremental update replaces symbols without re-walking.
    idx.update_file(b"crates/beta/src/lib.rs", "pub fn renamed_fn() {}\n");
    assert!(idx.resolve_definition("BETA_CAP", b"").is_empty());
    assert_eq!(idx.query("renamed_fn", 5)[0].path, b"crates/beta/src/lib.rs");
    idx.remove_file(b"crates/alpha/src/util.rs");
    assert!(idx.query("alpha_util", 5).is_empty());

    // Diagnostics store isolates sources and wraps step() across files.
    let mut store = DiagnosticsStore::new();
    store.replace_source(b"a.rs", "quil-syntax", vec![Diagnostic::simple(2, 0, "ws")]);
    store.replace_source(
        b"a.rs",
        "rustc",
        vec![Diagnostic { line: 1, character: 0, end_character: 2, col_unit: crate::lsp::ColUnit::Byte, severity: Severity::Error, code: Some("E0425".into()), source: "rustc".into(), message: "missing".into(), quickfixes: vec![] }],
    );
    store.replace_source(
        b"b.rs",
        "rustc",
        vec![
            Diagnostic { line: 0, character: 0, end_character: 1, col_unit: crate::lsp::ColUnit::Byte, severity: Severity::Warning, code: None, source: "rustc".into(), message: "warn1".into(), quickfixes: vec![] },
            Diagnostic { line: 0, character: 5, end_character: 8, col_unit: crate::lsp::ColUnit::Byte, severity: Severity::Warning, code: None, source: "rustc".into(), message: "warn2".into(), quickfixes: vec![] },
        ],
    );
    assert_eq!(store.counts(), (1, 3));
    store.clear_source("quil-syntax");
    assert_eq!(store.counts(), (1, 2));
    // Multiple diagnostics on the same line are stepped in column order.
    let first_b = store.step(b"a.rs", 1, 0, true).unwrap();
    assert_eq!((first_b.0.as_slice(), first_b.1.character), (b"b.rs".as_slice(), 0));
    let second_b = store.step(b"b.rs", 0, 0, true).unwrap();
    assert_eq!((second_b.0.as_slice(), second_b.1.character), (b"b.rs".as_slice(), 5));
    let wrap = store.step(b"b.rs", 0, 5, true).unwrap();
    assert_eq!(wrap.0, b"a.rs");
}

#[test]
fn walk_breaks_symlink_cycles_and_bounds_depth_and_gitignore() {
    struct CyclicFs;
    impl project::Fs for CyclicFs {
        fn list(&mut self, path: &[u8]) -> Option<Vec<Entry>> {
            match path {
                b"r" => Some(vec![Entry { name: b"loop".to_vec(), dir: true, size: 0 }, Entry { name: b"a.rs".to_vec(), dir: false, size: 4 }]),
                p if p.ends_with(b"loop") => Some(vec![Entry { name: b"loop".to_vec(), dir: true, size: 0 }, Entry { name: b"b.rs".to_vec(), dir: false, size: 4 }]),
                _ => None,
            }
        }
        fn read(&mut self, path: &[u8]) -> Option<Vec<u8>> {
            if path == b"r/.gitignore" {
                let mut big = Vec::new();
                for i in 0..800 {
                    big.extend_from_slice(format!("pat{i}*\n").as_bytes());
                }
                return Some(big);
            }
            Some(b"fn x(){}".to_vec())
        }
        fn write(&mut self, _: &[u8], _: &[u8]) -> bool { false }
        fn dir_id(&mut self, path: &[u8]) -> Option<(u64, u64)> {
            if path == b"r" { Some((1, 1)) } else { Some((1, 2)) }
        }
    }
    let mut fs = CyclicFs;
    let walked = project::walk(&mut fs, b"r", 100);
    assert_eq!(walked.len(), 2);
    let rules = project::parse_gitignore(&vec![b'a'; project::MAX_GITIGNORE_BYTES + 1024]);
    assert!(rules.len() <= project::MAX_GITIGNORE_RULES);
    let many_rules = (0..800).map(|i| format!("x{i}\n")).collect::<String>();
    assert_eq!(project::parse_gitignore(many_rules.as_bytes()).len(), project::MAX_GITIGNORE_RULES);
}

#[test]
fn rust_lifetimes_string_continuations_and_multibyte_columns_work() {
    use crate::lsp::{apply_quickfix, diagnose, resolve_col_byte, ColUnit, QuickFix};

    let src = "fn f<'a, 'static>(s: &'a str) -> char { 'outer: loop { let c = 'é'; break 'outer c; } }\nlet m = \"a \\\n(b\";\n";
    let diags = diagnose(src, "rust");
    assert!(diags.is_empty(), "unexpected diagnostics for valid Rust lifetimes/char/multiline str: {diags:?}");

    // Multibyte UTF-8 line: 🦀 is 4 UTF-8 bytes, 2 UTF-16 code units, 1 char.
    let line = "let s = \"🦀\"; let mut x = 1;";
    let mut_byte = line.find("mut ").unwrap();
    let mut_chars = line[..mut_byte].chars().count() as u32;
    let mut_utf16 = line[..mut_byte].encode_utf16().count() as u32;
    assert_eq!(resolve_col_byte(line, mut_chars, ColUnit::Char), mut_byte);
    assert_eq!(resolve_col_byte(line, mut_utf16, ColUnit::Utf16), mut_byte);
    let fix = QuickFix {
        title: "remove mut".into(),
        line: 0,
        start_col: mut_chars,
        end_col: mut_chars + 4,
        col_unit: ColUnit::Char,
        replacement: String::new(),
    };
    let (s, e, rep) = apply_quickfix(line, &fix).unwrap();
    assert_eq!(&line[s..e], "mut ");
    assert_eq!(rep, "");
}

#[test]
fn highlight_handles_invalid_utf8_truncated_empty_and_giant_lines_without_panic() {
    let all_langs = [
        Lang::Plain, Lang::Rust, Lang::C, Lang::Js, Lang::Python,
        Lang::Shell, Lang::Toml, Lang::Markdown, Lang::Go, Lang::Zig,
    ];
    let mut out = Vec::new();

    // Every single invalid byte 0x80..=0xFF alone, prefixed, suffixed, and with call/macro markers.
    for b in 0x80u8..=0xFF {
        let samples: [&[u8]; 6] = [
            &[b],
            &[b, b'a', b'b'],
            &[b'M', b'y', b'T', b'y', b'p', b'e', b],
            &[b, b'('],
            &[b, b'!'],
            &[b'f', b'"', b'{', b, b'}', b'"'],
        ];
        for lang in all_langs {
            for state in [highlight::State::Normal, highlight::State::BlockComment, highlight::State::RustRawString(1)] {
                for sample in samples {
                    let _ = highlight::line_state(lang, sample, state, &mut out);
                }
            }
        }
    }

    // Truncated multi-byte UTF-8 sequences (2-, 3-, 4-byte prefixes without full continuations).
    let truncated: [&[u8]; 6] = [
        b"\xc3",
        b"\xe2\x82",
        b"\xf0\x9f\xa6",
        b"fn \xf0\x9f() {}",
        b"let Type\xc3 = r#\"\x80\"#;",
        b"const s = `${\xff}`;",
    ];
    for lang in all_langs {
        for sample in truncated {
            let _ = highlight::line_state(lang, sample, highlight::State::Normal, &mut out);
        }
    }

    // Empty lines and giant lines across languages.
    for lang in all_langs {
        let st = highlight::line_state(lang, b"", highlight::State::Normal, &mut out);
        assert_eq!(st, highlight::State::Normal);
        assert!(out.is_empty());
    }
    let giant = b"fn alpha(x: MyType) { let v = \"str\"; /* comment */ }\n".repeat(1000);
    for lang in all_langs {
        let _ = highlight::line_state(lang, &giant, highlight::State::Normal, &mut out);
    }
}

#[test]
fn highlight_exact_parity_across_languages() {
    let mut out = Vec::new();
    // Rust: keywords, types, functions, macros, lifetimes, raw strings, numbers, punct.
    let line = b"pub fn foo<'a>(x: MyType) -> usize { bar(); println!(\"hi\"); 42_u64 }";
    let span = |tok: &[u8]| -> (usize, usize) {
        let s = line.windows(tok.len()).position(|w| w == tok).unwrap();
        (s, s + tok.len())
    };
    highlight::line_state(Lang::Rust, line, highlight::State::Normal, &mut out);
    assert!(out.contains(&(span(b"pub").0, span(b"pub").1, Kind::Keyword)));
    assert!(out.contains(&(span(b"fn").0, span(b"fn").1, Kind::Keyword)));
    assert!(out.contains(&(span(b"foo").0, span(b"foo").1, Kind::Plain)));
    assert!(out.contains(&(span(b"'a").0, span(b"'a").1, Kind::Type)));
    assert!(out.contains(&(span(b"MyType").0, span(b"MyType").1, Kind::Type)));
    assert!(out.contains(&(span(b"usize").0, span(b"usize").1, Kind::Plain)));
    assert!(out.contains(&(span(b"bar").0, span(b"bar").1, Kind::Function)));
    assert!(out.contains(&(span(b"println!").0, span(b"println!").1, Kind::Function)));
    assert!(out.contains(&(span(b"\"hi\"").0, span(b"\"hi\"").1, Kind::String)));
    assert!(out.contains(&(span(b"42_u64").0, span(b"42_u64").1, Kind::Number)));

    // C/C++ preprocessor & keywords
    highlight::line_state(Lang::C, b"#include <stdio.h>\nint main() { return 0; }", highlight::State::Normal, &mut out);
    assert!(out.contains(&(0, 8, Kind::Keyword)));   // #include
    assert!(out.contains(&(19, 22, Kind::Keyword))); // int
    assert!(out.contains(&(23, 27, Kind::Function))); // main
    assert!(out.contains(&(32, 38, Kind::Keyword))); // return

    // Go / Zig / Shell / Toml / Markdown
    highlight::line_state(Lang::Go, b"func Main() { defer close() }", highlight::State::Normal, &mut out);
    assert!(out.contains(&(0, 4, Kind::Keyword)));
    assert!(out.contains(&(5, 9, Kind::Type)));
    assert!(out.contains(&(14, 19, Kind::Keyword)));
    assert!(out.contains(&(20, 25, Kind::Function)));

    highlight::line_state(Lang::Zig, b"pub fn build() void { errdefer free(); }", highlight::State::Normal, &mut out);
    assert!(out.contains(&(0, 3, Kind::Keyword)));
    assert!(out.contains(&(4, 6, Kind::Keyword)));
    assert!(out.contains(&(7, 12, Kind::Function)));
    assert!(out.contains(&(22, 30, Kind::Keyword)));

    highlight::line_state(Lang::Shell, b"if true; then export X=1; fi # done", highlight::State::Normal, &mut out);
    assert!(out.contains(&(0, 2, Kind::Keyword)));
    assert!(out.contains(&(9, 13, Kind::Keyword)));
    assert!(out.contains(&(14, 20, Kind::Keyword)));
    assert!(out.contains(&(26, 28, Kind::Keyword)));
    assert!(out.contains(&(29, 35, Kind::Comment)));

    highlight::line_state(Lang::Toml, b"enabled = true # flag", highlight::State::Normal, &mut out);
    assert!(out.contains(&(10, 14, Kind::Keyword)));
    assert!(out.contains(&(15, 21, Kind::Comment)));

    highlight::line_state(Lang::Markdown, b"# Title", highlight::State::Normal, &mut out);
    assert_eq!(out, [(0, 7, Kind::Keyword)]);
    highlight::line_state(Lang::Markdown, b"> quote", highlight::State::Normal, &mut out);
    assert_eq!(out, [(0, 7, Kind::Comment)]);
    highlight::line_state(Lang::Markdown, b"```rust", highlight::State::Normal, &mut out);
    assert_eq!(out, [(0, 7, Kind::String)]);
}

#[test]
fn syntax_state_at_top_clamps_stale_top_and_vim_huge_count_does_not_overflow() {
    // Twin crack 1: Tab::syntax_state_at_top hung forever if top > buf.len() after edits.
    let mut tab = Tab::new(b"a.rs", Editor::from_bytes(b"fn a() {}\n"));
    tab.top = 10_000;
    assert_eq!(tab.syntax_state_at_top(), crate::workspace::SyntaxAt::Ready(highlight::State::Normal));
    assert!(!tab.syntax_pending);

    // Twin crack 2: Vim huge numeric count must not overflow or hang.
    let mut ed = Editor::from_bytes(b"one\ntwo");
    let mut v = Vim::new();
    for ch in "99999999999999999999999j".chars() {
        v.key(&mut ed, VKey::Char(ch));
    }
    assert_eq!(ed.buf.line_of(ed.cursor()), Some(1));

    // Twin crack 3: Buffer::rfind with before=usize::MAX must not overflow.
    let buf = Buffer::from_bytes(b"abc def abc");
    assert_eq!(buf.rfind(b"abc", usize::MAX, false), Some(8));

    // BlockComment + max-hash RustRawString + Python/JS inline template Type/Keyword parity.
    let mut out = Vec::new();
    let st = highlight::line_state(Lang::Rust, b"/* open", highlight::State::Normal, &mut out);
    assert_eq!(st, highlight::State::BlockComment);
    let st = highlight::line_state(Lang::Rust, b"still comment */ fn ok()", st, &mut out);
    assert_eq!(st, highlight::State::Normal);
    assert_eq!(out[0], (0, 16, Kind::Comment));
    assert_eq!(out[1], (17, 19, Kind::Keyword));
    assert_eq!(out[2], (20, 22, Kind::Function));

    let hashes = "#".repeat(255);
    let raw_line = format!("let x = r{hashes}\"body\"{hashes};");
    let st = highlight::line_state(Lang::Rust, raw_line.as_bytes(), highlight::State::Normal, &mut out);
    assert_eq!(st, highlight::State::Normal);
    assert!(out.iter().any(|&(_, _, k)| k == Kind::String));

    highlight::line_state(Lang::Python, b"f\"{MyType} {True} {val}\"", highlight::State::Normal, &mut out);
    assert!(out.contains(&(3, 9, Kind::Type)));
    assert!(out.contains(&(12, 16, Kind::Keyword)));
    assert!(out.contains(&(19, 22, Kind::Plain)));

    highlight::line_state(Lang::Js, b"`${MyType} ${this} ${val}`", highlight::State::Normal, &mut out);
    assert!(out.contains(&(3, 9, Kind::Type)));
    assert!(out.contains(&(13, 17, Kind::Keyword)));
    assert!(out.contains(&(21, 24, Kind::Plain)));
}
