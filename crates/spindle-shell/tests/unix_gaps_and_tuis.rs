// SPDX-License-Identifier: GPL-3.0-only
mod common;
use common::*;
use spindle_shell::tui::{
    ActiveTui, CaptopApp, HexViewApp, MatrixApp, TableViewApp, TuiExit, TuiKey, WeathrApp,
    X9ExploreApp,
};
use spindle_shell::{Engine, Host, MemHost, Value};

fn eval(e: &mut Engine, h: &mut MemHost, line: &str) -> Value {
    run(e, h, line).value
}

#[test]
fn futuristic_verbs_and_unix_aliases() {
    let mut e = Engine::new();
    let mut h = host();

    // Canonical `find` (and `grep` alias)
    assert_eq!(
        eval(&mut e, &mut h, r#""alpha\nbeta\nALPHA\ngamma" | find -i "*alp*""#),
        Value::List(vec![Value::String("alpha".into()), Value::String("ALPHA".into())])
    );
    assert_eq!(
        eval(&mut e, &mut h, r#""alpha\nbeta\ngamma" | grep -v beta"#),
        Value::List(vec![Value::String("alpha".into()), Value::String("gamma".into())])
    );

    // `first`/`last` and `head`/`tail` aliases
    assert_eq!(
        eval(&mut e, &mut h, "seq 1 20 | head 3"),
        Value::List(vec![Value::Int(1), Value::Int(2), Value::Int(3)])
    );
    assert_eq!(
        eval(&mut e, &mut h, "seq 1 20 | tail 2"),
        Value::List(vec![Value::Int(19), Value::Int(20)])
    );

    assert_eq!(
        eval(&mut e, &mut h, r#"["10", "2", "10", "1"] | sort -n -u -r"#),
        Value::List(vec![
            Value::String("10".into()),
            Value::String("2".into()),
            Value::String("1".into()),
        ])
    );

    // Canonical `replace` (and `tr` alias)
    assert_eq!(
        eval(&mut e, &mut h, r#""hello world" | replace "elo" "310""#),
        Value::String("h3110 w0r1d".into())
    );
    assert_eq!(
        eval(&mut e, &mut h, r#""hello world" | tr -d "lo""#),
        Value::String("he wrd".into())
    );

    // Canonical `measure` (and `wc` alias)
    match eval(&mut e, &mut h, r#""one two\nthree" | measure"#) {
        Value::Record(r) => {
            assert_eq!(r.get("lines"), Some(&Value::Int(2)));
            assert_eq!(r.get("words"), Some(&Value::Int(3)));
            assert_eq!(r.get("bytes"), Some(&Value::Int(13)));
        }
        other => panic!("expected record, got {:?}", other),
    }
    assert_eq!(eval(&mut e, &mut h, r#""one two\nthree" | wc -l"#), Value::Int(2));

    // Canonical `compare` (and `diff` alias), plus standalone `find` on directory
    eval(&mut e, &mut h, r#""a\nb\nc" | save -f /a.txt"#);
    eval(&mut e, &mut h, r#""a\nx\nc\nd" | save -f /b.txt"#);
    assert_eq!(eval(&mut e, &mut h, "compare /a.txt /b.txt | where kind != \"=\" | count"), Value::Int(3));
    assert_eq!(eval(&mut e, &mut h, "diff /a.txt /b.txt | where kind != \"=\" | count"), Value::Int(3));
    assert_eq!(eval(&mut e, &mut h, r#"find "*.txt" / | count"#), Value::Int(2));

    let tbl = eval(&mut e, &mut h, r#"ls | table-update name (name + "!") | get name"#);
    match tbl {
        Value::List(items) => assert!(items.iter().all(|v| v.to_text().ends_with('!'))),
        other => panic!("expected list, got {:?}", other),
    }
}

#[test]
fn cap_and_x9_commands_return_structured_records() {
    let mut e = Engine::new();
    let mut h = host();

    let caps = eval(&mut e, &mut h, "cap ls | where granted == true | count");
    assert!(matches!(caps, Value::Int(n) if n >= 3));
    assert_eq!(eval(&mut e, &mut h, "cap check fs"), Value::Bool(true));

    eval(&mut e, &mut h, r#""sexos-x9" | save -f /x9test.txt"#);
    match eval(&mut e, &mut h, "x9 stat /x9test.txt") {
        Value::Record(r) => {
            assert_eq!(r.get("kind"), Some(&Value::String("file".into())));
            assert_eq!(r.get("mode"), Some(&Value::String("rw-r--r--".into())));
        }
        other => panic!("expected record, got {:?}", other),
    }

    let lst = eval(&mut e, &mut h, "x9 list / | where name == x9test.txt | count");
    assert_eq!(lst, Value::Int(1));
}

#[test]
fn new_no_std_tuis_render_navigate_and_exit() {
    let mut h = host();
    h.write_file("/sample.csv", b"name,score\nwhorl,99\nspindle,100\n", false).unwrap();
    h.write_file("/bin.dat", b"\x7fELF\x02\x01\x01\x00hello!", false).unwrap();

    // 1. Captop
    let mut captop = ActiveTui::Captop(CaptopApp::new(0));
    let out = captop.init(&h, 100, 24, 0);
    assert!(out.bytes.contains("captop"));
    assert!(out.bytes.contains("GLOBAL_VAS"));
    let tab_out = captop.key(TuiKey::Tab, &h, 100, 24, 300);
    assert!(tab_out.bytes.contains("GRANTED CAPS"));
    let quit = captop.key(TuiKey::Char('q'), &h, 100, 24, 310);
    assert_eq!(quit.exit, Some(TuiExit::Done));

    // 2. X9Explore
    let mut x9 = ActiveTui::X9Explore(X9ExploreApp::new(&h, Some("/")).unwrap());
    let out = x9.init(&h, 100, 24, 0);
    assert!(out.bytes.contains("x9-i"));
    assert!(out.bytes.contains("sample.csv"));
    let quit = x9.key(TuiKey::Char('q'), &h, 100, 24, 10);
    assert_eq!(quit.exit, Some(TuiExit::Done));

    // 3. HexView
    let mut hex = ActiveTui::HexView(HexViewApp::new(&h, Some("/bin.dat")).unwrap());
    let out = hex.init(&h, 100, 24, 0);
    assert!(out.bytes.contains("hex"));
    assert!(out.bytes.contains("7f"));
    assert!(out.bytes.contains("45"));
    assert!(out.bytes.contains("00000000"));
    assert!(out.bytes.contains("bin.dat"));
    let quit = hex.key(TuiKey::Char('q'), &h, 100, 24, 10);
    assert_eq!(quit.exit, Some(TuiExit::Done));

    // 4. TableView
    let mut tv = ActiveTui::TableView(TableViewApp::new(&h, Some("/sample.csv")).unwrap());
    let out = tv.init(&h, 100, 24, 0);
    assert!(out.bytes.contains("tableview"));
    assert!(out.bytes.contains("whorl"));
    let quit = tv.key(TuiKey::Char('q'), &h, 100, 24, 10);
    assert_eq!(quit.exit, Some(TuiExit::Done));

    // 5. Matrix
    let mut mx = ActiveTui::Matrix(MatrixApp::new(1234));
    let out = mx.init(&h, 80, 20, 1234);
    assert!(out.bytes.contains("matrix"));
    let col = mx.key(TuiKey::Char('c'), &h, 80, 20, 1300);
    assert!(col.bytes.contains("theme:cyan"));
    let quit = mx.key(TuiKey::Char('q'), &h, 80, 20, 1310);
    assert_eq!(quit.exit, Some(TuiExit::Done));

    // 6. Weathr
    let mut wx = ActiveTui::Weathr(WeathrApp::new(Some("tokyo"), 0));
    let out = wx.init(&h, 80, 20, 0);
    assert!(out.bytes.contains("Tokyo, Japan"));
    let next_city = wx.key(TuiKey::Right, &h, 80, 20, 200);
    assert!(next_city.bytes.contains("Miami Beach, FL"));
    let quit = wx.key(TuiKey::Char('q'), &h, 80, 20, 210);
    assert_eq!(quit.exit, Some(TuiExit::Done));
}
