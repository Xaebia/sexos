// SPDX-License-Identifier: GPL-3.0-only
use sex_vt::images::composite;
use sex_vt::keys::paste;
use sex_vt::theme::parse_color;
use sex_vt::{Color, Parser, Screen};

fn feed(s: &mut Screen, p: &mut Parser, data: &[u8]) {
    s.feed(p, data);
}

#[test]
fn alt_screen_exit_after_shrink_resize_clamps_cursor_no_panic() {
    let mut s = Screen::new(80, 24);
    let mut p = Parser::new();
    feed(&mut s, &mut p, b"\x1b[24;80H\x1b[?1049h");
    s.resize(40, 10);
    feed(&mut s, &mut p, b"\x1b[?1049lA\x1b[K\x1b[2@\x1b[2P");
    let (x, y) = s.cursor();
    assert!(x < 40 && y < 10);
}

#[test]
fn kitty_huge_cols_rows_clamped_no_hang_no_composite_overflow() {
    let mut s = Screen::new(20, 10);
    let mut p = Parser::new();
    s.set_cell_pixels(10, 20);
    // 1x1 RGBA pixel (base64 "AP8A/w=="), placed with huge c=4294967295.
    feed(
        &mut s,
        &mut p,
        b"\x1b_Ga=T,f=32,s=1,v=1,i=1,c=4294967295;AP8A/w==\x1b\\",
    );
    let pl = s.placements();
    assert_eq!(pl.len(), 1);
    assert!(pl[0].cols <= 20 * 4 && pl[0].rows <= 10 * 4);
    let mut buf = vec![0u32; 20 * 10 * 10 * 20];
    composite(&s, 10, 20, &[], &mut buf, 20 * 10);
}

#[test]
fn osc133_out_of_order_and_scroll_trim_never_underflows() {
    let mut s = Screen::new(20, 4);
    s.set_history_max(2);
    let mut p = Parser::new();
    feed(&mut s, &mut p, b"\n\n\n\x1b]133;A\x07\x1b[1;1H\x1b]133;B\x07\x1b]133;C\x07\x1b]133;D;0\x07");
    feed(&mut s, &mut p, b"\n\n\n\n\n\n");
    let cmds = s.commands();
    for c in cmds {
        assert!(c.input.is_none_or(|i| i.row >= c.prompt.row));
        assert!(c.output.is_none_or(|o| o.row >= c.prompt.row));
        assert!(c.end.is_none_or(|e| e.row >= c.prompt.row));
    }
    let _ = s.prompt_rows();
}

#[test]
fn osc8_blocks_unsafe_schemes_and_oversized_ids() {
    let mut s = Screen::new(40, 4);
    let mut p = Parser::new();
    feed(&mut s, &mut p, b"\x1b]8;;javascript:alert(1)\x07BAD\x1b]8;;\x07 ");
    assert_eq!(s.link_at(0, 0), None);
    feed(&mut s, &mut p, b"\x1b]8;;data:text/html,<script>\x07BAD\x1b]8;;\x07 ");
    assert_eq!(s.link_at(4, 0), None);
    feed(&mut s, &mut p, b"\x1b]8;;https://example.com\x07OK\x1b]8;;\x07");
    assert_eq!(s.link_at(8, 0), Some("https://example.com"));
}

#[test]
fn osc_events_and_replies_are_bounded() {
    let mut s = Screen::new(40, 4);
    let mut p = Parser::new();
    for _ in 0..1500 {
        feed(&mut s, &mut p, b"\x1b]9;hi\x07\x1b[c");
    }
    assert!(s.take_events().len() <= 1024);
    assert!(s.take_replies().len() <= 64 * 1024);
}

#[test]
fn kitty_and_png_and_sixel_respect_memory_cap_via_feed() {
    let mut s = Screen::new(20, 10);
    s.set_image_memory_cap(4096);
    let mut p = Parser::new();
    // 100x100 RGBA exceeds 4096 B cap: rejected before inflating payload.
    feed(&mut s, &mut p, b"\x1b_Ga=t,f=32,s=100,v=100,i=7,o=z;eJw=\x1b\\");
    assert!(s.placements().is_empty());
    let reply = String::from_utf8_lossy(&s.take_replies()).into_owned();
    assert!(reply.contains("EFBIG"), "expected EFBIG reply, got {reply:?}");

    // PNG with IDAT before IHDR is rejected through kitty f=100.
    feed(
        &mut s,
        &mut p,
        b"\x1b_Ga=T,f=100,i=8;iVBORw0KGgoAAAARRURBVGFiY2QAAAAA\x1b\\",
    );
    let reply2 = String::from_utf8_lossy(&s.take_replies()).into_owned();
    assert!(reply2.contains("EBADPNG"), "expected EBADPNG reply, got {reply2:?}");

    // Sixel raster 4096x4096 exceeds 4096 B cap: rejected without allocating full raster.
    feed(&mut s, &mut p, b"\x1bPq\"1;1;4096;4096\x1b\\");
    assert!(s.placements().is_empty());
}

#[test]
fn bracketed_paste_strips_all_esc_and_blocks_nested_end_mark() {
    let out = paste(b"\x1b[20\x1b[201~1~", true);
    let inner = &out[6..out.len() - 6];
    assert!(!inner.contains(&0x1b), "nested ESC leaked: {inner:?}");
    assert!(out.starts_with(b"\x1b[200~") && out.ends_with(b"\x1b[201~"));
}

#[test]
fn sgr_extended_rejects_out_of_range_and_misc_p2s_safe() {
    let mut s = Screen::new(10, 4);
    let mut p = Parser::new();
    // 38;5;256 and 38;2;300;0;0 must not wrap to 0 or 44.
    feed(&mut s, &mut p, b"\x1b[38;5;256mA\x1b[38;2;300;0;0mB");
    assert_eq!(s.visible(0, 0).fg, Color::Default);
    assert_eq!(s.visible(1, 0).fg, Color::Default);

    // theme::parse_color rejects "+12345".
    assert_eq!(parse_color("+12345"), None);
    assert_eq!(parse_color("#112233"), Some(0x112233));

    // Wide char resize/erase/ICH/DCH preserve cell invariants.
    let mut w = Screen::new(6, 2);
    let mut wp = Parser::new();
    feed(&mut w, &mut wp, "a界b".as_bytes());
    w.resize(2, 2);
    feed(&mut w, &mut wp, b"\x1b[1;1H\x1b[1K\x1b[1@\x1b[1P");

    // Multi-byte UTF-8 title truncation stays valid UTF-8.
    let long_title = format!("\x1b]0;{}\x07", "é".repeat(40));
    feed(&mut w, &mut wp, long_title.as_bytes());
    let _ = w.take_title();
}
