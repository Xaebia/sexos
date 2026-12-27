// SPDX-License-Identifier: GPL-3.0-only
use sex_vt::images::composite;
use sex_vt::keys::paste;
use sex_vt::theme::parse_color;
use sex_vt::{Color, Parser, Screen, SPACER, WIDE};

fn feed(s: &mut Screen, p: &mut Parser, data: &[u8]) {
    s.feed(p, data);
}

fn b64_encode(input: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = chunk.get(1).copied().unwrap_or(0) as u32;
        let b2 = chunk.get(2).copied().unwrap_or(0) as u32;
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(T[((n >> 18) & 63) as usize] as char);
        out.push(T[((n >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 { T[((n >> 6) & 63) as usize] as char } else { '=' });
        out.push(if chunk.len() > 2 { T[(n & 63) as usize] as char } else { '=' });
    }
    out
}

fn assert_wide_invariants(s: &Screen) {
    for r in 0..s.rows() {
        let mut c = 0;
        while c < s.cols() {
            let cell = s.visible(c, r);
            if cell.flags & WIDE != 0 {
                assert!(c + 1 < s.cols(), "orphaned trailing WIDE at ({c},{r})");
                assert_eq!(s.visible(c + 1, r).ch, SPACER, "WIDE missing SPACER at ({c},{r})");
                c += 2;
            } else {
                assert_ne!(cell.ch, SPACER, "orphaned SPACER at ({c},{r})");
                c += 1;
            }
        }
    }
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
fn kitty_huge_cols_rows_clamped_and_tiny_composite_buffer_safe() {
    let mut s = Screen::new(20, 10);
    let mut p = Parser::new();
    s.set_cell_pixels(10, 20);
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
    // pixels.len() < stride gives pane_h == 0; must return cleanly without clamp(1, 0) panic.
    let mut tiny = vec![0u32; 4];
    composite(&s, 10, 20, &[], &mut tiny, 200);
}

#[test]
fn osc133_out_of_order_and_scroll_trim_never_underflows() {
    let mut s = Screen::new(20, 4);
    s.set_history_max(2);
    let mut p = Parser::new();
    feed(&mut s, &mut p, b"\n\n\n\x1b]133;A\x07\x1b[1;1H\x1b]133;B\x07\x1b]133;C\x07\x1b]133;D;0\x07");
    feed(&mut s, &mut p, b"\n\n\n\n\n\n");
    for c in s.commands() {
        assert!(c.input.is_none_or(|i| i.row >= c.prompt.row));
        assert!(c.output.is_none_or(|o| o.row >= c.prompt.row));
        assert!(c.end.is_none_or(|e| e.row >= c.prompt.row));
    }
    let _ = s.prompt_rows();
}

#[test]
fn osc8_blocks_unsafe_schemes_caps_ids_and_recovers_after_4096_links() {
    let mut s = Screen::new(40, 4);
    let mut p = Parser::new();
    feed(&mut s, &mut p, b"\x1b]8;;javascript:alert(1)\x07BAD\x1b]8;;\x07 ");
    assert_eq!(s.link_at(0, 0), None);
    feed(&mut s, &mut p, b"\x1b]8;;data:text/html,<script>\x07BAD\x1b]8;;\x07 ");
    assert_eq!(s.link_at(4, 0), None);

    // Oversized id= (> 256 B) is dropped safely while keeping valid URI.
    let big_id = format!("\x1b]8;id={};https://example.com/a\x07X\x1b]8;;\x07", "z".repeat(400));
    feed(&mut s, &mut p, big_id.as_bytes());
    assert_eq!(s.link_at(8, 0), Some("https://example.com/a"));

    // Fill link table past MAX_LINKS (4096), clear screen/history, confirm new links still intern.
    s.set_history_max(0);
    for i in 0..4110usize {
        let seq = format!("\x1b]8;;https://ex.test/{i}\x07L\x1b]8;;\x07\x1b[2J\x1b[1;1H");
        feed(&mut s, &mut p, seq.as_bytes());
    }
    feed(&mut s, &mut p, b"\x1b[2J\x1b[1;1H\x1b]8;;https://recovered.test\x07R\x1b]8;;\x07");
    assert_eq!(s.link_at(0, 0), Some("https://recovered.test"));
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
fn kitty_png_idat_before_ihdr_and_sixel_cap_fallback_no_panic() {
    let mut s = Screen::new(20, 10);
    s.set_image_memory_cap(4096);
    let mut p = Parser::new();

    // 100x100 RGBA exceeds 4096 B cap: rejected before inflating payload.
    feed(&mut s, &mut p, b"\x1b_Ga=t,f=32,s=100,v=100,i=7,o=z;eJw=\x1b\\");
    assert!(s.placements().is_empty());
    let reply = String::from_utf8_lossy(&s.take_replies()).into_owned();
    assert!(reply.contains("EFBIG"), "expected EFBIG reply, got {reply:?}");

    // Real well-formed IDAT chunk (length=4, type="IDAT", body="abcd", crc=0) before IHDR.
    let mut bad_png = b"\x89PNG\r\n\x1a\n".to_vec();
    bad_png.extend_from_slice(&4u32.to_be_bytes());
    bad_png.extend_from_slice(b"IDATabcd");
    bad_png.extend_from_slice(&0u32.to_be_bytes());
    let apc = format!("\x1b_Ga=T,f=100,i=8;{}\x1b\\", b64_encode(&bad_png));
    feed(&mut s, &mut p, apc.as_bytes());
    let reply2 = String::from_utf8_lossy(&s.take_replies()).into_owned();
    assert!(reply2.contains("EBADPNG"), "expected EBADPNG reply, got {reply2:?}");

    // Sixel raster 4096x4096 exceeds cap: rejected cleanly.
    feed(&mut s, &mut p, b"\x1bPq\"1;1;4096;4096\x1b\\");
    assert!(s.placements().is_empty());

    // Sixel grow() taller-but-narrower fallback under tight cap must NOT panic.
    feed(&mut s, &mut p, b"\x1bPq!150@$-~\x1b\\");
}

#[test]
fn bracketed_paste_blocks_nested_end_marks() {
    let out = paste(b"\x1b[20\x1b[201~1~", true);
    let inner = &out[6..out.len() - 6];
    assert!(!inner.windows(6).any(|w| w == b"\x1b[201~"), "nested end mark leaked: {inner:?}");
    assert!(out.starts_with(b"\x1b[200~") && out.ends_with(b"\x1b[201~"));
    // 3-deep nesting.
    let deep = paste(b"\x1b[20\x1b[20\x1b[201~1~1~", true);
    let deep_inner = &deep[6..deep.len() - 6];
    assert!(!deep_inner.windows(6).any(|w| w == b"\x1b[201~"));
}

#[test]
fn sgr_extended_wide_ich_dch_and_utf8_title_invariants() {
    let mut s = Screen::new(10, 4);
    let mut p = Parser::new();
    feed(&mut s, &mut p, b"\x1b[38;5;256mA\x1b[38;2;300;0;0mB");
    assert_eq!(s.visible(0, 0).fg, Color::Default);
    assert_eq!(s.visible(1, 0).fg, Color::Default);

    assert_eq!(parse_color("+12345"), None);
    assert_eq!(parse_color("#112233"), Some(0x112233));

    // CSI @ on lead cell of wide char must shift the pair intact (no orphaned WIDE).
    let mut w = Screen::new(4, 2);
    let mut wp = Parser::new();
    feed(&mut w, &mut wp, "界ab".as_bytes());
    feed(&mut w, &mut wp, b"\x1b[1;1H\x1b[1@");
    assert_wide_invariants(&w);
    feed(&mut w, &mut wp, b"\x1b[1;1H\x1b[1P");
    assert_wide_invariants(&w);
    w.resize(2, 2);
    assert_wide_invariants(&w);

    // Byte 64 lands mid-character in "a" + "é" * 40 (1 + 2*40 = 81 bytes); output must stay valid UTF-8.
    let long_title = format!("\x1b]0;a{}\x07", "é".repeat(40));
    feed(&mut w, &mut wp, long_title.as_bytes());
    let title = w.take_title().expect("title should be set");
    assert!(core::str::from_utf8(&title).is_ok(), "title split mid-UTF-8: {title:?}");
    assert_eq!(title.len(), 63);
}
