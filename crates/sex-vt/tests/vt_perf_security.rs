// SPDX-License-Identifier: GPL-3.0-only
//! Differential oracles, CSI/OSC/DCS bomb regression tests, and `--release` microbenches
//! for `sex-vt`.

use core::hint::black_box;
use sex_vt::{Match, Parser, Point, Screen, SPACER};
use std::time::Instant;

// ---- Naive reference oracles ----

fn oracle_fold(c: char) -> char {
    if c.is_ascii() {
        c.to_ascii_lowercase()
    } else {
        c.to_lowercase().next().unwrap_or(c)
    }
}

/// Minimal cell-width helper matching the test fixture characters (ASCII=1, CJK/wide=2).
fn oracle_width(ch: char) -> usize {
    let cp = ch as u32;
    if (0x1100..=0x115F).contains(&cp)
        || (0x2E80..=0xA4CF).contains(&cp)
        || (0xAC00..=0xD7A3).contains(&cp)
        || (0xF900..=0xFAFF).contains(&cp)
        || (0xFF00..=0xFF60).contains(&cp)
        || (0x1F300..=0x1FAFF).contains(&cp)
    {
        2
    } else {
        1
    }
}

/// Search over explicit logical lines `(row_idx, cells)` where each cell is `(char, col)`.
fn naive_search_lines(
    logical_lines: &[Vec<(Point, char)>],
    pattern: &str,
    case_sensitive: bool,
) -> Vec<Match> {
    if pattern.is_empty() {
        return Vec::new();
    }
    let fold = !case_sensitive;
    let needle: Vec<char> = pattern
        .chars()
        .map(|c| if fold { oracle_fold(c) } else { c })
        .collect();
    let n = needle.len();
    let mut out = Vec::new();
    for line in logical_lines {
        let mut i = 0;
        while i + n <= line.len() {
            let matched = line[i..i + n]
                .iter()
                .map(|(_, c)| if fold { oracle_fold(*c) } else { *c })
                .eq(needle.iter().copied());
            if matched {
                out.push(Match {
                    start: line[i].0,
                    end: line[i + n - 1].0,
                });
                i += n;
            } else {
                i += 1;
            }
        }
    }
    out
}

/// Build a Screen and parallel naive logical-line model from hard lines (with explicit `\r\n`).
/// Handles ASCII, wide chars, and soft wrapping accurately.
fn build_screen_and_oracle(
    cols: usize,
    rows: usize,
    hard_lines: &[&str],
) -> (Screen, Vec<Vec<(Point, char)>>) {
    let mut s = Screen::new(cols, rows);
    s.set_history_max(10_000);
    let mut p = Parser::new();
    let mut logical = Vec::new();
    let mut cur_row = 0usize;

    for (idx, line) in hard_lines.iter().enumerate() {
        if idx > 0 {
            s.feed(&mut p, b"\r\n");
        }
        s.feed(&mut p, line.as_bytes());

        // Simulate wrapping for oracle (matches sex-vt rules for simple non-combining chars).
        let mut col = 0usize;
        let mut cells: Vec<(Point, char)> = Vec::new();
        for ch in line.chars() {
            let w = oracle_width(ch);
            if w == 0 {
                continue;
            }
            let wide = w == 2 && cols >= 2;
            if col >= cols || (wide && col + 1 >= cols) {
                cur_row += 1;
                col = 0;
            }
            cells.push((Point { row: cur_row, col }, ch));
            col += if wide { 2 } else { 1 };
        }
        // Trim trailing spaces on the last visual row of this logical line.
        while cells.last().is_some_and(|(_, c)| *c == ' ') {
            cells.pop();
        }
        logical.push(cells);
        cur_row += 1;
    }
    (s, logical)
}

#[test]
fn differential_search_oracle() {
    let lines = [
        "Hello World, hello world! hElLo",
        "aaaaaaaabaaaaaa",
        "日本語テストとHello世界 café CAFÉ",
        "Kelvin Key and key and KEY",
        "soft wrapped line that definitely crosses the boundary multiple times here",
        "trailing spaces     ",
        "  leading and mid   spaces  ",
        "wide 日本語 wrapped around the edge of a narrow screen!!",
        "ABABABABAB",
        "prefix_needle_suffix",
    ];
    let patterns = [
        "",
        "h",
        "hello",
        "HELLO",
        "Hello",
        "aa",
        "aaa",
        "aaaa",
        "ab",
        "café",
        "CAFÉ",
        "key",
        "KEY",
        "Key",
        "日本語",
        "テスト",
        "o世界",
        "boundary multiple",
        "spaces",
        "edge of a narrow",
        "ABAB",
        "needle",
        "not_present_anywhere",
        "日本語 wrapped",
        "語 w",
    ];
    for &(cols, rows) in &[(80, 24), (10, 4), (7, 3)] {
        let (s, oracle) = build_screen_and_oracle(cols, rows, &lines);
        for pat in patterns {
            for case_sensitive in [true, false] {
                let expected = naive_search_lines(&oracle, pat, case_sensitive);
                let got = s.search(pat, false, case_sensitive);
                assert_eq!(
                    got, expected,
                    "mismatch cols={cols} pat={pat:?} case_sensitive={case_sensitive}"
                );
            }
        }
    }
}

/// Simple `Vec<Vec<char>>` scroll/region/insert/delete oracle.
struct GridOracle {
    cols: usize,
    rows: usize,
    lines: Vec<Vec<char>>,
    history: Vec<Vec<char>>,
    history_max: usize,
    x: usize,
    y: usize,
    top: usize,
    bottom: usize,
}

impl GridOracle {
    fn new(cols: usize, rows: usize, history_max: usize) -> Self {
        Self {
            cols,
            rows,
            lines: vec![vec![' '; cols]; rows],
            history: Vec::new(),
            history_max,
            x: 0,
            y: 0,
            top: 0,
            bottom: rows - 1,
        }
    }
    fn push_history(&mut self, line: Vec<char>) {
        if self.history_max == 0 {
            return;
        }
        if self.history.len() == self.history_max {
            self.history.remove(0);
        }
        self.history.push(line);
    }
    fn scroll_up(&mut self, n: usize, into_history: bool) {
        let n = n.min(self.bottom - self.top + 1);
        for _ in 0..n {
            let line = self.lines.remove(self.top);
            if into_history && self.top == 0 {
                self.push_history(line);
            }
            self.lines.insert(self.bottom, vec![' '; self.cols]);
        }
    }
    fn scroll_down(&mut self, n: usize) {
        let n = n.min(self.bottom - self.top + 1);
        for _ in 0..n {
            self.lines.remove(self.bottom);
            self.lines.insert(self.top, vec![' '; self.cols]);
        }
    }
    fn write_row(&mut self, row: usize, s: &str) {
        for (i, ch) in s.chars().enumerate().take(self.cols) {
            self.lines[row][i] = ch;
        }
    }
    fn row_str(line: &[char]) -> String {
        let mut s: String = line.iter().collect();
        while s.ends_with(' ') {
            s.pop();
        }
        s
    }
    fn check(&self, screen: &Screen, ctx: &str) {
        assert_eq!(screen.history_len(), self.history.len(), "{ctx}: history_len");
        for (i, h) in self.history.iter().enumerate() {
            assert_eq!(
                screen.line_text(i),
                Self::row_str(h),
                "{ctx}: history[{i}]"
            );
        }
        for r in 0..self.rows {
            assert_eq!(
                screen.row_text(r),
                Self::row_str(&self.lines[r]),
                "{ctx}: row[{r}]"
            );
        }
    }
}

#[test]
fn differential_scroll_and_edit_oracle() {
    for history_max in [0, 1, 3, 5, 50] {
        let (cols, rows) = (12, 6);
        let mut s = Screen::new(cols, rows);
        s.set_history_max(history_max);
        let mut p = Parser::new();
        let mut o = GridOracle::new(cols, rows, history_max);

        // Deterministic PRNG (xorshift64).
        let mut rng: u64 = 0x9E37_79B9_7F4A_7C15 ^ (history_max as u64 + 1);
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        for step in 0..400 {
            let op = next() % 10;
            match op {
                0..=2 => {
                    // Write text + CRLF
                    let tag = format!("L{step:03}");
                    s.feed(&mut p, format!("\x1b[{};1H{tag}", o.y + 1).as_bytes());
                    o.write_row(o.y, &tag);
                    s.feed(&mut p, b"\r\n");
                    if o.y == o.bottom {
                        o.scroll_up(1, true);
                    } else if o.y + 1 < o.rows {
                        o.y += 1;
                    }
                    o.x = 0;
                }
                3 => {
                    // Full-screen or region scroll up CSI n S
                    let n = (next() % (rows as u64 + 2)) as usize + 1;
                    s.feed(&mut p, format!("\x1b[{n}S").as_bytes());
                    o.scroll_up(n, true);
                }
                4 => {
                    // Scroll down CSI n T
                    let n = (next() % (rows as u64 + 2)) as usize + 1;
                    s.feed(&mut p, format!("\x1b[{n}T").as_bytes());
                    o.scroll_down(n);
                }
                5 => {
                    // Insert lines CSI n L
                    let y = (next() % rows as u64) as usize;
                    let n = (next() % (rows as u64 + 2)) as usize + 1;
                    s.feed(&mut p, format!("\x1b[{};1H\x1b[{n}L", y + 1).as_bytes());
                    o.y = y;
                    if o.y >= o.top && o.y <= o.bottom {
                        let saved_top = o.top;
                        o.top = o.y;
                        o.scroll_down(n);
                        o.top = saved_top;
                        o.x = 0;
                    }
                }
                6 => {
                    // Delete lines CSI n M
                    let y = (next() % rows as u64) as usize;
                    let n = (next() % (rows as u64 + 2)) as usize + 1;
                    s.feed(&mut p, format!("\x1b[{};1H\x1b[{n}M", y + 1).as_bytes());
                    o.y = y;
                    if o.y >= o.top && o.y <= o.bottom {
                        let saved_top = o.top;
                        o.top = o.y;
                        o.scroll_up(n, false);
                        o.top = saved_top;
                        o.x = 0;
                    }
                }
                7 => {
                    // Change scroll region
                    let t = (next() % (rows as u64 - 1)) as usize;
                    let b = t + 1 + (next() % (rows as u64 - 1 - t as u64)) as usize;
                    s.feed(&mut p, format!("\x1b[{};{}r", t + 1, b + 1).as_bytes());
                    o.top = t;
                    o.bottom = b;
                    o.x = 0;
                    o.y = 0;
                }
                8 => {
                    // Reset scroll region
                    s.feed(&mut p, b"\x1b[r");
                    o.top = 0;
                    o.bottom = rows - 1;
                    o.x = 0;
                    o.y = 0;
                }
                _ => {
                    // Insert/delete chars on current row
                    let x = (next() % cols as u64) as usize;
                    let n = (next() % (cols as u64 + 3)) as usize + 1;
                    let ins = (next() & 1) == 0;
                    let cmd = if ins { '@' } else { 'P' };
                    s.feed(&mut p, format!("\x1b[{};{}H\x1b[{n}{cmd}", o.y + 1, x + 1).as_bytes());
                    let k = n.min(cols - x);
                    if ins {
                        o.lines[o.y][x..].rotate_right(k);
                        o.lines[o.y][x..x + k].fill(' ');
                    } else {
                        o.lines[o.y][x..].rotate_left(k);
                        o.lines[o.y][cols - k..].fill(' ');
                    }
                }
            }
            if step % 25 == 24 || step == 399 {
                o.check(&s, &format!("hmax={history_max} step={step}"));
            }
        }
    }
}

#[test]
fn csi_osc_dcs_bomb_and_bounds_regression() {
    let mut s = Screen::new(40, 12);
    let mut p = Parser::new();
    let bombs: &[&[u8]] = &[
        b"seed\r\n",
        b"\x1b[999999999L",
        b"\x1b[999999999M",
        b"\x1b[999999999S",
        b"\x1b[999999999T",
        b"\x1b[999999999@",
        b"\x1b[999999999P",
        b"\x1b[999999999X",
        b"\x1b[999999999b",
        b"\x1b[999999999A\x1b[999999999B\x1b[999999999C\x1b[999999999D",
        b"\x1b[999999999E\x1b[999999999F\x1b[999999999G\x1b[999999999d",
        b"\x1b[999999999;999999999H",
        b"\x1b[999999999;999999999r",
        b"\x1b[38;2;999;999;999mX\x1b[48;5;999mY\x1b[0m",
        // Sixel huge repeat & raster bomb
        b"\x1bPq\"1;1;99999999;99999999#1;2;100;0;0!99999999~\x1b\\",
        // Kitty graphics huge dimensions
        b"\x1b_Ga=T,f=32,s=999999,v=999999;AAAA\x1b\\",
        // Huge OSC 52 / OSC 8
        b"\x1b]8;;",
    ];
    for b in bombs {
        s.feed(&mut p, b);
    }
    let big_uri = format!("{}\x07", "a".repeat(20_000));
    s.feed(&mut p, big_uri.as_bytes());
    assert!(s.cols() == 40 && s.rows() == 12);

    // Wide-char insert/overwrite/wrap stress
    let mut ws = Screen::new(4, 2);
    let mut wp = Parser::new();
    ws.feed(&mut wp, "a日b本😀cd".as_bytes());
    ws.feed(&mut wp, b"\x1b[1;1H\x1b[4h\x1b[2@\x1b[1;2H\x1b[1P");
    for r in 0..ws.rows() {
        for c in 0..ws.cols() {
            let cell = ws.visible(c, r);
            if cell.ch == SPACER && c > 0 {
                // OK
            }
        }
    }
    assert_eq!(ws.cols(), 4);
}

#[test]
fn dsr_after_origin_save_and_scroll_region_does_not_panic() {
    let mut s = Screen::new(40, 12);
    let mut p = Parser::new();
    s.feed(&mut p, b"\x1b[1;1H\x1b[?6h\x1b7\x1b[5;10r\x1b8\x1b[6n");
    let reply = s.take_replies();
    assert!(!reply.is_empty());
}

#[test]
fn huge_screen_new_and_resize_are_clamped_without_oom() {
    let mut s = Screen::new(usize::MAX, usize::MAX);
    assert!(s.cols() <= 2048 && s.rows() <= 2048);
    s.resize(1_000_000, 1_000_000);
    assert!(s.cols() <= 2048 && s.rows() <= 2048);
    // Also check OSC 133 with history_max = usize::MAX does not overflow.
    s.set_history_max(usize::MAX);
    let mut p = Parser::new();
    s.feed(&mut p, b"\x1b]133;A\x07");
    assert_eq!(s.prompt_rows().len(), 1);
    // Kitty PNG with chunk length u32::MAX must not panic or overflow.
    let mut bad_png = b"\x89PNG\r\n\x1a\n\xFF\xFF\xFF\xFFIHDR".to_vec();
    bad_png.extend_from_slice(&[0u8; 16]);
    let b64 = sex_vt::images::base64_encode(&bad_png);
    let mut apc = b"\x1b_Ga=t,f=100,i=99;".to_vec();
    apc.extend_from_slice(&b64);
    apc.extend_from_slice(b"\x1b\\");
    s.feed(&mut p, &apc);
    assert!(s.image(99).is_none());
}

#[test]
fn top_anchored_partial_scroll_region_feeds_history_in_order() {
    let mut s = Screen::new(10, 5);
    s.set_history_max(10);
    let mut p = Parser::new();
    s.feed(&mut p, b"r0\r\nr1\r\nr2\r\nr3\r\nr4");
    // Region rows 1..=3 (0-based 0..=2), keeping footer r3 and r4 fixed.
    s.feed(&mut p, b"\x1b[1;3r\x1b[2S");
    assert_eq!(s.history_len(), 2);
    assert_eq!(s.line_text(0), "r0");
    assert_eq!(s.line_text(1), "r1");
    assert_eq!(s.row_text(0), "r2");
    assert_eq!(s.row_text(1), "");
    assert_eq!(s.row_text(2), "");
    assert_eq!(s.row_text(3), "r3");
    assert_eq!(s.row_text(4), "r4");
}

#[test]
fn perf_scroll_and_search_bench() {
    // 1. 100k linefeeds on 80x24 with 5000-line scrollback (steady-state ring pressure).
    let mut s = Screen::new(80, 24);
    s.set_history_max(5000);
    let mut p = Parser::new();
    let payload = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef\r\n";
    // Pre-fill scrollback so all 100k measured linefeeds are steady-state eviction.
    let prefill = payload.repeat(5100);
    s.feed(&mut p, prefill.as_bytes());
    let chunk = payload.repeat(100);
    let t0 = Instant::now();
    for _ in 0..1000 {
        s.feed(&mut p, black_box(chunk.as_bytes()));
    }
    let scroll_100k_text = t0.elapsed();
    assert_eq!(s.history_len(), 5000);

    // 2. 100k pure linefeeds (isolates scroll_up cost vs char printing).
    let lf_chunk = vec![b'\n'; 100];
    let t1 = Instant::now();
    for _ in 0..1000 {
        s.feed(&mut p, black_box(&lf_chunk));
    }
    let scroll_100k_lf = t1.elapsed();

    // 3. 10k-line scrollback search benchmark.
    let mut ss = Screen::new(100, 24);
    ss.set_history_max(10_000);
    let mut sp = Parser::new();
    let mut buf = String::with_capacity(10_000 * 90);
    for i in 0..10_000 {
        if i % 250 == 42 {
            buf.push_str(&format!(
                "row {i:05} WARNING critical subsystem timeout detected in worker pool\r\n"
            ));
        } else {
            buf.push_str(&format!(
                "row {i:05} INFO steady telemetry heartbeat cpu=12% mem=34% io=ok net=up\r\n"
            ));
        }
    }
    ss.feed(&mut sp, buf.as_bytes());

    let iters = 20;
    let t2 = Instant::now();
    let mut c_rare_cs = 0usize;
    for _ in 0..iters {
        c_rare_cs += black_box(ss.search(black_box("timeout detected"), false, true)).len();
    }
    let d_rare_cs = t2.elapsed() / iters;

    let t3 = Instant::now();
    let mut c_rare_ci = 0usize;
    for _ in 0..iters {
        c_rare_ci += black_box(ss.search(black_box("TIMEOUT DETECTED"), false, false)).len();
    }
    let d_rare_ci = t3.elapsed() / iters;

    let t4 = Instant::now();
    let mut c_freq_cs = 0usize;
    for _ in 0..iters {
        c_freq_cs += black_box(ss.search(black_box("heartbeat"), false, true)).len();
    }
    let d_freq_cs = t4.elapsed() / iters;

    let t5 = Instant::now();
    let mut c_freq_ci = 0usize;
    for _ in 0..iters {
        c_freq_ci += black_box(ss.search(black_box("HEARTBEAT"), false, false)).len();
    }
    let d_freq_ci = t5.elapsed() / iters;

    // 4. Adversarial quadratic-search bait.
    let mut adv = Screen::new(200, 24);
    adv.set_history_max(1000);
    let mut ap = Parser::new();
    let adv_line = format!("{}\r\n", "a".repeat(190));
    adv.feed(&mut ap, adv_line.repeat(1000).as_bytes());
    let needle = format!("{}b", "a".repeat(90));
    let t6 = Instant::now();
    let mut c_adv = 0usize;
    for _ in 0..10 {
        c_adv += black_box(adv.search(black_box(&needle), false, false)).len();
    }
    let d_adv = t6.elapsed() / 10;

    // 5. Unicode case-insensitive search.
    let mut us = Screen::new(100, 24);
    us.set_history_max(5000);
    let mut up = Parser::new();
    let uline = "café naïve résumé über 日本語 status=ok\r\n";
    us.feed(&mut up, uline.repeat(5000).as_bytes());
    let t7 = Instant::now();
    let mut c_uni = 0usize;
    for _ in 0..10 {
        c_uni += black_box(us.search(black_box("CAFÉ NAÏVE"), false, false)).len();
    }
    let d_uni = t7.elapsed() / 10;

    assert_eq!(c_rare_cs, 40 * iters as usize);
    assert_eq!(c_rare_ci, 40 * iters as usize);
    assert_eq!(c_freq_cs, 9960 * iters as usize);
    assert_eq!(c_freq_ci, 9960 * iters as usize);
    assert_eq!(c_adv, 0);
    assert_eq!(c_uni, 5000 * 10);

    eprintln!(
        "[sex-vt bench] 100k_text_scroll={:.3}ms | 100k_lf_scroll={:.3}ms | \
         10k_rare_cs={:.3}ms | 10k_rare_ci={:.3}ms | \
         10k_freq_cs={:.3}ms | 10k_freq_ci={:.3}ms | \
         1k_adv_ci={:.3}ms | 5k_uni_ci={:.3}ms",
        scroll_100k_text.as_secs_f64() * 1000.0,
        scroll_100k_lf.as_secs_f64() * 1000.0,
        d_rare_cs.as_secs_f64() * 1000.0,
        d_rare_ci.as_secs_f64() * 1000.0,
        d_freq_cs.as_secs_f64() * 1000.0,
        d_freq_ci.as_secs_f64() * 1000.0,
        d_adv.as_secs_f64() * 1000.0,
        d_uni.as_secs_f64() * 1000.0,
    );
}
