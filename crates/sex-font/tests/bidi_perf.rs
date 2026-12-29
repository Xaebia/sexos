// SPDX-License-Identifier: GPL-3.0-only
//! Micro-benchmarks and UAX #9 parity verification for `sex_font::bidi_layout`.
#![cfg(feature = "alloc")]

use std::hint::black_box;
use std::time::Instant;

use sex_font::bidi_layout::{
    logical_to_visual_cursor, resolve_base_level, resolve_bidi_runs, visual_byte_ranges,
    visual_reorder_text, visual_to_logical_cursor, BaseDirection, BidiRun,
};

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

#[inline]
fn fnv_u64(mut h: u64, v: u64) -> u64 {
    for b in v.to_le_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

#[inline]
fn fnv_bytes(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

fn digest_runs(mut h: u64, runs: &[BidiRun]) -> u64 {
    h = fnv_u64(h, runs.len() as u64);
    for r in runs {
        h = fnv_u64(h, r.byte_range.start as u64);
        h = fnv_u64(h, r.byte_range.end as u64);
        h = fnv_u64(h, r.level as u64);
    }
    h
}

fn build_ascii_corpus() -> Vec<String> {
    let templates = [
        "File  Edit  View  Window  Help",
        "https://docs.rs/sex-font/0.1.0/sex_font/bidi_layout/fn.resolve_bidi_runs.html",
        "pub fn resolve_bidi_runs(text: &str, base_dir: BaseDirection) -> Vec<BidiRun>",
        "CPU: 14.2% | RAM: 3.48 GiB / 16.00 GiB | 120.0 FPS (8.33 ms)",
        "error[E0382]: borrow of moved value: `runs` at src/bidi_layout.rs:412:19",
        "GET /api/v2/sessions/7880df99-06d0-447a-95b2-d0f122553a1d?limit=250 HTTP/1.1",
        "Total: $1,249.99 (+8.25% tax) - Order #984-2026-12-29 [CONFIRMED]",
        "for (i, ch) in text.char_indices() { out.push((i, ch as u32)); }",
        "/Users/xmacbookm5/Projects/Sex/crates/sex-font/src/bidi_layout.rs",
        "Settings > Display > HDR10 (Rec.2020) > Refresh Rate: 120Hz",
        "2026-12-29T19:10:33.482Z [INFO] compositor::frame presented swapchain #48192",
        "0x0000_7FFF_E8A4_10C0: mov rax, qword ptr [rbp - 0x18] ; stack slot",
        "Save As... (Cmd+Shift+S)",
        "Search 10,482 symbols across 42 crates...",
        "1234567890 +-*/= ()[]{}<> !@#$%^&*.,:;?'\"`~|\\",
        "README.md (4.2 KB) - modified 2 minutes ago",
    ];
    let mut out = Vec::with_capacity(10_000);
    for i in 0..10_000usize {
        let base = templates[i % templates.len()];
        // Vary length cleanly between 16 and 128 bytes of pure printable ASCII (0x20..=0x7E).
        let suffix_kind = (i / templates.len()) % 4;
        let s = match suffix_kind {
            0 => format!("{base} #{i}"),
            1 => format!("[{i:04}] {base}"),
            2 => {
                let target_len = 16 + (i % 113);
                let mut buf = String::with_capacity(target_len + 16);
                while buf.len() < target_len {
                    if !buf.is_empty() {
                        buf.push(' ');
                    }
                    buf.push_str(base);
                }
                buf.truncate(target_len);
                buf
            }
            _ => format!("{base} ({}..{})", i * 3, i * 3 + 17),
        };
        debug_assert!(s.bytes().all(|b| (0x20..=0x7E).contains(&b)));
        out.push(s);
    }
    out
}

fn build_latin_utf8_corpus() -> Vec<String> {
    let templates = [
        "Café crème & croissants — €4,50 à Paris (« très bon »)",
        "Übersicht: Äpfel, Öl, Straße, Größe — 100% Qualität © 2026",
        "¿Dónde está la estación? ¡Mañana saldremos a las 08:30!",
        "Ångström, Øresund, Æther — København ↔ Malmö (28,5 km)",
        "Zażółć gęślą jaźń — Łódź, Kraków, Gdańsk • 2026",
        "“Smart quotes” and ‘single quotes’ — en–dash, ellipsis… 42°C ± 0.5°",
        "Naïve résumé façade: über-clean typography in SexOS™",
        "Ελληνικά & Кириллица + 日本語テスト (UTF-8 non-RTL mixed LTR)",
        "Prix total : 1 250,00 € — livraison gratuite dès 50 €",
        "São Paulo, Florianópolis, Belém — João & Inês (3ª edição)",
    ];
    let mut out = Vec::with_capacity(2_000);
    for i in 0..2_000usize {
        let base = templates[i % templates.len()];
        out.push(format!("{base} — #{i:04}"));
    }
    out
}

fn build_adversarial_bracket_paragraphs() -> Vec<String> {
    let mut paras = Vec::new();

    // Paragraph 1: 60-deep nested brackets wrapping a long neutral + Arabic/Hebrew payload,
    // repeated 12 times (~720 pairs = 1,440 brackets) with strong context switching.
    {
        let mut s = String::new();
        for blk in 0..12usize {
            if blk % 2 == 0 {
                s.push_str("Latin ");
            } else {
                s.push_str("مرحبا ");
            }
            for d in 0..60usize {
                s.push(match d % 4 {
                    0 => '(',
                    1 => '[',
                    2 => '{',
                    _ => '<',
                });
            }
            for _ in 0..24 {
                s.push_str(" . - ");
            }
            if blk % 3 == 0 {
                s.push_str("שלום");
            } else if blk % 3 == 1 {
                s.push_str("العربية");
            } else {
                s.push_str("abc");
            }
            for d in (0..60usize).rev() {
                s.push(match d % 4 {
                    0 => ')',
                    1 => ']',
                    2 => '}',
                    _ => '>',
                });
            }
            s.push(' ');
        }
        paras.push(s);
    }

    // Paragraph 2: 1,024 sequential + shallowly-nested bracket pairs with wide neutral spans
    // (dots, spaces, empty pairs) between them so backward scans without prev_strong are O(N^2).
    {
        let mut s = String::new();
        for _ in 0..512 {
            s.push_str(". ");
        }
        for i in 0..512usize {
            // Unresolved empty bracket pairs + neutrals before an opposite-dir bracket pair.
            s.push_str("() [] .. ");
            match i % 4 {
                0 => s.push_str("(א)"),
                1 => s.push_str("[مرحبا]"),
                2 => s.push_str("{hello}"),
                _ => s.push_str("(\u{05D1}\u{0332})"),
            }
            s.push(' ');
        }
        paras.push(s);
    }

    // Paragraph 3: 60-deep outer envelope enclosing 512 inner bracket pairs (total > 1,100 brackets)
    // plus canonical brackets U+2329/U+3009 and NSMs.
    {
        let mut s = String::new();
        s.push_str("א ");
        for d in 0..50usize {
            s.push(if d % 2 == 0 { '(' } else { '[' });
        }
        for i in 0..512usize {
            if i % 3 == 0 {
                s.push_str("(ab) ");
            } else if i % 3 == 1 {
                s.push_str("\u{2329}123\u{3009}\u{0331} ");
            } else {
                s.push_str(".. ");
            }
        }
        s.push_str("مرحبا");
        for d in (0..50usize).rev() {
            s.push(if d % 2 == 0 { ')' } else { ']' });
        }
        paras.push(s);
    }

    // Paragraph 4: Long neutral prefix (1,500 chars) + 512 opposite-dir brackets with interspersed
    // unmatched closers and canonical brackets, stressing backward-context lookup.
    {
        let mut s = String::new();
        for _ in 0..750 {
            s.push_str("() ");
        }
        for i in 0..512usize {
            if i % 2 == 0 {
                s.push_str("((שלום)) ");
            } else {
                s.push_str("([م]) ");
            }
        }
        paras.push(s);
    }

    paras
}

fn measure_ns<F: FnMut() -> u64>(warmup: usize, iters: usize, mut f: F) -> (u64, u64, u64, u64) {
    let mut digest = 0u64;
    for _ in 0..warmup {
        digest = black_box(f());
    }
    let mut samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        digest = black_box(f());
        samples.push(t0.elapsed().as_nanos() as u64);
    }
    samples.sort_unstable();
    let min = samples[0];
    let p50 = samples[samples.len() / 2];
    let p99 = samples[(samples.len() * 99) / 100];
    (min, p50, p99, digest)
}

#[test]
fn bench_bidi_layout_workloads() {
    let ascii = build_ascii_corpus();
    let latin = build_latin_utf8_corpus();
    let brackets = build_adversarial_bracket_paragraphs();

    let (warmup, iters) = if cfg!(debug_assertions) {
        (1, 3)
    } else {
        (3, 15)
    };

    // 1a. 10,000 ASCII strings under LTR
    let (a_ltr_min, a_ltr_p50, a_ltr_p99, a_ltr_dig) = measure_ns(warmup, iters, || {
        let mut h = FNV_OFFSET;
        for s in &ascii {
            let runs = resolve_bidi_runs(black_box(s), BaseDirection::Ltr);
            h = digest_runs(h, &runs);
        }
        h
    });

    // 1b. 10,000 ASCII strings under Auto
    let (a_auto_min, a_auto_p50, a_auto_p99, a_auto_dig) = measure_ns(warmup, iters, || {
        let mut h = FNV_OFFSET;
        for s in &ascii {
            let runs = resolve_bidi_runs(black_box(s), BaseDirection::Auto);
            h = digest_runs(h, &runs);
        }
        h
    });

    // 1c. 10,000 ASCII strings visual_reorder_text + resolve_base_level (Auto)
    let (a_vis_min, a_vis_p50, a_vis_p99, a_vis_dig) = measure_ns(warmup, iters, || {
        let mut h = FNV_OFFSET;
        for s in &ascii {
            let lvl = resolve_base_level(black_box(s), BaseDirection::Auto);
            let vis = visual_reorder_text(black_box(s), BaseDirection::Auto);
            h = fnv_u64(h, lvl as u64);
            h = fnv_bytes(h, vis.as_bytes());
        }
        h
    });

    // 2a. 2,000 Latin-1/UTF-8 LTR strings under LTR
    let (l_ltr_min, l_ltr_p50, l_ltr_p99, l_ltr_dig) = measure_ns(warmup, iters, || {
        let mut h = FNV_OFFSET;
        for s in &latin {
            let runs = resolve_bidi_runs(black_box(s), BaseDirection::Ltr);
            h = digest_runs(h, &runs);
        }
        h
    });

    // 2b. 2,000 Latin-1/UTF-8 LTR strings under Auto
    let (l_auto_min, l_auto_p50, l_auto_p99, l_auto_dig) = measure_ns(warmup, iters, || {
        let mut h = FNV_OFFSET;
        for s in &latin {
            let runs = resolve_bidi_runs(black_box(s), BaseDirection::Auto);
            h = digest_runs(h, &runs);
        }
        h
    });

    // 3. Adversarial paired-brackets RTL/mixed paragraphs (Auto, Ltr, Rtl)
    let (b_min, b_p50, b_p99, b_dig) = measure_ns(warmup, iters, || {
        let mut h = FNV_OFFSET;
        for p in &brackets {
            for dir in [BaseDirection::Auto, BaseDirection::Ltr, BaseDirection::Rtl] {
                let lvl = resolve_base_level(black_box(p), dir);
                let runs = resolve_bidi_runs(black_box(p), dir);
                h = fnv_u64(h, lvl as u64);
                h = digest_runs(h, &runs);
            }
        }
        h
    });

    // Also compute visual_byte_ranges + visual_reorder_text + cursor digest on brackets + sample ASCII/Latin.
    let mut extra_dig = FNV_OFFSET;
    for p in &brackets {
        for dir in [BaseDirection::Auto, BaseDirection::Ltr, BaseDirection::Rtl] {
            let vis = visual_reorder_text(p, dir);
            extra_dig = fnv_bytes(extra_dig, vis.as_bytes());
            let ranges = visual_byte_ranges(p, dir);
            extra_dig = fnv_u64(extra_dig, ranges.len() as u64);
            for r in &ranges {
                extra_dig = fnv_u64(extra_dig, r.start as u64);
                extra_dig = fnv_u64(extra_dig, r.end as u64);
            }
        }
    }
    for s in ascii.iter().take(64) {
        for dir in [BaseDirection::Auto, BaseDirection::Ltr, BaseDirection::Rtl] {
            let c1 = logical_to_visual_cursor(s, dir, s.len() / 2);
            let c2 = visual_to_logical_cursor(s, dir, c1);
            extra_dig = fnv_u64(extra_dig, c1 as u64);
            extra_dig = fnv_u64(extra_dig, c2 as u64);
        }
    }

    println!(
        "BIDI_BENCH ascii_ltr_10k:   min={:.3}ms p50={:.3}ms p99={:.3}ms digest=0x{:016x}",
        a_ltr_min as f64 / 1e6,
        a_ltr_p50 as f64 / 1e6,
        a_ltr_p99 as f64 / 1e6,
        a_ltr_dig
    );
    println!(
        "BIDI_BENCH ascii_auto_10k:  min={:.3}ms p50={:.3}ms p99={:.3}ms digest=0x{:016x}",
        a_auto_min as f64 / 1e6,
        a_auto_p50 as f64 / 1e6,
        a_auto_p99 as f64 / 1e6,
        a_auto_dig
    );
    println!(
        "BIDI_BENCH ascii_vis_10k:   min={:.3}ms p50={:.3}ms p99={:.3}ms digest=0x{:016x}",
        a_vis_min as f64 / 1e6,
        a_vis_p50 as f64 / 1e6,
        a_vis_p99 as f64 / 1e6,
        a_vis_dig
    );
    println!(
        "BIDI_BENCH latin_ltr_2k:    min={:.3}ms p50={:.3}ms p99={:.3}ms digest=0x{:016x}",
        l_ltr_min as f64 / 1e6,
        l_ltr_p50 as f64 / 1e6,
        l_ltr_p99 as f64 / 1e6,
        l_ltr_dig
    );
    println!(
        "BIDI_BENCH latin_auto_2k:   min={:.3}ms p50={:.3}ms p99={:.3}ms digest=0x{:016x}",
        l_auto_min as f64 / 1e6,
        l_auto_p50 as f64 / 1e6,
        l_auto_p99 as f64 / 1e6,
        l_auto_dig
    );
    println!(
        "BIDI_BENCH brackets_adv:    min={:.3}ms p50={:.3}ms p99={:.3}ms digest=0x{:016x}",
        b_min as f64 / 1e6,
        b_p50 as f64 / 1e6,
        b_p99 as f64 / 1e6,
        b_dig
    );
    println!("BIDI_BENCH extra_digest:    0x{:016x}", extra_dig);

    // Exact bit-for-bit parity against pre-optimization BEFORE baseline digests.
    assert_eq!(a_ltr_dig, 0x8bbfdd184f2efdc2, "ascii_ltr_10k digest drift");
    assert_eq!(a_auto_dig, 0x8bbfdd184f2efdc2, "ascii_auto_10k digest drift");
    assert_eq!(a_vis_dig, 0xfa0f0d1e019a320d, "ascii_vis_10k digest drift");
    assert_eq!(l_ltr_dig, 0x125971bf30429b25, "latin_ltr_2k digest drift");
    assert_eq!(l_auto_dig, 0x125971bf30429b25, "latin_auto_2k digest drift");
    assert_eq!(b_dig, 0xef0072a5708d0fca, "brackets_adv digest drift");
    assert_eq!(extra_dig, 0xa232dbd2ab3057d1, "extra_digest drift");
}

// ---------------------------------------------------------------------------
// Reference naive UAX #9 oracle (pre-optimization algorithm) for differential
// verification and O(N) vs O(N^2) paired-bracket falsification.
// ---------------------------------------------------------------------------

mod ref_oracle {
    use core::ops::Range;
    use sex_font::bidi_layout::{classify_char, mirror_bracket, BaseDirection, BidiClass, BidiRun, MAX_BIDI_DEPTH};

    const MAX_BRACKET_STACK: usize = 63;

    const fn canonical_bracket(ch: char) -> char {
        match ch {
            '\u{2329}' => '\u{3008}',
            '\u{232A}' => '\u{3009}',
            _ => ch,
        }
    }

    const fn opening_to_closing(ch: char) -> Option<char> {
        match canonical_bracket(ch) {
            '(' => Some(')'),
            '[' => Some(']'),
            '{' => Some('}'),
            '<' => Some('>'),
            '«' => Some('»'),
            '‹' => Some('›'),
            '\u{3008}' => Some('\u{3009}'),
            _ => None,
        }
    }

    const fn is_closing_bracket(ch: char) -> bool {
        matches!(
            canonical_bracket(ch),
            ')' | ']' | '}' | '>' | '»' | '›' | '\u{3009}'
        )
    }

    #[derive(Clone, Copy)]
    struct CharInfo {
        ch: char,
        byte_start: usize,
        byte_end: usize,
        orig_class: BidiClass,
        class: BidiClass,
        level: u8,
    }

    #[derive(Clone, Copy)]
    struct StatusEntry {
        level: u8,
        override_dir: Option<BidiClass>,
        is_isolate: bool,
    }

    fn first_strong_level(classes: &[BidiClass], start: usize, end: usize) -> u8 {
        let mut isolate_depth: usize = 0;
        let mut i = start;
        while i < end {
            let cls = classes[i];
            if cls.is_isolate_initiator() {
                isolate_depth += 1;
            } else if cls == BidiClass::PDI {
                if isolate_depth > 0 {
                    isolate_depth -= 1;
                } else {
                    break;
                }
            } else if isolate_depth == 0 {
                match cls {
                    BidiClass::L => return 0,
                    BidiClass::R | BidiClass::AL => return 1,
                    _ => {}
                }
            }
            i += 1;
        }
        0
    }

    pub fn resolve_base_level(text: &str, base_dir: BaseDirection) -> u8 {
        match base_dir {
            BaseDirection::Ltr => 0,
            BaseDirection::Rtl => 1,
            BaseDirection::Auto => {
                let classes: Vec<BidiClass> = text.chars().map(classify_char).collect();
                first_strong_level(&classes, 0, classes.len())
            }
        }
    }

    const fn least_greater_odd(level: u8) -> u8 {
        (level + 1) | 1
    }

    const fn least_greater_even(level: u8) -> u8 {
        (level + 2) & !1
    }

    const fn dir_for_level(level: u8) -> BidiClass {
        if (level & 1) == 0 {
            BidiClass::L
        } else {
            BidiClass::R
        }
    }

    const fn effective_strong_dir(cls: BidiClass) -> Option<BidiClass> {
        match cls {
            BidiClass::L => Some(BidiClass::L),
            BidiClass::R | BidiClass::EN | BidiClass::AN => Some(BidiClass::R),
            _ => None,
        }
    }

    pub fn resolve_bidi_runs(text: &str, base_dir: BaseDirection) -> Vec<BidiRun> {
        if text.is_empty() {
            return Vec::new();
        }
        let mut items: Vec<CharInfo> = text
            .char_indices()
            .map(|(idx, ch)| {
                let cls = classify_char(ch);
                CharInfo {
                    ch,
                    byte_start: idx,
                    byte_end: idx + ch.len_utf8(),
                    orig_class: cls,
                    class: cls,
                    level: 0,
                }
            })
            .collect();

        let classes_snapshot: Vec<BidiClass> = items.iter().map(|it| it.orig_class).collect();
        let base_level = match base_dir {
            BaseDirection::Ltr => 0,
            BaseDirection::Rtl => 1,
            BaseDirection::Auto => first_strong_level(&classes_snapshot, 0, classes_snapshot.len()),
        };

        let mut stack: Vec<StatusEntry> = Vec::with_capacity(16);
        stack.push(StatusEntry {
            level: base_level,
            override_dir: None,
            is_isolate: false,
        });
        let mut overflow_isolate_count = 0usize;
        let mut overflow_embedding_count = 0usize;
        let mut valid_isolate_count = 0usize;
        let mut isolate_open_stack: Vec<usize> = Vec::new();
        let mut matching_pdi: Vec<Option<usize>> = vec![None; items.len()];
        let mut matching_initiator: Vec<Option<usize>> = vec![None; items.len()];

        for i in 0..items.len() {
            let cls = items[i].orig_class;
            match cls {
                BidiClass::RLE | BidiClass::LRE | BidiClass::RLO | BidiClass::LRO => {
                    let is_rtl = matches!(cls, BidiClass::RLE | BidiClass::RLO);
                    let ovr = match cls {
                        BidiClass::LRO => Some(BidiClass::L),
                        BidiClass::RLO => Some(BidiClass::R),
                        _ => None,
                    };
                    let current_level = stack.last().map_or(base_level, |e| e.level);
                    let next_level = if is_rtl {
                        least_greater_odd(current_level)
                    } else {
                        least_greater_even(current_level)
                    };
                    if next_level <= MAX_BIDI_DEPTH
                        && overflow_isolate_count == 0
                        && overflow_embedding_count == 0
                    {
                        stack.push(StatusEntry {
                            level: next_level,
                            override_dir: ovr,
                            is_isolate: false,
                        });
                    } else if overflow_isolate_count == 0 {
                        overflow_embedding_count += 1;
                    }
                    items[i].level = current_level;
                }
                BidiClass::PDF => {
                    if overflow_isolate_count == 0 {
                        if overflow_embedding_count > 0 {
                            overflow_embedding_count -= 1;
                        } else if stack.len() >= 2 && !stack.last().is_some_and(|e| e.is_isolate) {
                            stack.pop();
                        }
                    }
                    items[i].level = stack.last().map_or(base_level, |e| e.level);
                }
                BidiClass::LRI | BidiClass::RLI | BidiClass::FSI => {
                    let top = *stack.last().unwrap();
                    items[i].level = top.level;
                    if let Some(d) = top.override_dir {
                        items[i].class = d;
                    }
                    let want_rtl = match cls {
                        BidiClass::LRI => false,
                        BidiClass::RLI => true,
                        BidiClass::FSI => first_strong_level(&classes_snapshot, i + 1, items.len()) == 1,
                        _ => false,
                    };
                    let next_level = if want_rtl {
                        least_greater_odd(top.level)
                    } else {
                        least_greater_even(top.level)
                    };
                    if next_level <= MAX_BIDI_DEPTH
                        && overflow_isolate_count == 0
                        && overflow_embedding_count == 0
                    {
                        valid_isolate_count += 1;
                        stack.push(StatusEntry {
                            level: next_level,
                            override_dir: None,
                            is_isolate: true,
                        });
                        isolate_open_stack.push(i);
                    } else {
                        overflow_isolate_count += 1;
                    }
                }
                BidiClass::PDI => {
                    if overflow_isolate_count > 0 {
                        overflow_isolate_count -= 1;
                    } else if valid_isolate_count > 0 {
                        overflow_embedding_count = 0;
                        while let Some(top) = stack.pop() {
                            if top.is_isolate {
                                break;
                            }
                        }
                        valid_isolate_count -= 1;
                        if let Some(open_idx) = isolate_open_stack.pop() {
                            matching_pdi[open_idx] = Some(i);
                            matching_initiator[i] = Some(open_idx);
                        }
                    }
                    let top = *stack.last().unwrap();
                    items[i].level = top.level;
                    if let Some(d) = top.override_dir {
                        items[i].class = d;
                    }
                }
                BidiClass::BN => {
                    items[i].level = stack.last().map_or(base_level, |e| e.level);
                }
                _ => {
                    let top = *stack.last().unwrap();
                    items[i].level = top.level;
                    if let Some(d) = top.override_dir {
                        items[i].class = d;
                    }
                }
            }
        }

        let active: Vec<usize> = (0..items.len())
            .filter(|&i| !items[i].orig_class.is_x9_removed())
            .collect();
        if active.is_empty() {
            return vec![BidiRun {
                byte_range: 0..text.len(),
                level: base_level,
            }];
        }

        let mut level_runs: Vec<Range<usize>> = Vec::new();
        let mut run_start = 0;
        for a_i in 1..active.len() {
            if items[active[a_i]].level != items[active[run_start]].level {
                level_runs.push(run_start..a_i);
                run_start = a_i;
            }
        }
        level_runs.push(run_start..active.len());

        let mut orig_to_active: Vec<Option<usize>> = vec![None; items.len()];
        let mut active_to_run: Vec<usize> = vec![0; active.len()];
        for (r_idx, range) in level_runs.iter().enumerate() {
            for a_idx in range.clone() {
                orig_to_active[active[a_idx]] = Some(a_idx);
                active_to_run[a_idx] = r_idx;
            }
        }
        let explicit_levels: Vec<u8> = items.iter().map(|it| it.level).collect();

        let mut visited_run = vec![false; level_runs.len()];
        for r_idx in 0..level_runs.len() {
            if visited_run[r_idx] {
                continue;
            }
            let first_char = active[level_runs[r_idx].start];
            if items[first_char].orig_class == BidiClass::PDI
                && matching_initiator[first_char].is_some()
            {
                continue;
            }

            let mut seq: Vec<usize> = Vec::new();
            let mut seq_active_pos: Vec<usize> = Vec::new();
            let mut cur_run = r_idx;
            loop {
                visited_run[cur_run] = true;
                let range = level_runs[cur_run].clone();
                for a_idx in range.clone() {
                    seq.push(active[a_idx]);
                    seq_active_pos.push(a_idx);
                }
                let last_char = active[range.end - 1];
                if items[last_char].orig_class.is_isolate_initiator() {
                    if let Some(pdi_idx) = matching_pdi[last_char] {
                        if let Some(pdi_active) = orig_to_active[pdi_idx] {
                            let next_run = active_to_run[pdi_active];
                            if !visited_run[next_run] {
                                cur_run = next_run;
                                continue;
                            }
                        }
                    }
                }
                break;
            }
            if seq.is_empty() {
                continue;
            }

            let seq_level = explicit_levels[seq[0]];
            let first_active = seq_active_pos[0];
            let last_active = *seq_active_pos.last().unwrap();
            let last_orig = *seq.last().unwrap();

            let prev_level = if first_active == 0 {
                base_level
            } else {
                explicit_levels[active[first_active - 1]]
            };
            let next_level = if last_active + 1 >= active.len()
                || (items[last_orig].orig_class.is_isolate_initiator()
                    && matching_pdi[last_orig].is_none())
            {
                base_level
            } else {
                explicit_levels[active[last_active + 1]]
            };

            let sos = dir_for_level(prev_level.max(seq_level));
            let eos = dir_for_level(next_level.max(seq_level));

            // W1-W7
            let mut prev_w1 = sos;
            for &idx in &seq {
                let cls = items[idx].class;
                if cls == BidiClass::NSM {
                    let resolved = if prev_w1.is_isolate_initiator() || prev_w1 == BidiClass::PDI {
                        BidiClass::ON
                    } else {
                        prev_w1
                    };
                    items[idx].class = resolved;
                    prev_w1 = resolved;
                } else {
                    prev_w1 = cls;
                }
            }
            let mut last_strong = sos;
            for &idx in &seq {
                match items[idx].class {
                    BidiClass::L | BidiClass::R | BidiClass::AL => last_strong = items[idx].class,
                    BidiClass::EN if last_strong == BidiClass::AL => items[idx].class = BidiClass::AN,
                    _ => {}
                }
            }
            for &idx in &seq {
                if items[idx].class == BidiClass::AL {
                    items[idx].class = BidiClass::R;
                }
            }
            for pos in 1..seq.len().saturating_sub(1) {
                let prev = items[seq[pos - 1]].class;
                let curr = items[seq[pos]].class;
                let next = items[seq[pos + 1]].class;
                match curr {
                    BidiClass::ES if prev == BidiClass::EN && next == BidiClass::EN => {
                        items[seq[pos]].class = BidiClass::EN;
                    }
                    BidiClass::CS if prev == BidiClass::EN && next == BidiClass::EN => {
                        items[seq[pos]].class = BidiClass::EN;
                    }
                    BidiClass::CS if prev == BidiClass::AN && next == BidiClass::AN => {
                        items[seq[pos]].class = BidiClass::AN;
                    }
                    _ => {}
                }
            }
            let mut pos = 0;
            while pos < seq.len() {
                if items[seq[pos]].class == BidiClass::ET {
                    let start = pos;
                    while pos < seq.len() && items[seq[pos]].class == BidiClass::ET {
                        pos += 1;
                    }
                    let prev_is_en = start > 0 && items[seq[start - 1]].class == BidiClass::EN;
                    let next_is_en = pos < seq.len() && items[seq[pos]].class == BidiClass::EN;
                    if prev_is_en || next_is_en {
                        for &idx in &seq[start..pos] {
                            items[idx].class = BidiClass::EN;
                        }
                    }
                } else {
                    pos += 1;
                }
            }
            for &idx in &seq {
                if matches!(items[idx].class, BidiClass::ES | BidiClass::ET | BidiClass::CS) {
                    items[idx].class = BidiClass::ON;
                }
            }
            let mut last_strong = sos;
            for &idx in &seq {
                match items[idx].class {
                    BidiClass::L | BidiClass::R => last_strong = items[idx].class,
                    BidiClass::EN if last_strong == BidiClass::L => items[idx].class = BidiClass::L,
                    _ => {}
                }
            }

            // Naive O(N^2) N0
            let mut bstack: Vec<(usize, char)> = Vec::new();
            let mut pairs: Vec<(usize, usize)> = Vec::new();
            for (pos, &idx) in seq.iter().enumerate() {
                if items[idx].class != BidiClass::ON {
                    continue;
                }
                let ch = canonical_bracket(items[idx].ch);
                if let Some(expected_close) = opening_to_closing(ch) {
                    if bstack.len() >= MAX_BRACKET_STACK {
                        break;
                    }
                    bstack.push((pos, expected_close));
                } else if is_closing_bracket(ch) {
                    if let Some(found) = bstack.iter().rposition(|&(_, close)| close == ch) {
                        let (open_pos, _) = bstack[found];
                        pairs.push((open_pos, pos));
                        bstack.truncate(found);
                    }
                }
            }
            pairs.sort_unstable_by_key(|&(open_pos, _)| open_pos);
            let embed_dir = dir_for_level(seq_level);
            let opposite_dir = if embed_dir == BidiClass::L {
                BidiClass::R
            } else {
                BidiClass::L
            };
            for (open_pos, close_pos) in pairs {
                let mut found_embed = false;
                let mut found_opposite = false;
                for &idx in &seq[(open_pos + 1)..close_pos] {
                    if let Some(d) = effective_strong_dir(items[idx].class) {
                        if d == embed_dir {
                            found_embed = true;
                            break;
                        } else {
                            found_opposite = true;
                        }
                    }
                }
                let resolved = if found_embed {
                    Some(embed_dir)
                } else if found_opposite {
                    let mut context_dir = sos;
                    for &idx in seq[..open_pos].iter().rev() {
                        if let Some(d) = effective_strong_dir(items[idx].class) {
                            context_dir = d;
                            break;
                        }
                    }
                    if context_dir == opposite_dir {
                        Some(opposite_dir)
                    } else {
                        Some(embed_dir)
                    }
                } else {
                    None
                };
                if let Some(dir) = resolved {
                    items[seq[open_pos]].class = dir;
                    items[seq[close_pos]].class = dir;
                    for pos in [open_pos, close_pos] {
                        let mut k = pos + 1;
                        while k < seq.len() && items[seq[k]].orig_class == BidiClass::NSM {
                            items[seq[k]].class = dir;
                            k += 1;
                        }
                    }
                }
            }

            // N1-N2
            let mut pos = 0;
            while pos < seq.len() {
                if items[seq[pos]].class.is_neutral_or_isolate() {
                    let start = pos;
                    while pos < seq.len() && items[seq[pos]].class.is_neutral_or_isolate() {
                        pos += 1;
                    }
                    let leading = if start == 0 {
                        sos
                    } else {
                        effective_strong_dir(items[seq[start - 1]].class).unwrap_or(embed_dir)
                    };
                    let trailing = if pos >= seq.len() {
                        eos
                    } else {
                        effective_strong_dir(items[seq[pos]].class).unwrap_or(embed_dir)
                    };
                    let resolved = if leading == trailing {
                        leading
                    } else {
                        embed_dir
                    };
                    for &idx in &seq[start..pos] {
                        items[idx].class = resolved;
                    }
                } else {
                    pos += 1;
                }
            }

            // I1-I2
            let is_even = (seq_level & 1) == 0;
            for &idx in &seq {
                let cls = items[idx].class;
                if is_even {
                    match cls {
                        BidiClass::R => items[idx].level = seq_level.saturating_add(1),
                        BidiClass::AN | BidiClass::EN => {
                            items[idx].level = seq_level.saturating_add(2)
                        }
                        _ => {}
                    }
                } else {
                    match cls {
                        BidiClass::L | BidiClass::EN | BidiClass::AN => {
                            items[idx].level = seq_level.saturating_add(1)
                        }
                        _ => {}
                    }
                }
            }
        }

        let mut reset_run = true;
        for &idx in active.iter().rev() {
            let cls = items[idx].orig_class;
            if matches!(cls, BidiClass::S | BidiClass::B) {
                items[idx].level = base_level;
                reset_run = true;
            } else if reset_run
                && matches!(
                    cls,
                    BidiClass::WS
                        | BidiClass::LRI
                        | BidiClass::RLI
                        | BidiClass::FSI
                        | BidiClass::PDI
                )
            {
                items[idx].level = base_level;
            } else {
                reset_run = false;
            }
        }

        let mut runs: Vec<BidiRun> = Vec::new();
        let mut cur_start = 0usize;
        for a_i in 1..active.len() {
            if items[active[a_i]].level != items[active[cur_start]].level {
                runs.push(BidiRun {
                    byte_range: items[active[cur_start]].byte_start
                        ..items[active[a_i - 1]].byte_end,
                    level: items[active[cur_start]].level,
                });
                cur_start = a_i;
            }
        }
        runs.push(BidiRun {
            byte_range: items[active[cur_start]].byte_start
                ..items[*active.last().unwrap()].byte_end,
            level: items[active[cur_start]].level,
        });

        let max_level = runs.iter().map(|r| r.level).max().unwrap_or(0);
        let min_odd_level = runs
            .iter()
            .map(|r| r.level)
            .filter(|&l| (l & 1) == 1)
            .min();
        if let Some(min_odd) = min_odd_level {
            let mut lvl = max_level;
            while lvl >= min_odd {
                let mut i = 0;
                while i < runs.len() {
                    if runs[i].level >= lvl {
                        let start = i;
                        while i < runs.len() && runs[i].level >= lvl {
                            i += 1;
                        }
                        runs[start..i].reverse();
                    } else {
                        i += 1;
                    }
                }
                if lvl == 0 {
                    break;
                }
                lvl -= 1;
            }
        }
        runs
    }

    pub fn visual_reorder_text(text: &str, base_dir: BaseDirection) -> String {
        let runs = resolve_bidi_runs(text, base_dir);
        let mut out = String::with_capacity(text.len());
        for run in &runs {
            let s = run.slice(text);
            let iter = s.chars().filter(|&ch| !classify_char(ch).is_x9_removed());
            if run.is_rtl() {
                for ch in iter.collect::<Vec<_>>().into_iter().rev() {
                    out.push(mirror_bracket(ch).unwrap_or(ch));
                }
            } else {
                for ch in iter {
                    out.push(ch);
                }
            }
        }
        out
    }

    pub fn visual_byte_ranges(text: &str, base_dir: BaseDirection) -> Vec<Range<usize>> {
        let runs = resolve_bidi_runs(text, base_dir);
        let mut out = Vec::new();
        for run in &runs {
            let s = run.slice(text);
            let base = run.byte_range.start;
            let ranges = s
                .char_indices()
                .filter(|&(_, ch)| !classify_char(ch).is_x9_removed())
                .map(|(off, ch)| (base + off)..(base + off + ch.len_utf8()));
            if run.is_rtl() {
                for r in ranges.collect::<Vec<_>>().into_iter().rev() {
                    out.push(r);
                }
            } else {
                for r in ranges {
                    out.push(r);
                }
            }
        }
        out
    }
}

#[test]
fn exhaustive_ascii_swar_lanes_and_rtl_base_never_shortcuts() {
    // Every ASCII byte 0x00..=0x7F in every lane 0..8 of a 16-byte buffer must match the oracle.
    for byte in 0u8..=0x7F {
        for lane in 0..8usize {
            let mut buf = [b'a'; 16];
            buf[lane] = byte;
            let s = std::str::from_utf8(&buf).unwrap();
            for dir in [BaseDirection::Auto, BaseDirection::Ltr, BaseDirection::Rtl] {
                assert_eq!(
                    resolve_base_level(s, dir),
                    ref_oracle::resolve_base_level(s, dir),
                    "base_level mismatch byte=0x{byte:02x} lane={lane} dir={dir:?}"
                );
                assert_eq!(
                    resolve_bidi_runs(s, dir),
                    ref_oracle::resolve_bidi_runs(s, dir),
                    "runs mismatch byte=0x{byte:02x} lane={lane} dir={dir:?}"
                );
                assert_eq!(
                    visual_reorder_text(s, dir),
                    ref_oracle::visual_reorder_text(s, dir),
                    "visual mismatch byte=0x{byte:02x} lane={lane} dir={dir:?}"
                );
                assert_eq!(
                    visual_byte_ranges(s, dir),
                    ref_oracle::visual_byte_ranges(s, dir),
                    "ranges mismatch byte=0x{byte:02x} lane={lane} dir={dir:?}"
                );
            }
        }
    }

    // Explicit guard: BaseDirection::Rtl MUST NEVER take the level-0 ASCII shortcut!
    for sample in ["Hello", "123", "()", "a(b) 123", "foo-bar.rs"] {
        let runs = resolve_bidi_runs(sample, BaseDirection::Rtl);
        let exp = ref_oracle::resolve_bidi_runs(sample, BaseDirection::Rtl);
        assert_eq!(runs, exp, "RTL base mismatch on {sample:?}");
        assert!(
            runs.iter().all(|r| r.level >= 1),
            "RTL base produced level 0 on {sample:?}: {runs:?}"
        );
    }
}

#[test]
fn exhaustive_all_unicode_scalars_fast_path_soundness() {
    // Verify EVERY single Unicode scalar value (all 1,112,064 chars) produces bit-exact
    // `resolve_bidi_runs` and `resolve_base_level` against the reference oracle under Auto & Ltr.
    let mut s = String::with_capacity(8);
    for cp in 0u32..=0x10FFFF {
        let Some(ch) = char::from_u32(cp) else {
            continue;
        };
        s.clear();
        s.push('a');
        s.push(ch);
        s.push('1');
        for dir in [BaseDirection::Auto, BaseDirection::Ltr] {
            let got = resolve_bidi_runs(&s, dir);
            let exp = ref_oracle::resolve_bidi_runs(&s, dir);
            assert_eq!(
                got, exp,
                "Unicode U+{cp:04X} runs mismatch under {dir:?}"
            );
            assert_eq!(
                resolve_base_level(&s, dir),
                ref_oracle::resolve_base_level(&s, dir),
                "Unicode U+{cp:04X} base_level mismatch under {dir:?}"
            );
        }
    }
}

#[test]
fn differential_fuzz_2000_mixed_bidi_cases() {
    let alphabet: &[char] = &[
        'a', 'Z', '0', '9', ' ', '.', ',', ':', '/', '+', '-', '$', '%', '(', ')', '[', ']', '{',
        '}', '<', '>', '\t', '\n', '\0', '\x7F', 'é', 'ß', '«', '»', '‹', '›', '\u{0085}',
        '\u{00A0}', '\u{00AD}', '\u{0301}', '\u{0332}', 'א', 'ב', 'ש', 'م', 'ع', 'ل', '\u{061B}',
        '\u{061C}', '\u{064B}', '\u{0661}', '\u{0662}', '\u{200B}', '\u{200E}', '\u{200F}',
        '\u{2014}', '\u{201C}', '\u{2029}', '\u{202A}', '\u{202B}', '\u{202C}', '\u{202D}',
        '\u{202E}', '\u{2066}', '\u{2067}', '\u{2068}', '\u{2069}', '\u{20D6}', '\u{2329}',
        '\u{232A}', '\u{3008}', '\u{3009}', '\u{FEFF}', '€', '日',
    ];

    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next_u64 = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };

    for case in 0..2_000usize {
        let len = (next_u64() as usize) % 48;
        let mut text = String::new();
        for _ in 0..len {
            let ch = alphabet[(next_u64() as usize) % alphabet.len()];
            text.push(ch);
        }
        for dir in [BaseDirection::Auto, BaseDirection::Ltr, BaseDirection::Rtl] {
            let got_base = resolve_base_level(&text, dir);
            let exp_base = ref_oracle::resolve_base_level(&text, dir);
            assert_eq!(got_base, exp_base, "case {case} dir={dir:?} base mismatch");

            let got_runs = resolve_bidi_runs(&text, dir);
            let exp_runs = ref_oracle::resolve_bidi_runs(&text, dir);
            assert_eq!(got_runs, exp_runs, "case {case} dir={dir:?} runs mismatch");

            let got_vis = visual_reorder_text(&text, dir);
            let exp_vis = ref_oracle::visual_reorder_text(&text, dir);
            assert_eq!(got_vis, exp_vis, "case {case} dir={dir:?} visual mismatch");

            let got_ranges = visual_byte_ranges(&text, dir);
            let exp_ranges = ref_oracle::visual_byte_ranges(&text, dir);
            assert_eq!(
                got_ranges, exp_ranges,
                "case {case} dir={dir:?} ranges mismatch"
            );
        }
    }
}

#[test]
fn bench_paired_brackets_on_vs_naive_on2() {
    // Worst-case deeply nested paired brackets (60-deep envelope wrapping 2,000 inner
    // neutral pairs + Arabic/Hebrew at the end) to falsify O(N^2) inner & backward scans.
    let mut para = String::new();
    for _ in 0..1_000 {
        para.push_str(". ");
    }
    for d in 0..60usize {
        para.push(if d % 2 == 0 { '(' } else { '[' });
    }
    for i in 0..2_000usize {
        if i % 5 == 0 {
            para.push_str("() ");
        } else {
            para.push_str(" . ");
        }
    }
    para.push_str("שלום");
    for d in (0..60usize).rev() {
        para.push(if d % 2 == 0 { ')' } else { ']' });
    }

    let got = resolve_bidi_runs(&para, BaseDirection::Ltr);
    let exp = ref_oracle::resolve_bidi_runs(&para, BaseDirection::Ltr);
    assert_eq!(got, exp, "deeply nested paired-bracket output mismatch");

    let (warmup, iters) = if cfg!(debug_assertions) {
        (1, 2)
    } else {
        (2, 9)
    };
    let (opt_min, opt_p50, opt_p99, _) = measure_ns(warmup, iters, || {
        let runs = resolve_bidi_runs(black_box(&para), BaseDirection::Ltr);
        digest_runs(FNV_OFFSET, &runs)
    });
    let (ref_min, ref_p50, ref_p99, _) = measure_ns(warmup, iters, || {
        let runs = ref_oracle::resolve_bidi_runs(black_box(&para), BaseDirection::Ltr);
        digest_runs(FNV_OFFSET, &runs)
    });
    println!(
        "BIDI_BENCH nested_60x_2k:   naive_min={:.3}ms opt_min={:.3}ms speedup={:.2}x (naive_p50={:.3}ms opt_p50={:.3}ms p99={:.3}ms/{:.3}ms)",
        ref_min as f64 / 1e6,
        opt_min as f64 / 1e6,
        ref_min as f64 / opt_min.max(1) as f64,
        ref_p50 as f64 / 1e6,
        opt_p50 as f64 / 1e6,
        ref_p99 as f64 / 1e6,
        opt_p99 as f64 / 1e6,
    );
}
