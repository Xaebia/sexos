// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Exhaustive differential parity tests against the verbatim `origin/master` baseline
//! plus same-process `--release` `black_box` benchmarks for `sex-keymap`.

use core::hint::black_box;
use sex_keymap::{code, compose, layouts, Keyboard, Typed};
use std::time::Instant;

#[allow(dead_code)]
#[path = "../src/compose_data.rs"]
mod compose_data;

// ============================================================================
// Verbatim `origin/master` Baseline Implementation
// ============================================================================

mod baseline {
    use super::compose_data::{ACCENTED, SEQUENCES};
    use sex_keymap::{code, compose::Seq, layouts, Sym, Typed, MAX_CHOSEN};

    const CODES: usize = 0x80;

    pub fn us_code(letter: char) -> Option<u8> {
        let us = &layouts::ALL[0];
        for (row, codes) in us.rows.iter().zip(layouts::ROW_CODES) {
            for (key, &code) in row.split(' ').zip(codes) {
                if key.starts_with(letter) {
                    return Some(code);
                }
            }
        }
        None
    }

    pub fn by_name(name: &str) -> Option<usize> {
        layouts::ALL.iter().position(|d| d.name == name)
    }

    pub fn accent(mark: char, base: char) -> Option<char> {
        let key = (mark as u32, base as u32);
        ACCENTED
            .binary_search_by(|e| (e.0, e.1).cmp(&key))
            .ok()
            .and_then(|i| char::from_u32(ACCENTED[i].2))
    }

    pub fn spacing(mark: char) -> char {
        match mark as u32 {
            0x300 => '`', 0x301 => '´', 0x302 => '^', 0x303 => '~', 0x304 => '¯', 0x306 => '˘',
            0x307 => '˙', 0x308 => '¨', 0x30A => '˚', 0x30B => '˝', 0x30C => 'ˇ', 0x323 => '.',
            0x327 => '¸', 0x328 => '˛',
            _ => mark,
        }
    }

    pub fn sequence(keys: &[char]) -> Seq {
        if keys.is_empty() || keys.len() > 3 || keys.contains(&'\0') {
            return Seq::Unknown;
        }
        let mut padded = [0u32; 3];
        for (p, k) in padded.iter_mut().zip(keys) {
            *p = *k as u32;
        }
        match SEQUENCES.binary_search_by(|e| e.0.cmp(&padded)) {
            Ok(i) => char::from_u32(SEQUENCES[i].1).map_or(Seq::Unknown, Seq::Done),
            Err(i) => match SEQUENCES.get(i) {
                Some(e) if e.0[..keys.len()] == padded[..keys.len()] => Seq::Prefix,
                _ => Seq::Unknown,
            },
        }
    }

    fn decode_level(c: char) -> Sym {
        if ('\u{300}'..='\u{36f}').contains(&c) {
            Sym::Dead(c)
        } else if c == '\0' {
            Sym::None
        } else {
            Sym::Char(c)
        }
    }

    pub struct BaselineKeyboard {
        table: [[Sym; 4]; CODES],
        chosen: [u8; MAX_CHOSEN],
        chosen_len: usize,
        active: usize,
        alt_gr_composes: bool,
        shift: u8,
        ctrl: u8,
        alt: bool,
        alt_gr: bool,
        caps: bool,
        dead: Option<char>,
        composing: bool,
        compose: [char; 3],
        compose_len: usize,
        ready: bool,
    }

    impl BaselineKeyboard {
        pub const fn new() -> Self {
            Self {
                table: [[Sym::None; 4]; CODES],
                chosen: [0; MAX_CHOSEN],
                chosen_len: 1,
                active: 0,
                alt_gr_composes: true,
                shift: 0,
                ctrl: 0,
                alt: false,
                alt_gr: false,
                caps: false,
                dead: None,
                composing: false,
                compose: ['\0'; 3],
                compose_len: 0,
                ready: false,
            }
        }
        fn ready(&mut self) {
            if !self.ready {
                self.choose(["us"]);
            }
        }
        fn load(&mut self, index: usize) -> bool {
            let Some(def) = layouts::ALL.get(index) else { return false };
            let mut table = [[Sym::None; 4]; CODES];
            for (row, codes) in def.rows.iter().zip(layouts::ROW_CODES) {
                let mut keys = row.split(' ');
                for &c in codes {
                    let Some(key) = keys.next() else { return false };
                    let mut levels = key.chars();
                    for level in 0..4 {
                        table[c as usize][level] = levels.next().map_or(Sym::None, decode_level);
                    }
                    if levels.next().is_some() || table[c as usize][0] == Sym::None {
                        return false;
                    }
                }
                if keys.next().is_some() {
                    return false;
                }
            }
            self.alt_gr_composes = table.iter().all(|k| matches!(k[2], Sym::None));
            if self.alt_gr_composes {
                self.alt_gr = false;
            }
            table[code::SPACE as usize] =
                [Sym::Char(' '), Sym::Char(' '), Sym::Char('\u{a0}'), Sym::Char('\u{a0}')];
            table[code::KEYPAD_STAR as usize] = [Sym::Char('*'); 4];
            table[code::KEYPAD_MINUS as usize] = [Sym::Char('-'); 4];
            table[code::KEYPAD_PLUS as usize] = [Sym::Char('+'); 4];
            self.table = table;
            self.dead = None;
            self.composing = false;
            self.compose_len = 0;
            true
        }
        pub fn choose<'a>(&mut self, names: impl IntoIterator<Item = &'a str>) -> bool {
            let mut chosen = [0u8; MAX_CHOSEN];
            let mut n = 0;
            for name in names {
                if let Some(i) = by_name(name.trim()) {
                    if n < MAX_CHOSEN && !chosen[..n].contains(&(i as u8)) {
                        chosen[n] = i as u8;
                        n += 1;
                    }
                }
            }
            if n == 0 || !self.load(chosen[0] as usize) {
                return false;
            }
            self.chosen = chosen;
            self.chosen_len = n;
            self.active = 0;
            self.ready = true;
            true
        }
        pub fn choose_keeping_active<'a>(&mut self, names: impl IntoIterator<Item = &'a str>) -> bool {
            let prev = self.ready.then(|| self.layout().name);
            let mut chosen = [0u8; MAX_CHOSEN];
            let mut n = 0;
            for name in names {
                if let Some(i) = by_name(name.trim()) {
                    if n < MAX_CHOSEN && !chosen[..n].contains(&(i as u8)) {
                        chosen[n] = i as u8;
                        n += 1;
                    }
                }
            }
            if n == 0 {
                return false;
            }
            let active_idx = prev
                .and_then(|name| (0..n).find(|&idx| layouts::ALL[chosen[idx] as usize].name == name))
                .unwrap_or(0);
            if !self.load(chosen[active_idx] as usize) {
                return false;
            }
            self.chosen = chosen;
            self.chosen_len = n;
            self.active = active_idx;
            self.ready = true;
            true
        }
        pub fn next_layout(&mut self) -> &'static layouts::Def {
            self.ready();
            let next = (self.active + 1) % self.chosen_len;
            if self.load(self.chosen[next] as usize) {
                self.active = next;
            }
            self.layout()
        }
        pub fn layout(&self) -> &'static layouts::Def {
            &layouts::ALL[self.chosen[self.active] as usize]
        }
        pub fn pending(&self) -> bool {
            self.dead.is_some() || self.composing
        }
        pub fn observe(&mut self, c: u8, value: u64) -> bool {
            self.ready();
            let down = value != 0;
            let bit = |c: u8| if c == code::SHIFT_LEFT || c == code::CTRL_LEFT { 1 } else { 2 };
            match c {
                code::SHIFT_LEFT | code::SHIFT_RIGHT => {
                    if down { self.shift |= bit(c) } else { self.shift &= !bit(c) }
                }
                code::CTRL_LEFT | code::CTRL_RIGHT => {
                    if down { self.ctrl |= bit(c) } else { self.ctrl &= !bit(c) }
                }
                code::ALT_LEFT => self.alt = down,
                code::ALT_GR => {
                    if self.alt_gr_composes {
                        if value == 1 {
                            self.start_compose();
                        }
                    } else {
                        self.alt_gr = down;
                    }
                }
                code::CAPS_LOCK => {
                    if value == 1 {
                        self.caps = !self.caps;
                    }
                }
                code::MENU if !self.alt_gr_composes => {
                    if value == 1 {
                        self.start_compose();
                    }
                }
                _ => return false,
            }
            true
        }
        fn start_compose(&mut self) {
            self.dead = None;
            self.composing = !self.composing;
            self.compose_len = 0;
        }
        pub fn sym(&self, c: u8) -> Sym {
            let Some(levels) = self.table.get(c as usize) else { return Sym::None };
            let mut shift = self.shift != 0;
            if self.caps {
                if let Sym::Char(ch) = levels[0] {
                    if ch.is_alphabetic() && levels[1] != levels[0] {
                        shift = !shift;
                    }
                }
            }
            let level = shift as usize + 2 * self.alt_gr as usize;
            match levels[level] {
                Sym::None if level == 3 => levels[2],
                s => s,
            }
        }
        pub fn shortcut_code(&mut self, c: u8) -> u8 {
            self.ready();
            match self.table.get(c as usize).map(|levels| levels[0]) {
                Some(Sym::Char(ch)) if ch.is_ascii_lowercase() => us_code(ch).unwrap_or(c),
                _ => c,
            }
        }
        pub fn press(&mut self, c: u8) -> Typed {
            self.ready();
            if self.ctrl != 0 || self.alt {
                return Typed::None;
            }
            let sym = self.sym(c);
            if self.composing {
                let key = match sym {
                    Sym::Char(ch) => ch,
                    Sym::Dead(m) => spacing(m),
                    Sym::None => {
                        self.composing = false;
                        self.compose_len = 0;
                        return Typed::None;
                    }
                };
                if self.compose_len >= self.compose.len() {
                    self.composing = false;
                    self.compose_len = 0;
                    return Typed::Pending;
                }
                self.compose[self.compose_len] = key;
                self.compose_len += 1;
                return match sequence(&self.compose[..self.compose_len]) {
                    Seq::Done(ch) => {
                        self.composing = false;
                        self.compose_len = 0;
                        Typed::Char(ch)
                    }
                    Seq::Prefix if self.compose_len < self.compose.len() => Typed::Pending,
                    _ => {
                        self.composing = false;
                        self.compose_len = 0;
                        Typed::Pending
                    }
                };
            }
            match (self.dead.take(), sym) {
                (_, Sym::None) => Typed::None,
                (None, Sym::Dead(m)) => {
                    self.dead = Some(m);
                    Typed::Pending
                }
                (None, Sym::Char(ch)) => Typed::Char(ch),
                (Some(d), Sym::Dead(m)) if d == m => Typed::Char(spacing(d)),
                (Some(_), Sym::Dead(m)) => {
                    self.dead = Some(m);
                    Typed::Pending
                }
                (Some(d), Sym::Char(' ')) => Typed::Char(spacing(d)),
                (Some(d), Sym::Char(ch)) => Typed::Char(accent(d, ch).unwrap_or(ch)),
            }
        }
    }
}

// ============================================================================
// Exhaustive Differential Parity Tests
// ============================================================================

#[test]
fn parity_us_code_and_by_name_exhaustive() {
    for cp in 0u32..=0x300 {
        if let Some(ch) = char::from_u32(cp) {
            assert_eq!(layouts::us_code(ch), baseline::us_code(ch), "us_code({ch:?})");
        }
    }
    for ch in ['€', 'ß', 'ö', '你', 'あ', '\u{10FFFF}'] {
        assert_eq!(layouts::us_code(ch), baseline::us_code(ch), "us_code({ch:?})");
    }

    for def in &layouts::ALL {
        assert_eq!(layouts::by_name(def.name), baseline::by_name(def.name));
    }
    for probe in [
        "", " ", "US", "us ", " us", "u", "us-dvorak2", "zz", "aa", "0", "9", "\u{7f}", "你",
        "de-ch", "fr-ca", "zh", "ko", "vi", "jp2", "ara2",
    ] {
        assert_eq!(layouts::by_name(probe), baseline::by_name(probe), "by_name({probe:?})");
    }
}

#[test]
fn parity_all_layouts_all_scancodes_all_modifiers() {
    // Before ready(): sym must match baseline (all Sym::None).
    let fresh_new = Keyboard::new();
    let fresh_old = baseline::BaselineKeyboard::new();
    for sc in 0u8..=255 {
        assert_eq!(fresh_new.sym(sc), fresh_old.sym(sc), "pre-ready sym({sc:#x})");
    }

    for def in &layouts::ALL {
        for mods in 0u8..8 {
            let shift = (mods & 1) != 0;
            let caps = (mods & 2) != 0;
            let altgr = (mods & 4) != 0;

            let mut new_kb = Keyboard::new();
            let mut old_kb = baseline::BaselineKeyboard::new();
            assert_eq!(new_kb.choose([def.name]), old_kb.choose([def.name]));

            if shift {
                assert_eq!(new_kb.observe(code::SHIFT_LEFT, 1), old_kb.observe(code::SHIFT_LEFT, 1));
            }
            if caps {
                assert_eq!(new_kb.observe(code::CAPS_LOCK, 1), old_kb.observe(code::CAPS_LOCK, 1));
            }
            if altgr {
                assert_eq!(new_kb.observe(code::ALT_GR, 1), old_kb.observe(code::ALT_GR, 1));
            }

            for sc in 0u8..=255 {
                assert_eq!(
                    new_kb.sym(sc),
                    old_kb.sym(sc),
                    "sym layout={} mods={mods:#b} sc={sc:#x}",
                    def.name
                );
                assert_eq!(
                    new_kb.shortcut_code(sc),
                    old_kb.shortcut_code(sc),
                    "shortcut_code layout={} sc={sc:#x}",
                    def.name
                );
            }
        }
    }
}

#[test]
fn parity_compose_accent_spacing_and_sequences_exhaustive() {
    for m in 0x2F0u32..=0x370 {
        let mc = char::from_u32(m).unwrap();
        assert_eq!(compose::spacing(mc), baseline::spacing(mc), "spacing({m:#x})");
        for b in 0u32..=0x4FF {
            let bc = char::from_u32(b).unwrap();
            assert_eq!(
                compose::accent(mc, bc),
                baseline::accent(mc, bc),
                "accent({m:#x}, {b:#x})"
            );
        }
    }

    // Every entry in SEQUENCES + all its prefixes + misses + NUL sentinels.
    for &(keys, _) in &compose_data::SEQUENCES {
        let c0 = char::from_u32(keys[0]).unwrap();
        assert_eq!(compose::sequence(&[c0]), baseline::sequence(&[c0]));
        if keys[1] != 0 {
            let c1 = char::from_u32(keys[1]).unwrap();
            assert_eq!(compose::sequence(&[c0, c1]), baseline::sequence(&[c0, c1]));
            if keys[2] != 0 {
                let c2 = char::from_u32(keys[2]).unwrap();
                assert_eq!(compose::sequence(&[c0, c1, c2]), baseline::sequence(&[c0, c1, c2]));
            }
        }
    }

    // All 1-char ASCII queries and edge cases.
    for b in 0u8..=127 {
        let c = b as char;
        assert_eq!(compose::sequence(&[c]), baseline::sequence(&[c]));
        assert_eq!(compose::sequence(&[c, '\0']), baseline::sequence(&[c, '\0']));
        assert_eq!(compose::sequence(&['-', c]), baseline::sequence(&['-', c]));
    }
    for edge in [
        &[][..],
        &['\0'],
        &['\'', '\0'],
        &['-', '-', '\0'],
        &['-', '-', '-', '-'],
        &['\u{00A0}'],
        &['\u{00A0}', '\u{00A0}'],
        &['€', 'e'],
        &['你', '好'],
    ] {
        assert_eq!(compose::sequence(edge), baseline::sequence(edge), "seq({edge:?})");
    }
}

#[test]
fn parity_stateful_typing_dead_keys_compose_and_switching() {
    let mut new_kb = Keyboard::new();
    let mut old_kb = baseline::BaselineKeyboard::new();

    // Verify lazy init via press + choose_keeping_active + next_layout + dead keys + compose.
    assert_eq!(new_kb.press(0x15), old_kb.press(0x15));
    assert_eq!(
        new_kb.choose_keeping_active(["de", "us", "fr", "gr", "ara"]),
        old_kb.choose_keeping_active(["de", "us", "fr", "gr", "ara"])
    );
    assert_eq!(new_kb.layout().name, old_kb.layout().name);

    let mut lcg = 0x5EED_CAFE_1234_5678u64;
    for step in 0..4000u32 {
        lcg = lcg.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let op = ((lcg >> 56) as u8) % 10;
        let sc = ((lcg >> 40) as u8) % 0x90; // includes >= 0x7F out-of-range scancodes
        let val = ((lcg >> 32) & 3) as u64;
        match op {
            0..=5 => {
                assert_eq!(new_kb.press(sc), old_kb.press(sc), "step {step} press({sc:#x})");
            }
            6..=8 => {
                let mod_sc = match sc % 8 {
                    0 => code::SHIFT_LEFT,
                    1 => code::SHIFT_RIGHT,
                    2 => code::CTRL_LEFT,
                    3 => code::ALT_LEFT,
                    4 => code::ALT_GR,
                    5 => code::CAPS_LOCK,
                    6 => code::MENU,
                    _ => sc,
                };
                assert_eq!(
                    new_kb.observe(mod_sc, val),
                    old_kb.observe(mod_sc, val),
                    "step {step} observe({mod_sc:#x}, {val})"
                );
            }
            _ => {
                assert_eq!(new_kb.next_layout().name, old_kb.next_layout().name);
            }
        }
        assert_eq!(new_kb.pending(), old_kb.pending(), "step {step} pending");
    }
}

// ============================================================================
// Same-Process `--release` Benchmarks
// ============================================================================

#[test]
fn bench_sex_keymap_before_vs_after() {
    let iters_switch = 20_000usize;
    let iters_key = 500_000usize;
    let iters_lookup = 500_000usize;

    // 1. Layout switching (Keyboard::next_layout -> load)
    let mut old_kb = baseline::BaselineKeyboard::new();
    old_kb.choose(["us", "de", "fr", "es", "ru", "gr", "ara", "pl"]);
    let t0 = Instant::now();
    let mut acc_old = 0usize;
    for _ in 0..iters_switch {
        acc_old ^= black_box(old_kb.next_layout().name.len());
    }
    let old_switch_ns = t0.elapsed().as_nanos() as f64 / iters_switch as f64;

    let mut new_kb = Keyboard::new();
    new_kb.choose(["us", "de", "fr", "es", "ru", "gr", "ara", "pl"]);
    let t0 = Instant::now();
    let mut acc_new = 0usize;
    for _ in 0..iters_switch {
        acc_new ^= black_box(new_kb.next_layout().name.len());
    }
    let new_switch_ns = t0.elapsed().as_nanos() as f64 / iters_switch as f64;
    assert_eq!(acc_old, acc_new);

    // 2. Key translation with Caps Lock + shortcut_code on DE layout
    let codes: [u8; 16] = [0x10, 0x11, 0x12, 0x15, 0x1A, 0x1E, 0x1F, 0x20, 0x27, 0x28, 0x2C, 0x2E, 0x31, 0x32, 0x39, 0x0C];
    old_kb.choose(["de"]);
    old_kb.observe(code::CAPS_LOCK, 1);
    let t0 = Instant::now();
    let mut sum_old = 0u64;
    for i in 0..iters_key {
        let sc = black_box(codes[i & 15]);
        if let Typed::Char(c) = old_kb.press(sc) {
            sum_old = sum_old.wrapping_add(c as u64);
        }
        sum_old = sum_old.wrapping_add(old_kb.shortcut_code(sc) as u64);
    }
    let old_key_ns = t0.elapsed().as_nanos() as f64 / iters_key as f64;

    new_kb.choose(["de"]);
    new_kb.observe(code::CAPS_LOCK, 1);
    let t0 = Instant::now();
    let mut sum_new = 0u64;
    for i in 0..iters_key {
        let sc = black_box(codes[i & 15]);
        if let Typed::Char(c) = new_kb.press(sc) {
            sum_new = sum_new.wrapping_add(c as u64);
        }
        sum_new = sum_new.wrapping_add(new_kb.shortcut_code(sc) as u64);
    }
    let new_key_ns = t0.elapsed().as_nanos() as f64 / iters_key as f64;
    assert_eq!(sum_old, sum_new);

    // 3. compose::accent + compose::sequence + layouts::us_code + layouts::by_name
    let accent_pairs: [(char, char); 8] = [
        ('\u{301}', 'e'), ('\u{300}', 'a'), ('\u{302}', 'u'), ('\u{308}', 'o'),
        ('\u{303}', 'n'), ('\u{301}', 'α'), ('\u{301}', 'c'), ('\u{302}', 'z'),
    ];
    let seq_queries: [&[char]; 8] = [
        &['o'], &['o', '"'], &['=', 'e'], &['-', '-', '-'],
        &['s', 's'], &['\'', 'e'], &['c', '/'], &['q', 'q'],
    ];
    let names = ["us", "de", "fr", "zh-pinyin", "ko-2set", "vi-telex", "ara", "jp"];

    let t0 = Instant::now();
    let mut l_old = 0u64;
    for i in 0..iters_lookup {
        let (m, b) = black_box(accent_pairs[i & 7]);
        l_old = l_old.wrapping_add(baseline::accent(m, b).map_or(0, |c| c as u64));
        l_old = l_old.wrapping_add(match baseline::sequence(black_box(seq_queries[i & 7])) {
            compose::Seq::Done(c) => c as u64,
            compose::Seq::Prefix => 1,
            compose::Seq::Unknown => 0,
        });
        l_old = l_old.wrapping_add(baseline::us_code(black_box((b'a' + (i as u8 % 26)) as char)).unwrap_or(0) as u64);
        l_old = l_old.wrapping_add(baseline::by_name(black_box(names[i & 7])).unwrap_or(0) as u64);
    }
    let old_lookup_ns = t0.elapsed().as_nanos() as f64 / iters_lookup as f64;

    let t0 = Instant::now();
    let mut l_new = 0u64;
    for i in 0..iters_lookup {
        let (m, b) = black_box(accent_pairs[i & 7]);
        l_new = l_new.wrapping_add(compose::accent(m, b).map_or(0, |c| c as u64));
        l_new = l_new.wrapping_add(match compose::sequence(black_box(seq_queries[i & 7])) {
            compose::Seq::Done(c) => c as u64,
            compose::Seq::Prefix => 1,
            compose::Seq::Unknown => 0,
        });
        l_new = l_new.wrapping_add(layouts::us_code(black_box((b'a' + (i as u8 % 26)) as char)).unwrap_or(0) as u64);
        l_new = l_new.wrapping_add(layouts::by_name(black_box(names[i & 7])).unwrap_or(0) as u64);
    }
    let new_lookup_ns = t0.elapsed().as_nanos() as f64 / iters_lookup as f64;
    assert_eq!(l_old, l_new);

    println!(
        "[bench.sex_keymap] switch: {:.1} ns -> {:.1} ns ({:.2}x) | press+shortcut(caps): {:.1} ns -> {:.1} ns ({:.2}x) | accent+seq+us_code+by_name: {:.1} ns -> {:.1} ns ({:.2}x)",
        old_switch_ns, new_switch_ns, old_switch_ns / new_switch_ns.max(0.01),
        old_key_ns, new_key_ns, old_key_ns / new_key_ns.max(0.01),
        old_lookup_ns, new_lookup_ns, old_lookup_ns / new_lookup_ns.max(0.01),
    );
}
