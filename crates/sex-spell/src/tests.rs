// SPDX-License-Identifier: GPL-3.0-only

use super::*;

#[test]
fn recognizes_prose_contractions_suffixes_and_sexos_terms() {
    let eng = SpellEngine::new();
    for valid in [
        "hello", "world", "Hello", "WORLD", "preferences", "available", "connection",
        "don't", "can't", "I'm", "we’re", "friend’s", "cities", "stopped", "making",
        "running", "written", "earlier", "happily", "darkness", "movement", "readable",
        "usable", "teeth", "children", "well-known",
        "SexOS", "SilkBar", "Spindle", "Tether", "Tailor", "Quil", "Tatami", "Qupid",
        "Kaleidoscope", "Geist", "silkbar", "sexos",
    ] {
        assert!(eng.check_word(valid), "expected valid: {valid}");
    }
}

#[test]
fn rejects_misspellings_and_respects_orthographic_guards() {
    let eng = SpellEngine::new();
    for bad in [
        "teh", "recieve", "adn", "wiht", "dont", "cant", "im", "seperate",
        "definately", "thier", "wierd", "helllo", "wrold", "speling", "thiss",
        "boxs", "wishs", "TEH", "Recieve",
    ] {
        assert!(!eng.check_word(bad), "expected misspelled: {bad}");
    }
}

#[test]
fn skips_code_urls_numbers_snake_case_and_camel_case() {
    let eng = SpellEngine::new();
    for skip in [
        "https://example.com/weird_slug/foo",
        "http://localhost:8080/api/v1",
        "user@example.org",
        "/usr/local/bin/mytool",
        "snake_case_ident",
        "__private_var",
        "camelCaseVar",
        "myWidgetHelper",
        "RichTextInput",
        "std::vec::Vec",
        "main.rs",
        "v2",
        "0xdeadbeef",
        "12345",
        "UUID",
        "SIMD",
        "`inline_code`",
    ] {
        assert!(eng.check_word(skip), "expected skipped: {skip}");
    }
}

#[test]
fn learned_and_ignored_ring_buffer_overrides_spellcheck_and_autocorrect() {
    let mut eng = SpellEngine::new();
    assert!(!eng.check_word("foozballz"));
    eng.learn_word("Foozballz");
    assert!(eng.check_word("foozballz"));
    assert!(eng.check_word("FOOZBALLZ"));

    eng.ignore_word("teh");
    assert!(eng.check_word("teh"));
    assert_eq!(eng.autocorrect_on_space("teh"), None);

    let mut ring = RingWordSet::<3>::new();
    ring.insert("alpha");
    ring.insert("beta");
    ring.insert("gamma");
    ring.insert("beta"); // duplicate does not evict alpha
    assert!(ring.contains("ALPHA"));
    ring.insert("delta"); // evicts oldest ("alpha")
    assert!(!ring.contains("alpha"));
    assert!(ring.contains("beta"));
    assert!(ring.contains("gamma"));
    assert!(ring.contains("delta"));
}

#[test]
fn suggest_returns_top_ranked_damerau_and_phonetic_fixes() {
    let eng = SpellEngine::new();
    let mut out = [WordBuf::new(); 3];

    let n = eng.suggest("recieve", &mut out);
    assert!(n >= 1);
    assert_eq!(out[0].as_str(), "receive");

    let n = eng.suggest("Teh", &mut out);
    assert!(n >= 1);
    assert_eq!(out[0].as_str(), "The");

    let n = eng.suggest("helllo", &mut out);
    assert!(n >= 1);
    assert_eq!(out[0].as_str(), "hello");

    let n = eng.suggest("wrold", &mut out);
    assert!(n >= 1);
    assert_eq!(out[0].as_str(), "world");

    let n = eng.suggest("speling", &mut out);
    assert!(n >= 1);
    assert_eq!(out[0].as_str(), "spelling");

    let n = eng.suggest("cant", &mut out);
    assert!(n >= 1);
    assert_eq!(out[0].as_str(), "can't");

    let n = eng.suggest("fone", &mut out);
    assert!(n >= 1);
    assert_eq!(out[0].as_str(), "phone");
}

#[test]
fn predict_completion_returns_unambiguous_high_freq_suffixes() {
    let eng = SpellEngine::new();
    assert_eq!(eng.predict_completion("pr"), None, "needs >= 3 chars");
    assert_eq!(eng.predict_completion("pref").map(|w| w).as_ref().map(|w| w.as_str()), Some("erences"));
    assert_eq!(eng.predict_completion("avail").as_ref().map(|w| w.as_str()), Some("able"));
    assert_eq!(eng.predict_completion("connec").as_ref().map(|w| w.as_str()), Some("tion"));
    assert_eq!(eng.predict_completion("settin").as_ref().map(|w| w.as_str()), Some("gs"));
    assert_eq!(eng.predict_completion("Silk").as_ref().map(|w| w.as_str()), Some("Bar"));
    // Already common exact word should not nag with suffix completion
    assert_eq!(eng.predict_completion("the"), None);
    assert_eq!(eng.predict_completion("with"), None);
}

#[test]
fn autocorrect_on_space_covers_common_typos_and_case() {
    let eng = SpellEngine::new();
    let cases = [
        ("teh", "the"),
        ("Teh", "The"),
        ("TEH", "THE"),
        ("recieve", "receive"),
        ("adn", "and"),
        ("wiht", "with"),
        ("dont", "don't"),
        ("Dont", "Don't"),
        ("cant", "can't"),
        ("im", "I'm"),
        ("seperate", "separate"),
        ("definately", "definitely"),
    ];
    for (typo, expected) in cases {
        let got = eng.autocorrect_on_space(typo);
        assert_eq!(got.as_ref().map(|w| w.as_str()), Some(expected), "typo={typo}");
    }
    assert_eq!(eng.autocorrect_on_space("hello"), None);
}

#[test]
fn scan_misspelled_respects_mode_and_finds_exact_byte_spans() {
    let eng = SpellEngine::new();
    let text = "Visit https://example.com/bad_slug for teh recieve snake_case_bad myCamelToken.";
    let mut spans = [WordSpan { start: 0, end: 0 }; 8];
    let mut n = 0usize;
    eng.scan_misspelled(text, TextMode::Prose, |s| {
        if n < spans.len() {
            spans[n] = s;
            n += 1;
        }
    });
    assert_eq!(n, 2);
    assert_eq!(&text[spans[0].start..spans[0].end], "teh");
    assert_eq!(&text[spans[1].start..spans[1].end], "recieve");

    // Disabled in Code / Password / Url / Terminal modes
    for mode in [TextMode::Code, TextMode::Password, TextMode::Url, TextMode::Terminal] {
        let mut count = 0usize;
        eng.scan_misspelled(text, mode, |_| count += 1);
        assert_eq!(count, 0, "mode={mode:?}");
    }
}

#[test]
fn active_word_prefix_and_word_span_at_handle_boundaries() {
    let text = "foo_pre hello pref";
    assert_eq!(active_word_prefix_at(text, 7), None, "skip snake_case suffix");
    assert_eq!(active_word_prefix_at(text, text.len()), Some((14, "pref")));
    assert_eq!(active_word_prefix_at("prefer", 4), None, "mid-word cursor must not predict");

    assert_eq!(word_span_at("hello, recieve!", 9), Some(WordSpan { start: 7, end: 14 }));
    assert_eq!(word_span_at("hello, recieve!", 5), Some(WordSpan { start: 0, end: 5 }));
    assert_eq!(word_span_at("hello  world", 6), None);
}

fn suggest_reference(eng: &SpellEngine, raw: &str, out: &mut [WordBuf; 3]) -> usize {
    *out = [WordBuf::new(); 3];
    let trimmed = strip_edge_punct(raw);
    if trimmed.is_empty() || trimmed.len() >= 30 {
        return 0;
    }
    let Some(lower_buf) = normalize_ascii_lower(trimmed) else { return 0 };
    let lower = lower_buf.as_str();
    let q = lower.as_bytes();
    let q_mask = char_mask(q);

    let mut best_words: [WordBuf; 3] = [WordBuf::new(); 3];
    let mut best_scores: [i32; 3] = [i32::MIN; 3];
    let mut count = 0usize;

    let mut push_cand = |cand: &str, score: i32| {
        let formatted = format_suggestion(trimmed, cand);
        if formatted.as_str() == trimmed {
            return;
        }
        for i in 0..count {
            if best_words[i].as_str() == formatted.as_str() {
                if score > best_scores[i] {
                    best_scores[i] = score;
                    sort_top3_ref(&mut best_words, &mut best_scores, count);
                }
                return;
            }
        }
        if count < 3 {
            best_words[count] = formatted;
            best_scores[count] = score;
            count += 1;
            sort_top3_ref(&mut best_words, &mut best_scores, count);
        } else if score > best_scores[2] {
            best_words[2] = formatted;
            best_scores[2] = score;
            sort_top3_ref(&mut best_words, &mut best_scores, 3);
        }
    };

    fn sort_top3_ref(words: &mut [WordBuf; 3], scores: &mut [i32; 3], count: usize) {
        for i in 1..count {
            let mut j = i;
            while j > 0 && scores[j] > scores[j - 1] {
                scores.swap(j, j - 1);
                words.swap(j, j - 1);
                j -= 1;
            }
        }
    }

    fn score_ref(q: &[u8], q_mask: u32, cand: &[u8], tier: u8, learned: bool) -> Option<i32> {
        if q.len().abs_diff(cand.len()) > 2 {
            return None;
        }
        let c_mask = char_mask(cand);
        let phonetic_bonus = phonetic_similarity_bonus(q, cand);
        if phonetic_bonus == 0 {
            if (q_mask & !c_mask).count_ones() > 2 || (c_mask & !q_mask).count_ones() > 2 {
                return None;
            }
        }
        let dist = damerau_levenshtein(q, cand);
        if dist > 2 {
            return None;
        }
        let mut score = (3 - dist as i32) * 10_000 + (tier as i32) * 25 + phonetic_bonus;
        if q.first() == cand.first() {
            score += 350;
        }
        if q.len() == cand.len() {
            score += 120;
        }
        if learned {
            score += 600;
        }
        Some(score)
    }

    if let Some(auto) = lookup_autocorrect(lower) {
        push_cand(auto, 90_000);
    }
    for lw in eng.learned.iter() {
        if let Some(score) = score_ref(q, q_mask, lw.as_bytes(), 230, true) {
            push_cand(lw, score);
        }
    }
    for &entry in lexicon::LEXICON_ENTRIES {
        let (cand, tier) = entry_word_tier(entry);
        if let Some(score) = score_ref(q, q_mask, cand.as_bytes(), tier, false) {
            push_cand(cand, score);
        }
    }
    out[..count].copy_from_slice(&best_words[..count]);
    count
}

const PARITY_TYPOS: &[&str] = &[
    // Length 1-2
    "a", "z", "x", "q", "i", "th", "fo", "yr", "im", "iw", "ok", "no", "ab", "ba", "ca",
    // Short (3-4)
    "teh", "adn", "wiht", "wtih", "fone", "cant", "dont", "wont", "tht", "whn", "abtu",
    "Teh", "TEH", "WIHT", "Adn", "FONE", "i'm", "wasnt", "arnt", "wher", "yuo", "mroe",
    "jsut", "hvae", "wnat", "taht", "wht", "fro", "nad", "waht", "wehn", "tyep", "usre",
    "wrod", "txet", "fiel", "dota", "nmae", "knew", "new", "noot", "wrte", "rite", "nife",
    "nock", "fone", "faze", "fizz", "phun", "phish", "phat", "phast", "phrog",
    // Medium (5-8)
    "wrold", "helllo", "speling", "recieve", "seperate", "algoritm", "thier", "wierd",
    "adress", "belive", "untill", "occured", "buisness", "calender", "commited", "concious",
    "foriegn", "freind", "goverment", "grammer", "happend", "knowlege", "languge", "liason",
    "libary", "maintain", "neigbor", "noticable", "parliment", "posession", "beacuase",
    "becuase", "betwen", "chaneg", "chagne", "compelte", "deveolp", "doesnt", "dosent",
    "fucntion", "funtion", "havin", "isnt", "lenght", "messaeg", "mesage", "numebr",
    "offiec", "ohter", "peopel", "probelm", "quiek", "realy", "relpy", "reulst", "screne",
    "smaple", "somethign", "stduy", "systme", "thigns", "tihs", "udpate", "upate", "vlaue",
    "whcih", "whihc", "windwo", "wirte", "withe", "withotu", "workign", "writting", "yuor",
    "Recieve", "SEPERATE", "Algoritm", "WROLD", "HelLlo", "SpElInG", "dont'", "can't",
    "we\u{2019}re", "they\u{2019}ve", "wouldn\u{2019}t", "friend\u{2019}s", "it's",
    "phisics", "fantom", "fotograf", "frenzy", "nuckle", "noodle", "wraught", "rhythm",
    "rythm", "writting", "wromg", "rignht", "neice", "peice", "cheif", "greif", "theif",
    "feild", "yeild", "sheild", "seize", "cease", "cieling", "deceit", "concierge",
    // Long (9-16)
    "occurence", "definately", "preferneces", "availabel", "enviroment", "necesary",
    "independant", "immediatly", "succesful", "accomodate", "embarass", "existance",
    "fourty", "guarentee", "harrass", "mispelling", "persistant", "publically", "questionaire",
    "refered", "religous", "suprise", "tommorow", "truely", "unfortunatly", "internationl",
    "accomodation", "reccomendation", "administraton", "begining", "buisnesses", "categoris",
    "commitee", "compatability", "conscientous", "correspondance", "definatly", "deteriorat",
    "differnce", "disapoint", "embarassment", "exagerate", "familiarit", "forseeable",
    "gaurantee", "grammaticaly", "happendness", "hierarchy", "indispensible", "inoccous",
    "interupt", "irresistable", "liasoning", "manuever", "millenium", "mischievious",
    "neccessary", "noticably", "occasionnally", "occurance", "paralell", "perseverence",
    "playwrite", "posessions", "privelege", "pronounciation", "questionnare", "recieving",
    "recommendaton", "refernce", "resistence", "sacrilegous", "seperated", "supercede",
    "temprature", "threshhold", "tomorow", "transfered", "undersatnd", "vaccuum",
    "phenomenon", "filosofy", "phrenetic", "knickerboker", "wrinkleed",
    // Very long (17-29) & edge cases
    "internationalization", "internationlization", "electroencephalography",
    "counterrevolutionaries", "unconstitutionality", "antidisestablishment",
    "incomprehensibilities", "disproportionately", "characteristically",
    "abcdefghijklmnopqrstuvwxy", "aaaaaaaaaaaaaaaaaaaaaaaaa", "zzzzzzzzzzzzzzzzzzzzzzzzzzzzz",
    // Gibberish / zero-match / punctuation / exact dict
    "xqzvjkwp", "zzzzzzzzzz", "qwertyuiopasdf", "bcdfghjklmnp", "jjjjkkkkllll",
    "hello", "world", "preferences", "available", "connection", "algorithm", "separate",
    "receive", "sexos", "SexOS", "silkbar", "SilkBar", "spindle", "tether", "tailor",
    "(recieve)", "\"teh\"", "seperate!", "algoritm.", "definately?",
    "   ", "", "123456789012345678901234567890",
    // Contractions
    "didnt", "couldnt", "shouldnt", "wouldnt", "havent", "youre", "theyre", "werent",
    "hasnt", "arent", "whats", "wheres", "youd", "youll", "youve", "weve", "ive",
];

#[test]
fn banded_osa_exact_parity_over_1500_pairs() {
    // Crucial edge cases including adjacent transpositions and OSA vs true DL (`"ca"` vs `"abc"`).
    let edge_cases: &[(&[u8], &[u8])] = &[
        (b"", b""),
        (b"", b"a"),
        (b"a", b""),
        (b"", b"ab"),
        (b"ab", b""),
        (b"", b"abc"),
        (b"abc", b""),
        (b"a", b"a"),
        (b"a", b"b"),
        (b"ab", b"ba"),
        (b"ba", b"ab"),
        (b"ca", b"abc"),
        (b"abc", b"ca"),
        (b"ac", b"cba"),
        (b"cba", b"ac"),
        (b"ab", b"bca"),
        (b"abcd", b"badc"),
        (b"abcdef", b"badcfe"),
        (b"abcdef", b"fedcba"),
        (b"teh", b"the"),
        (b"recieve", b"receive"),
        (b"algoritm", b"algorithm"),
        (b"aXbYc", b"baYc"),
        (b"abcdefghijklmnopqrstuvwxyz01234", b"abcdefghijklmnopqrstuvwxyz01235"),
        (b"abcdefghijklmnopqrstuvwxyz0123456789", b"abcdefghijklmnopqrstuvwxyz0123456789"),
        (b"abcdefghijklmnopqrstuvwxyz0123456789", b"abcdefghijklmnopqrstuvwxyz9999999999"),
    ];
    for &(a, b) in edge_cases {
        let exact = damerau_levenshtein(a, b);
        for max_dist in 0..=4 {
            let banded = banded_osa(a, b, max_dist);
            let expected = if exact <= max_dist { exact } else { max_dist + 1 };
            assert_eq!(banded, expected, "edge a={a:?} b={b:?} max_dist={max_dist} exact={exact}");
        }
    }

    // 1,500 deterministic pseudo-random pairs over dense small alphabet {a, b, c, d}.
    let mut rng = 0x9E37_79B9_7F4A_7C15u64;
    let mut next_u64 = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    let mut buf_a = [0u8; 34];
    let mut buf_b = [0u8; 34];
    for case in 0..1500 {
        let la = (next_u64() % 14) as usize;
        let lb = if case % 3 == 0 {
            la
        } else {
            let delta = (next_u64() % 5) as isize - 2;
            (la as isize + delta).clamp(0, 14) as usize
        };
        let alpha = if case % 2 == 0 { 3 } else { 4 };
        for i in 0..la {
            buf_a[i] = b'a' + (next_u64() % alpha) as u8;
        }
        // Half the time mutate buf_a with 1-3 random OSA edits to hit dist 0..=3 heavily.
        if case % 2 == 0 && la > 0 {
            buf_b[..la].copy_from_slice(&buf_a[..la]);
            let mut cur_len = la;
            let ops = (next_u64() % 3) + 1;
            for _ in 0..ops {
                match next_u64() % 4 {
                    0 if cur_len > 1 => {
                        let p = (next_u64() % (cur_len - 1) as u64) as usize;
                        buf_b.swap(p, p + 1);
                    }
                    1 if cur_len > 0 => {
                        let p = (next_u64() % cur_len as u64) as usize;
                        buf_b[p] = b'a' + (next_u64() % alpha) as u8;
                    }
                    2 if cur_len > 0 => {
                        let p = (next_u64() % cur_len as u64) as usize;
                        buf_b.copy_within(p + 1..cur_len, p);
                        cur_len -= 1;
                    }
                    _ if cur_len < 32 => {
                        let p = (next_u64() % (cur_len + 1) as u64) as usize;
                        buf_b.copy_within(p..cur_len, p + 1);
                        buf_b[p] = b'a' + (next_u64() % alpha) as u8;
                        cur_len += 1;
                    }
                    _ => {}
                }
            }
            let a = &buf_a[..la];
            let b = &buf_b[..cur_len];
            let exact = damerau_levenshtein(a, b);
            for max_dist in 0..=3 {
                let expected = if exact <= max_dist { exact } else { max_dist + 1 };
                assert_eq!(banded_osa(a, b, max_dist), expected, "mutated case={case} a={a:?} b={b:?} max_dist={max_dist} exact={exact}");
            }
        } else {
            for i in 0..lb {
                buf_b[i] = b'a' + (next_u64() % alpha) as u8;
            }
            let a = &buf_a[..la];
            let b = &buf_b[..lb];
            let exact = damerau_levenshtein(a, b);
            for max_dist in 0..=3 {
                let expected = if exact <= max_dist { exact } else { max_dist + 1 };
                assert_eq!(banded_osa(a, b, max_dist), expected, "rand case={case} a={a:?} b={b:?} max_dist={max_dist} exact={exact}");
            }
        }
    }
}

#[test]
fn suggest_exact_parity_over_200_diverse_typos() {
    assert!(PARITY_TYPOS.len() >= 200, "expected >= 200 typos, got {}", PARITY_TYPOS.len());
    let mut eng = SpellEngine::new();
    let mut ref_out = [WordBuf::new(); 3];
    let mut fast_out = [WordBuf::new(); 3];

    for &typo in PARITY_TYPOS {
        let nr = suggest_reference(&eng, typo, &mut ref_out);
        let nf = eng.suggest(typo, &mut fast_out);
        assert_eq!(nf, nr, "count mismatch for typo={typo:?}: fast={fast_out:?} ref={ref_out:?}");
        for i in 0..nr {
            assert_eq!(
                fast_out[i].as_str(),
                ref_out[i].as_str(),
                "slot {i} mismatch for typo={typo:?}: fast={fast_out:?} ref={ref_out:?}"
            );
        }
    }

    // Also verify parity with custom learned words (including duplicates and case variations).
    eng.learn_word("qupidium");
    eng.learn_word("spindlebar");
    eng.learn_word("recieve"); // learned exact typo
    eng.learn_word("zzyzx");
    for &typo in &["qupidim", "spindlbar", "reciev", "recieve", "zzyxz", "teh", "fantom"] {
        let nr = suggest_reference(&eng, typo, &mut ref_out);
        let nf = eng.suggest(typo, &mut fast_out);
        assert_eq!(nf, nr, "learned count mismatch for typo={typo:?}: fast={fast_out:?} ref={ref_out:?}");
        for i in 0..nr {
            assert_eq!(
                fast_out[i].as_str(),
                ref_out[i].as_str(),
                "learned slot {i} mismatch for typo={typo:?}: fast={fast_out:?} ref={ref_out:?}"
            );
        }
    }
}

#[test]
fn bench_spell_suite() {
    extern crate std;
    use core::hint::black_box;
    use std::time::Instant;
    use std::vec::Vec;

    let eng = SpellEngine::new();
    let mut queries = Vec::with_capacity(500);
    while queries.len() < 500 {
        for &q in PARITY_TYPOS {
            queries.push(q);
            if queries.len() == 500 {
                break;
            }
        }
    }

    // Warmup both reference and optimized (also initializes lazy index).
    let mut out = [WordBuf::new(); 3];
    for &q in &queries {
        black_box(eng.suggest(black_box(q), &mut out));
    }
    black_box(suggest_reference(&eng, black_box("recieve"), &mut out));

    // Paired BEFORE (unoptimized linear scan reference) on the same 500 queries.
    let mut ref_ns = Vec::with_capacity(500);
    let ref_start = Instant::now();
    for &q in &queries {
        let t0 = Instant::now();
        let n = suggest_reference(&eng, black_box(q), &mut out);
        ref_ns.push(t0.elapsed().as_nanos() as u64);
        black_box((n, out[0].as_str()));
    }
    let ref_total_us = ref_start.elapsed().as_micros();
    ref_ns.sort_unstable();

    // Paired AFTER (length-bucketed u32-mask index + banded early-exit OSA).
    let mut fast_ns = Vec::with_capacity(500);
    let fast_start = Instant::now();
    for &q in &queries {
        let t0 = Instant::now();
        let n = eng.suggest(black_box(q), &mut out);
        fast_ns.push(t0.elapsed().as_nanos() as u64);
        black_box((n, out[0].as_str()));
    }
    let fast_total_us = fast_start.elapsed().as_micros();
    fast_ns.sort_unstable();

    let mut best_fast_batch_us = u128::MAX;
    for _ in 0..5 {
        let t0 = Instant::now();
        for &q in &queries {
            black_box(eng.suggest(black_box(q), &mut out));
        }
        best_fast_batch_us = best_fast_batch_us.min(t0.elapsed().as_micros());
    }

    let mut chk_ns = Vec::with_capacity(500);
    let chk_start = Instant::now();
    for &q in &queries {
        let t0 = Instant::now();
        let ok = eng.check_word(black_box(q));
        chk_ns.push(t0.elapsed().as_nanos() as u64);
        black_box(ok);
    }
    let chk_total_us = chk_start.elapsed().as_micros();
    chk_ns.sort_unstable();

    let ref_mean = ref_ns.iter().sum::<u64>() / ref_ns.len() as u64;
    let fast_mean = fast_ns.iter().sum::<u64>() / fast_ns.len() as u64;
    let chk_mean = chk_ns.iter().sum::<u64>() / chk_ns.len() as u64;
    let speedup_p50 = ref_ns[250] as f64 / fast_ns[250].max(1) as f64;
    let speedup_mean = ref_mean as f64 / fast_mean.max(1) as f64;
    let speedup_total = ref_total_us as f64 / best_fast_batch_us.max(1) as f64;

    std::println!(
        "BEFORE suggest(500): total={}us | min={}ns p50={}ns p99={}ns mean={}ns",
        ref_total_us, ref_ns[0], ref_ns[250], ref_ns[495], ref_mean
    );
    std::println!(
        "AFTER  suggest(500): total={}us best_batch={}us | min={}ns p50={}ns p99={}ns mean={}ns",
        fast_total_us, best_fast_batch_us, fast_ns[0], fast_ns[250], fast_ns[495], fast_mean
    );
    std::println!(
        "SPEEDUP: p50={:.1}x mean={:.1}x total_vs_best={:.1}x",
        speedup_p50, speedup_mean, speedup_total
    );
    std::println!(
        "CHECK  check(500):   total={}us | min={}ns p50={}ns p99={}ns mean={}ns",
        chk_total_us, chk_ns[0], chk_ns[250], chk_ns[495], chk_mean
    );
    // Per-category breakdown (best of 5 runs per word).
    for &w in &[
        "teh", "adn", "fone", "cant", "wrold", "helllo", "speling", "recieve",
        "seperate", "algoritm", "occurence", "definately", "preferences", "availabel",
        "internationalization", "xqzvjkwp", "algorithm", "separate", "receive",
    ] {
        let mut best_r = u64::MAX;
        let mut best_f = u64::MAX;
        for _ in 0..5 {
            let t0 = Instant::now();
            black_box(suggest_reference(&eng, black_box(w), &mut out));
            best_r = best_r.min(t0.elapsed().as_nanos() as u64);
            let t1 = Instant::now();
            black_box(eng.suggest(black_box(w), &mut out));
            best_f = best_f.min(t1.elapsed().as_nanos() as u64);
        }
        std::println!(
            "  {:20}: ref={:7}ns  fast={:6}ns  ({:5.1}x)",
            w, best_r, best_f, best_r as f64 / best_f.max(1) as f64
        );
    }
}
