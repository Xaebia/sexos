// SPDX-License-Identifier: GPL-3.0-only
//! Falsification micro-benchmarks and deterministic parity tests for `sex_js::es_stdlib`.

use core::hint::black_box;
use sex_js::es_stdlib::{
    array_sort_default, json_parse, object_keys, object_values, JsObject, JsVal,
};
use std::time::Instant;

fn fnv1a_update(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

fn hash_js_val(mut h: u64, val: &JsVal) -> u64 {
    match val {
        JsVal::Undefined => fnv1a_update(h, &[0]),
        JsVal::Null => fnv1a_update(h, &[1]),
        JsVal::Bool(b) => fnv1a_update(h, &[2, *b as u8]),
        JsVal::Number(n) => {
            h = fnv1a_update(h, &[3]);
            // Canonicalize NaN bits for deterministic hashing, preserve -0.0 vs +0.0.
            let bits = if n.is_nan() {
                0x7ff8_0000_0000_0000u64
            } else {
                n.to_bits()
            };
            fnv1a_update(h, &bits.to_le_bytes())
        }
        JsVal::BigInt(n) => {
            h = fnv1a_update(h, &[4]);
            fnv1a_update(h, &n.to_le_bytes())
        }
        JsVal::Str(s) => {
            h = fnv1a_update(h, &[5]);
            h = fnv1a_update(h, &(s.len() as u64).to_le_bytes());
            fnv1a_update(h, s.as_bytes())
        }
        JsVal::Symbol(id, desc) => {
            h = fnv1a_update(h, &[6]);
            h = fnv1a_update(h, &id.to_le_bytes());
            fnv1a_update(h, desc.as_bytes())
        }
        JsVal::Array(items) => {
            h = fnv1a_update(h, &[7]);
            h = fnv1a_update(h, &(items.len() as u64).to_le_bytes());
            for item in items {
                h = hash_js_val(h, item);
            }
            h
        }
        JsVal::Object(obj) => {
            h = fnv1a_update(h, &[8]);
            h = fnv1a_update(h, &(obj.len() as u64).to_le_bytes());
            for k in object_keys(obj) {
                h = fnv1a_update(h, &(k.len() as u64).to_le_bytes());
                h = fnv1a_update(h, k.as_bytes());
                if let Some(v) = obj.get(&k) {
                    h = hash_js_val(h, v);
                }
            }
            h
        }
    }
}

fn summarize(mut samples_us: Vec<f64>) -> (f64, f64, f64) {
    samples_us.sort_by(|a, b| a.total_cmp(b));
    let n = samples_us.len();
    let min = samples_us[0];
    let p50 = samples_us[n / 2];
    let p99 = samples_us[(n * 99) / 100];
    (min, p50, p99)
}

fn bench<F: FnMut() -> u64>(name: &str, warmup: usize, trials: usize, mut f: F) -> u64 {
    let mut digest = 0u64;
    for _ in 0..warmup {
        digest = black_box(f());
    }
    let mut samples = Vec::with_capacity(trials);
    for _ in 0..trials {
        let t0 = Instant::now();
        let d = black_box(f());
        samples.push(t0.elapsed().as_secs_f64() * 1_000_000.0);
        assert_eq!(d, digest, "non-deterministic digest in benchmark {name}");
    }
    let (min, p50, p99) = summarize(samples);
    println!(
        "[bench] {name:<38} min={min:10.2}us  p50={p50:10.2}us  p99={p99:10.2}us  digest=0x{digest:016x}"
    );
    digest
}

fn build_64kb_json_object() -> String {
    let mut s = String::with_capacity(72 * 1024);
    s.push('{');
    for i in 0..1_000usize {
        if i > 0 {
            s.push(',');
        }
        // Mix string keys in non-sorted insertion order.
        let key_idx = (i * 37 + 13) % 1_000;
        s.push_str(&format!("\"field_{key_idx:04}\":"));
        if i % 5 == 0 {
            // Nested array with numbers, escapes, UTF-8, bool, null.
            s.push_str(&format!(
                "[{i},\"café\\titem_{i:04}\\n東京\\uD83D\\uDE00\",true,null,-{}.25]",
                i % 97
            ));
        } else if i % 3 == 0 {
            // ~40-char UTF-8 string with escapes.
            s.push_str(&format!(
                "\"val_{i:04}_résumé_\\\"quoted\\\"_\\\\path\\\\_🚀_end\""
            ));
        } else {
            // ~40-char unescaped UTF-8 string.
            s.push_str(&format!(
                "\"payload_{i:04}_αβγδ_日本語_kaleidoscope_data\""
            ));
        }
    }
    s.push('}');
    s
}

fn build_64kb_unescaped_json_string() -> String {
    const TARGET_INNER_BYTES: usize = 65_536;
    let unit = "kaleidoscope_utf8_café_東京_αβγδ_0123456789_"; // valid UTF-8, no escapes/quotes
    let mut s = String::with_capacity(TARGET_INNER_BYTES + 64);
    s.push('"');
    while s.len() - 1 + unit.len() <= TARGET_INNER_BYTES {
        s.push_str(unit);
    }
    while s.len() - 1 < TARGET_INNER_BYTES {
        s.push('x');
    }
    s.push('"');
    assert_eq!(s.len(), TARGET_INNER_BYTES + 2);
    s
}

fn build_mixed_sort_vec() -> Vec<JsVal> {
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next_u64 = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };

    let mut out = Vec::with_capacity(4_096);
    for i in 0..4_096usize {
        let r = next_u64();
        let val = match i % 10 {
            0 | 1 | 2 => {
                // Integer numbers (some collide with string forms like "42" for stability checks)
                let n = ((r % 600) as i64 - 200) as f64;
                JsVal::Number(n)
            }
            3 => {
                // Fractional numbers + edge floats
                match r % 16 {
                    0 => JsVal::Number(-0.0),
                    1 => JsVal::Number(0.0),
                    2 => JsVal::Number(f64::NAN),
                    3 => JsVal::Number(f64::INFINITY),
                    4 => JsVal::Number(f64::NEG_INFINITY),
                    _ => JsVal::Number(((r % 10_000) as f64) * 0.125 - 500.0),
                }
            }
            4 | 5 | 6 => {
                // Strings including numeric/keyword collisions and UTF-8 / non-BMP chars
                match r % 12 {
                    0 => JsVal::Str(format!("{}", (r % 50) as i64 - 10)),
                    1 => JsVal::Str(String::from("true")),
                    2 => JsVal::Str(String::from("false")),
                    3 => JsVal::Str(String::from("null")),
                    4 => JsVal::Str(format!("café_{:03}", r % 200)),
                    5 => JsVal::Str(format!("😀_{:03}", r % 100)),
                    6 => JsVal::Str(format!("\u{FFFD}_{:03}", r % 100)),
                    _ => JsVal::Str(format!("str_{:04}_{:x}", r % 512, (r >> 16) % 256)),
                }
            }
            7 => JsVal::Bool((r & 1) != 0),
            8 => JsVal::Null,
            _ => JsVal::Undefined,
        };
        out.push(val);
    }
    out
}

#[test]
fn bench_es_stdlib_hot_paths() {
    // 1a. json_parse on realistic ~64 KB JSON object (1,000 keys + UTF-8 + escapes + nested arrays).
    let json_obj_payload = build_64kb_json_object();
    println!(
        "[info] json_obj_payload_bytes={} keys=1000",
        json_obj_payload.len()
    );
    let d_json_obj = bench("1a_json_parse_64kb_object_1000k", 2, 11, || {
        let parsed = json_parse(black_box(&json_obj_payload)).expect("valid 64KB JSON object");
        let JsVal::Object(ref obj) = parsed else {
            panic!("expected object");
        };
        assert_eq!(obj.len(), 1_000);
        hash_js_val(0xcbf2_9ce4_8422_2325, &parsed)
    });

    // 1b. json_parse on single 64 KB unescaped UTF-8 JSON string payload.
    let json_str_payload = build_64kb_unescaped_json_string();
    println!(
        "[info] json_str_payload_bytes={}",
        json_str_payload.len()
    );
    let d_json_str = bench("1b_json_parse_64kb_unescaped_str", 1, 7, || {
        let parsed = json_parse(black_box(&json_str_payload)).expect("valid 64KB JSON string");
        let JsVal::Str(ref s) = parsed else {
            panic!("expected string");
        };
        assert_eq!(s.len(), 65_536);
        fnv1a_update(0xcbf2_9ce4_8422_2325, s.as_bytes())
    });

    // 2. JsObject build (1,000 keys) + 2,000 ops (get / has_own / set / delete).
    let keys_1000: Vec<String> = (0..1_000usize)
        .map(|i| {
            if i == 17 {
                String::from("42")
            } else if i == 93 {
                String::from("7")
            } else {
                format!("prop_{i:04}")
            }
        })
        .collect();
    let extra_keys: Vec<String> = (0..400usize)
        .map(|i| format!("extra_{i:04}"))
        .collect();
    let miss_keys: Vec<String> = (0..256usize)
        .map(|i| format!("missing_{i:04}"))
        .collect();

    let d_obj = bench("2_jsobject_1000_build_2000_ops", 2, 11, || {
        let mut obj = JsObject::new();
        for (i, k) in keys_1000.iter().enumerate() {
            obj.set(k.clone(), JsVal::Number(i as f64)).unwrap();
        }
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        // 800 get (hits + misses)
        for step in 0..800usize {
            let key = if step % 4 == 0 {
                &miss_keys[step % miss_keys.len()]
            } else {
                &keys_1000[(step * 73) % keys_1000.len()]
            };
            let hit = obj.get(black_box(key));
            h = fnv1a_update(h, &[hit.is_some() as u8]);
            if let Some(JsVal::Number(n)) = hit {
                h = fnv1a_update(h, &n.to_bits().to_le_bytes());
            }
        }
        // 500 has_own (hits + misses)
        for step in 0..500usize {
            let key = if step % 3 == 0 {
                &miss_keys[(step * 11) % miss_keys.len()]
            } else {
                &keys_1000[(step * 41) % keys_1000.len()]
            };
            let present = obj.has_own(black_box(key));
            h = fnv1a_update(h, &[present as u8]);
        }
        // 300 delete (200 existing + 100 missing)
        for step in 0..300usize {
            let key = if step < 200 {
                &keys_1000[(step * 5) % keys_1000.len()]
            } else {
                &miss_keys[step % miss_keys.len()]
            };
            let ok = obj.delete(black_box(key)).unwrap();
            h = fnv1a_update(h, &[ok as u8]);
        }
        // 400 set (200 overwrites + 100 re-inserts of deleted keys + 100 brand-new extra keys)
        for step in 0..400usize {
            let (k, v) = if step < 200 {
                (
                    keys_1000[(step * 5 + 1) % keys_1000.len()].clone(),
                    JsVal::Number((step + 10_000) as f64),
                )
            } else if step < 300 {
                // Re-insert previously deleted keys (moves them to end of insertion order!)
                (
                    keys_1000[((step - 200) * 5) % keys_1000.len()].clone(),
                    JsVal::Number((step + 20_000) as f64),
                )
            } else {
                (
                    extra_keys[step - 300].clone(),
                    JsVal::Str(format!("v_{step}")),
                )
            };
            obj.set(k, v).unwrap();
        }
        h = fnv1a_update(h, &(obj.len() as u64).to_le_bytes());
        for k in object_keys(&obj) {
            h = fnv1a_update(h, k.as_bytes());
        }
        for v in object_values(&obj) {
            h = hash_js_val(h, &v);
        }
        h
    });

    // 3. array_sort_default on 4,096 mixed JsVals (numbers, strings, bools, undefined, null).
    let base_sort_vec = build_mixed_sort_vec();
    let d_sort = bench("3_array_sort_default_4096_mixed", 2, 11, || {
        let mut arr = base_sort_vec.clone();
        array_sort_default(black_box(&mut arr));
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for v in &arr {
            h = hash_js_val(h, v);
        }
        h
    });

    println!(
        "[digests] json_obj=0x{d_json_obj:016x} json_str=0x{d_json_str:016x} obj=0x{d_obj:016x} sort=0x{d_sort:016x}"
    );

    // Exact 64-bit parity digests captured on the unmodified baseline implementation.
    assert_eq!(d_json_obj, 0xff3ced23ca35b518, "json_parse 64KB object parity mismatch");
    assert_eq!(d_json_str, 0x0d70a51e30e1090c, "json_parse 64KB string parity mismatch");
    assert_eq!(d_obj, 0x191a3b105f0a25c1, "JsObject build+ops parity mismatch");
    assert_eq!(d_sort, 0x866b9a72468847fc, "array_sort_default parity mismatch");
}
