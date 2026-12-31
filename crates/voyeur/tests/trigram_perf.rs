// SPDX-License-Identifier: GPL-3.0-only
//! Release falsification micro-benchmark and brute-force oracle parity suite
//! for `voyeur::trigram::TrigramIndex`.

use core::hint::black_box;
use std::collections::BTreeSet;
use std::time::Instant;
use voyeur::trigram::{fnv1a, SearchHit, TrigramIndex};

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn next_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }
}

const VOCAB: &[&[u8]] = &[
    b"fn", b"pub", b"struct", b"impl", b"match", b"return", b"let", b"mut",
    b"const", b"static", b"where", b"trait", b"enum", b"Option", b"Result", b"Vec",
    b"BTreeMap", b"TrigramIndex", b"SearchHit", b"Voyeur", b"Loom", b"SexOS",
    b"QuickLook", b"Kernel", b"Compositor", b"Framebuffer", b"Allocator", b"Capability",
    b"Namespace", b"Pipeline", b"Shader", b"Photonics", b"Quantum", b"Benchmark",
    b"Throughput", b"Latency", b"Deterministic", b"Compression", b"Metadata", b"Manifest",
    b"Protocol", b"Heuristic", b"Serialization", b"Invalidation", b"Coalescing",
    b"Synchronization", b"Transaction", b"Encryption", b"Journal", b"Snapshot",
    b"Scheduler", b"Interrupt", b"Descriptor", b"RingBuffer", b"Worktree", b"Artifact",
    b"Telemetry", b"Regression", b"Falsification", b"Invariant", b"Compaction",
    b"Tombstone", b"Galloping", b"Intersection", b"PostingList", b"Prefix", b"Substring",
    b"Tokenizer", b"Histogram", b"Vectorized", b"Monotonic", b"Incremental", b"CacheLine",
    b"Prefetch", b"Alignment", b"Boundary", b"Confinement", b"Exclusion", b"Migration",
    b"Unicode", b"Escaping", b"Streaming", b"Checksum", b"Signature", b"Verification",
    b"zero_copy", b"lock_free", b"no_std", b"alloc_only", b"fast_path", b"hot_loop",
    b"cold_path", b"page_table", b"wire_format", b"index_root", b"home_dir", b"file_size",
    b"alpha", b"beta", b"gamma", b"delta", b"epsilon", b"zeta", b"theta", b"lambda",
    b"omega", b"sigma", b"kappa", b"xy", b"qz", b"vk", b"io", b"fs", b"ui", b"db",
    b"0xdeadbeef", b"0xcafebabe", b"4096", b"65536", b"256KiB", b"16KiB",
];

const RARE_WORDS: &[&[u8]] = &[
    b"xylophone", b"quasar_flux", b"zephyr_node", b"kintsugi_gold", b"moonshot_wave",
    b"platypus_nest", b"hyperion_bus", b"chrominance_lut", b"ephemeral_slab",
    b"cryptographic_salt", b"vermilion_crest", b"cobalt_lattice",
];

const EXTS: &[&str] = &["rs", "md", "toml", "txt", "json"];
const SUBDIRS: &[&str] = &["engine", "kernel", "notes", "design", "specs", "bench", "tools", "ui"];

fn generate_doc(doc_idx: usize, version: usize, target_bytes: usize) -> (Vec<u8>, Vec<u8>) {
    let mut rng = Rng::new(
        0x9e37_79b9_7f4a_7c15u64
            ^ ((doc_idx as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9))
            ^ ((version as u64).wrapping_mul(0x94d0_49bb_1331_11eb)),
    );
    let sub = SUBDIRS[doc_idx % SUBDIRS.len()];
    let ext = EXTS[doc_idx % EXTS.len()];
    let name_tag = VOCAB[(doc_idx * 7 + 3) % VOCAB.len()];
    let path = format!(
        "/home/work/{}/mod_{:02}/doc_{:03}_{}.{}",
        sub,
        doc_idx % 25,
        doc_idx,
        core::str::from_utf8(name_tag).unwrap(),
        ext
    )
    .into_bytes();

    let mut body = Vec::with_capacity(target_bytes + 128);
    // Header with doc-specific identifiers and occasional rare words.
    body.extend_from_slice(
        format!(
            "// Doc {:04} ver {} subdir={} tag=proj_{:02} hash={:06x}\n",
            doc_idx,
            version,
            sub,
            doc_idx % 20,
            (doc_idx * 2654435761) & 0xff_ffff
        )
        .as_bytes(),
    );
    if doc_idx % 17 == 0 {
        body.extend_from_slice(b"special_marker ");
        body.extend_from_slice(RARE_WORDS[(doc_idx / 17 + version) % RARE_WORDS.len()]);
        body.push(b'\n');
    }
    if doc_idx % 31 == 0 {
        body.extend_from_slice(b"MixedCase_Token_XZ99\tTabField\r\n");
    }

    let mut line_words = 0usize;
    while body.len() < target_bytes {
        let w = VOCAB[rng.next_usize(VOCAB.len())];
        body.extend_from_slice(w);
        line_words += 1;
        match rng.next_usize(12) {
            0 => body.extend_from_slice(b"::"),
            1 => body.extend_from_slice(b"("),
            2 => body.extend_from_slice(b"); "),
            3 => body.extend_from_slice(b" = "),
            4 => body.extend_from_slice(b", "),
            5 => body.extend_from_slice(b" -> "),
            _ => body.push(b' '),
        }
        if line_words >= 12 {
            if rng.next_usize(9) == 0 {
                let id_num = rng.next_usize(4000);
                body.extend_from_slice(format!("sym_{:04}", id_num).as_bytes());
            }
            body.push(b'\n');
            line_words = 0;
        }
    }
    body.truncate(target_bytes);
    (path, body)
}

fn generate_corpus(n_docs: usize, doc_bytes: usize) -> Vec<(Vec<u8>, Vec<u8>)> {
    (0..n_docs).map(|i| generate_doc(i, 0, doc_bytes)).collect()
}

fn contains_sub_ref(hay: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() {
        return true;
    }
    hay.windows(needle.len()).any(|w| w == needle)
}

fn brute_force_query(corpus: &[(Vec<u8>, Vec<u8>)], raw_query: &[u8], limit: usize) -> Vec<SearchHit> {
    let terms: Vec<Vec<u8>> = raw_query
        .split(|&b| b == b' ')
        .filter(|t| !t.is_empty())
        .map(|t| t.to_ascii_lowercase())
        .collect();
    if terms.is_empty() || limit == 0 {
        return Vec::new();
    }
    let mut name_hits = Vec::new();
    let mut content_hits = Vec::new();
    for (path, content) in corpus {
        let base = path
            .rsplit(|&b| b == b'/')
            .next()
            .unwrap_or(path)
            .to_ascii_lowercase();
        let low = content.to_ascii_lowercase();
        if terms
            .iter()
            .all(|t| contains_sub_ref(&base, t) || contains_sub_ref(&low, t))
        {
            let name_match = terms.iter().all(|t| contains_sub_ref(&base, t));
            let hit = SearchHit {
                path: path.clone(),
                by_content_only: !name_match,
                size: content.len() as u64,
            };
            if name_match {
                name_hits.push(hit);
            } else {
                content_hits.push(hit);
            }
        }
    }
    name_hits.sort_by(|a, b| a.path.cmp(&b.path));
    content_hits.sort_by(|a, b| a.path.cmp(&b.path));
    name_hits.extend(content_hits);
    name_hits.truncate(limit);
    name_hits
}

fn brute_force_token_prefix(
    corpus: &[(Vec<u8>, Vec<u8>)],
    raw_query: &[u8],
    limit: usize,
) -> Vec<SearchHit> {
    let terms: Vec<Vec<u8>> = raw_query
        .split(|&b| b == b' ')
        .filter(|t| !t.is_empty())
        .map(|t| t.to_ascii_lowercase())
        .collect();
    if terms.is_empty() || limit == 0 {
        return Vec::new();
    }
    let mut out = Vec::new();
    for (path, content) in corpus {
        let low = content.to_ascii_lowercase();
        let mut toks = BTreeSet::new();
        for w in low.split(|&b| !(b.is_ascii_alphanumeric() || b >= 0x80)) {
            if (2..=32).contains(&w.len()) {
                toks.insert(w.to_vec());
                if toks.len() >= voyeur::trigram::MAX_TOKENS_PER_DOC {
                    break;
                }
            }
        }
        if terms
            .iter()
            .all(|t| toks.iter().any(|tok| tok.starts_with(t.as_slice())))
        {
            let base = path
                .rsplit(|&b| b == b'/')
                .next()
                .unwrap_or(path)
                .to_ascii_lowercase();
            let name_match = terms.iter().all(|t| contains_sub_ref(&base, t));
            out.push(SearchHit {
                path: path.clone(),
                by_content_only: !name_match,
                size: content.len() as u64,
            });
        }
    }
    out.sort_by(|a, b| {
        a.by_content_only
            .cmp(&b.by_content_only)
            .then_with(|| a.path.cmp(&b.path))
    });
    out.truncate(limit);
    out
}

fn bench_queries_50() -> Vec<Vec<u8>> {
    vec![
        // 2-char queries
        b"xy".to_vec(),
        b"qz".to_vec(),
        b"vk".to_vec(),
        b"fs".to_vec(),
        b"io".to_vec(),
        b"->".to_vec(),
        b"::".to_vec(),
        b"XZ".to_vec(),
        // 3-char queries
        b"pub".to_vec(),
        b"mut".to_vec(),
        b"doc".to_vec(),
        b"sym".to_vec(),
        b"lut".to_vec(),
        b"tab".to_vec(),
        b"ver".to_vec(),
        b"0xc".to_vec(),
        // Rare / single-term / case-insensitive
        b"XYLOPHONE".to_vec(),
        b"Kintsugi_Gold".to_vec(),
        b"QUASAR_FLUX".to_vec(),
        b"MixedCase_Token_XZ99".to_vec(),
        b"CHROMINANCE_LUT".to_vec(),
        b"TrigramIndex".to_vec(),
        b"SYNCHRONIZATION".to_vec(),
        b"nonexistent_sentinel_zzz".to_vec(),
        // Filename matches (pure and mixed)
        b"doc_042".to_vec(),
        b"doc_123".to_vec(),
        b"doc_399".to_vec(),
        b".toml".to_vec(),
        b".json".to_vec(),
        b"trigramindex .rs".to_vec(),
        b"voyeur .md".to_vec(),
        b"doc_000".to_vec(),
        // Multi-word content + filename combinations
        b"proj_05 photonics".to_vec(),
        b"proj_12 compositor shader".to_vec(),
        b"subdir=kernel allocator".to_vec(),
        b"subdir=engine framebuffer".to_vec(),
        b"special_marker platypus".to_vec(),
        b"special_marker zephyr_node".to_vec(),
        b"0xdeadbeef 0xcafebabe".to_vec(),
        b"no_std alloc_only".to_vec(),
        b"galloping intersection".to_vec(),
        b"tombstone compaction".to_vec(),
        b"sym_0123".to_vec(),
        b"sym_1024".to_vec(),
        b"sym_2048".to_vec(),
        b"ver 0 proj_07".to_vec(),
        b"XY QZ".to_vec(),
        b"tabfield proj_00".to_vec(),
        b"QuickLook Loom Voyeur".to_vec(),
        b"doc_250 deterministic".to_vec(),
    ]
}

fn summarize_us(samples: &mut [f64]) -> (f64, f64, f64) {
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let min = samples[0];
    let p50 = samples[samples.len() / 2];
    let p99_idx = ((samples.len() as f64) * 0.99).ceil() as usize;
    let p99 = samples[p99_idx.saturating_sub(1).min(samples.len() - 1)];
    (min, p50, p99)
}

#[test]
fn trigram_perf_microbench_and_oracle() {
    let (n_docs, doc_bytes, heavy_warmup, heavy_iters, fast_warmup, fast_iters) =
        if cfg!(debug_assertions) {
            (40usize, 2048usize, 0usize, 1usize, 0usize, 2usize)
        } else {
            (500usize, 16 * 1024usize, 1usize, 5usize, 3usize, 25usize)
        };

    let corpus = generate_corpus(n_docs, doc_bytes);
    let update_count = 100.min(n_docs / 2);
    let delete_count = 100.min(n_docs / 2);
    let queries = bench_queries_50();
    assert_eq!(queries.len(), 50);
    let keys: Vec<u64> = corpus.iter().map(|(p, _)| fnv1a(p)).collect();

    // 1. Bulk indexing 500 docs x 16 KiB (8 MiB)
    for _ in 0..heavy_warmup {
        let mut idx = TrigramIndex::new();
        for (i, (p, c)) in corpus.iter().enumerate() {
            idx.upsert(p, c.len() as u64, (i + 1) as u64, c);
        }
        black_box(idx.len());
    }
    let mut bulk_samples = Vec::with_capacity(heavy_iters);
    let mut base_idx = TrigramIndex::new();
    for iter in 0..heavy_iters {
        let t0 = Instant::now();
        let mut idx = TrigramIndex::new();
        for (i, (p, c)) in corpus.iter().enumerate() {
            idx.upsert(p, c.len() as u64, (i + 1) as u64, c);
        }
        let us = t0.elapsed().as_secs_f64() * 1e6;
        assert_eq!(idx.len(), n_docs);
        bulk_samples.push(us);
        if iter + 1 == heavy_iters {
            base_idx = idx;
        }
        black_box(us);
    }

    // Verify 100% exact equality against brute-force oracle on all 50 queries + all path_for_key!
    for q in &queries {
        let got = base_idx.query(q, 500);
        let expected = brute_force_query(&corpus, q, 500);
        assert_eq!(
            got,
            expected,
            "query mismatch on {:?}",
            core::str::from_utf8(q)
        );
    }
    for (i, &k) in keys.iter().enumerate() {
        assert_eq!(
            base_idx.path_for_key(k).as_deref(),
            Some(corpus[i].0.as_slice()),
            "path_for_key mismatch at doc {}",
            i
        );
    }

    // 4. 50 multi-term queries + 500 path_for_key lookups (timed on intact 500-doc index)
    for _ in 0..fast_warmup {
        let mut hits_total = 0usize;
        for q in &queries {
            hits_total += black_box(base_idx.query(black_box(q), 50)).len();
        }
        for &k in &keys {
            hits_total += usize::from(black_box(base_idx.path_for_key(black_box(k))).is_some());
        }
        black_box(hits_total);
    }
    let mut query_only_samples = Vec::with_capacity(fast_iters);
    let mut key_only_samples = Vec::with_capacity(fast_iters);
    let mut query_and_key_samples = Vec::with_capacity(fast_iters);
    for _ in 0..fast_iters {
        let t0 = Instant::now();
        let mut hits_total = 0usize;
        for q in &queries {
            hits_total += black_box(base_idx.query(black_box(q), 50)).len();
        }
        let t1 = Instant::now();
        let mut key_found = 0usize;
        for &k in &keys {
            key_found += usize::from(black_box(base_idx.path_for_key(black_box(k))).is_some());
        }
        let t2 = Instant::now();
        assert_eq!(key_found, n_docs);
        black_box(hits_total);
        query_only_samples.push(t1.duration_since(t0).as_secs_f64() * 1e6);
        key_only_samples.push(t2.duration_since(t1).as_secs_f64() * 1e6);
        query_and_key_samples.push(t2.duration_since(t0).as_secs_f64() * 1e6);
    }

    // 3. encode_v2() + decode_any() round-trip reload of the 500-doc index
    for _ in 0..heavy_warmup {
        let raw = black_box(base_idx.encode_v2());
        let decoded = black_box(TrigramIndex::decode_any(&raw));
        assert_eq!(decoded.len(), n_docs);
    }
    let mut encode_samples = Vec::with_capacity(heavy_iters);
    let mut decode_samples = Vec::with_capacity(heavy_iters);
    let mut roundtrip_samples = Vec::with_capacity(heavy_iters);
    for iter in 0..heavy_iters {
        let t0 = Instant::now();
        let raw = black_box(base_idx.encode_v2());
        let t1 = Instant::now();
        let decoded = black_box(TrigramIndex::decode_any(&raw));
        let t2 = Instant::now();
        assert_eq!(decoded.len(), n_docs);
        if iter == 0 {
            for q in &queries {
                assert_eq!(
                    decoded.query(q, 500),
                    base_idx.query(q, 500),
                    "decode_any roundtrip mismatch on {:?}",
                    core::str::from_utf8(q)
                );
            }
        }
        encode_samples.push(t1.duration_since(t0).as_secs_f64() * 1e6);
        decode_samples.push(t2.duration_since(t1).as_secs_f64() * 1e6);
        roundtrip_samples.push(t2.duration_since(t0).as_secs_f64() * 1e6);
    }

    // 2. 100 document updates (upsert overwrite) + 100 document deletes (remove)
    let mut churn_idx = base_idx;
    let total_churn_iters = heavy_warmup + heavy_iters;
    let updated_versions: Vec<Vec<(Vec<u8>, Vec<u8>)>> = (1..=total_churn_iters)
        .map(|ver| {
            (0..update_count)
                .map(|i| generate_doc(i, ver, doc_bytes))
                .collect()
        })
        .collect();
    let mut churn_samples = Vec::with_capacity(heavy_iters);
    for iter in 0..total_churn_iters {
        let new_docs = &updated_versions[iter];
        let mtime = (10_000 + iter * 1000) as u64;
        let t0 = Instant::now();
        for (i, (p, c)) in new_docs.iter().enumerate() {
            assert!(churn_idx.upsert(p, c.len() as u64, mtime + i as u64, c));
        }
        for i in update_count..(update_count + delete_count) {
            assert!(churn_idx.remove(&corpus[i].0));
        }
        let us = t0.elapsed().as_secs_f64() * 1e6;
        assert_eq!(churn_idx.len(), n_docs - delete_count);
        if iter >= heavy_warmup {
            churn_samples.push(us);
        }
        // Restore deleted docs outside timer so every iteration operates on a 500-doc index.
        for i in update_count..(update_count + delete_count) {
            let (p, c) = &corpus[i];
            assert!(churn_idx.upsert(p, c.len() as u64, mtime + 500 + i as u64, c));
        }
        assert_eq!(churn_idx.len(), n_docs);
    }

    // Verify exact oracle parity AFTER heavy churn!
    let mut expected_corpus = corpus.clone();
    let last_updates = updated_versions.last().unwrap();
    for i in 0..update_count {
        expected_corpus[i] = last_updates[i].clone();
    }
    for q in &queries {
        assert_eq!(
            churn_idx.query(q, 500),
            brute_force_query(&expected_corpus, q, 500),
            "post-churn mismatch on {:?}",
            core::str::from_utf8(q)
        );
    }

    let (b_min, b_p50, b_p99) = summarize_us(&mut bulk_samples);
    let (c_min, c_p50, c_p99) = summarize_us(&mut churn_samples);
    let (r_min, r_p50, r_p99) = summarize_us(&mut roundtrip_samples);
    let (e_min, e_p50, e_p99) = summarize_us(&mut encode_samples);
    let (d_min, d_p50, d_p99) = summarize_us(&mut decode_samples);
    let (q_min, q_p50, q_p99) = summarize_us(&mut query_only_samples);
    let (k_min, k_p50, k_p99) = summarize_us(&mut key_only_samples);
    let (qk_min, qk_p50, qk_p99) = summarize_us(&mut query_and_key_samples);

    eprintln!(
        "\n=== VOYEUR TRIGRAM BENCH ({} docs x {} B) ===",
        n_docs, doc_bytes
    );
    eprintln!(
        "1. bulk_index ({}x{}B):     min={:.2}ms  p50={:.2}ms  p99={:.2}ms",
        n_docs,
        doc_bytes,
        b_min / 1e3,
        b_p50 / 1e3,
        b_p99 / 1e3
    );
    eprintln!(
        "2. {}_up + {}_del:         min={:.2}ms  p50={:.2}ms  p99={:.2}ms",
        update_count,
        delete_count,
        c_min / 1e3,
        c_p50 / 1e3,
        c_p99 / 1e3
    );
    eprintln!(
        "3. encode_v2+decode_any:     min={:.2}ms  p50={:.2}ms  p99={:.2}ms  (enc p50={:.2}ms, dec p50={:.2}ms)",
        r_min / 1e3,
        r_p50 / 1e3,
        r_p99 / 1e3,
        e_p50 / 1e3,
        d_p50 / 1e3
    );
    eprintln!(
        "4. 50_queries+{}_key:      min={:.2}us  p50={:.2}us  p99={:.2}us  (50q p50={:.2}us, key p50={:.2}us)",
        n_docs, qk_min, qk_p50, qk_p99, q_p50, k_p50
    );
    eprintln!(
        "   [encode detail]           min={:.2}ms  p50={:.2}ms  p99={:.2}ms",
        e_min / 1e3,
        e_p50 / 1e3,
        e_p99 / 1e3
    );
    eprintln!(
        "   [decode detail]           min={:.2}ms  p50={:.2}ms  p99={:.2}ms",
        d_min / 1e3,
        d_p50 / 1e3,
        d_p99 / 1e3
    );
    eprintln!(
        "   [50_queries detail]       min={:.2}us  p50={:.2}us  p99={:.2}us",
        q_min, q_p50, q_p99
    );
    eprintln!(
        "   [500_path_for_key detail] min={:.2}us  p50={:.2}us  p99={:.2}us",
        k_min, k_p50, k_p99
    );
}

#[test]
fn brute_force_oracle_200_queries_and_heavy_churn_compaction() {
    let mut idx = TrigramIndex::new();
    let mut corpus: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();

    // Index 150 diverse docs including edge cases: empty content, 1-byte, 2-byte, escaped bytes, UTF-8.
    for i in 0..145usize {
        let (p, c) = generate_doc(i, 0, 1024 + (i % 7) * 256);
        assert!(idx.upsert(&p, c.len() as u64, (i + 1) as u64, &c));
        corpus.push((p, c));
    }
    let edge_docs: &[(&[u8], &[u8])] = &[
        (b"/home/edge/empty.txt", b""),
        (b"/home/edge/one_byte.txt", b"Z"),
        (b"/home/edge/two_bytes.txt", b"Q9"),
        (
            b"/home/edge/escapes.txt",
            b"line1\nline2\r\ntab\there\\slash\0nul_tail",
        ),
        (
            b"/home/edge/utf8_caf\xc3\xa9.md",
            "café naïve résumé 日本語 🦀 Trigram".as_bytes(),
        ),
    ];
    for (k, &(p, c)) in edge_docs.iter().enumerate() {
        assert!(idx.upsert(p, c.len() as u64, 500 + k as u64, c));
        corpus.push((p.to_vec(), c.to_vec()));
    }
    assert_eq!(idx.len(), corpus.len());

    // Heavy upsert & delete churn (> 200 overwrites + > 100 deletes + re-inserts)
    // to exercise tombstone filtering and automatic compaction multiple times!
    for round in 1..=5usize {
        for i in 0..50usize {
            let (p, c) = generate_doc(i, round, 1024);
            assert!(idx.upsert(&p, c.len() as u64, (1000 * round + i) as u64, &c));
            corpus[i] = (p, c);
        }
        // Delete 40 docs, check queries mid-churn, then re-insert half of them.
        let mut removed = Vec::new();
        for i in (60..100).rev() {
            let (p, c) = corpus.remove(i);
            assert!(idx.remove(&p));
            assert!(!idx.remove(&p)); // double-remove returns false
            assert!(idx.get(&p).is_none());
            assert!(idx.path_for_key(fnv1a(&p)).is_none());
            removed.push((p, c));
        }
        assert_eq!(idx.len(), corpus.len());
        // Re-insert all of them with updated mtime/content except on the final round keep 20 deleted.
        let keep_deleted = if round == 5 { 20 } else { 0 };
        for (j, (p, _)) in removed.into_iter().skip(keep_deleted).enumerate() {
            let (_, c) = generate_doc(1000 + round * 100 + j, round, 768);
            assert!(idx.upsert(&p, c.len() as u64, (2000 * round + j) as u64, &c));
            corpus.push((p, c));
        }
        assert_eq!(idx.len(), corpus.len());
    }

    // Build 220 diverse queries: 1-char, 2-char, 3-char, multi-word, filename, escapes, UTF-8, misses.
    let mut queries: Vec<Vec<u8>> = bench_queries_50();
    // Add 1-char queries
    for &b in b"abcfkmqxz09_/-:\\\t\n\0" {
        queries.push(vec![b]);
    }
    // Add 2-char, 3-char, and multi-term queries across vocab and edge docs
    queries.extend_from_slice(&[
        b"z".to_vec(),
        b"q9".to_vec(),
        b"empty.txt".to_vec(),
        b"one_byte".to_vec(),
        b"two_bytes q9".to_vec(),
        b"line1 line2".to_vec(),
        b"slash".to_vec(),
        b"nul_tail".to_vec(),
        b"tab\there".to_vec(),
        "café".as_bytes().to_vec(),
        "日本語".as_bytes().to_vec(),
        "🦀 trigram".as_bytes().to_vec(),
        b"  multiple   spaces  pub   ".to_vec(),
        b"   ".to_vec(),
        b"".to_vec(),
        b"banana".to_vec(),
        b"fn fn pub pub".to_vec(),
        b"ver 5".to_vec(),
        b"ver 1".to_vec(),
        b"proj_01".to_vec(),
        b"proj_19".to_vec(),
    ]);
    for w in VOCAB.iter().take(100) {
        queries.push(w.to_vec());
    }
    for i in 0..40 {
        let q = format!(
            "{} {}",
            core::str::from_utf8(VOCAB[i]).unwrap(),
            core::str::from_utf8(VOCAB[(i * 3 + 5) % VOCAB.len()]).unwrap()
        );
        queries.push(q.into_bytes());
    }
    assert!(queries.len() >= 200, "got {} queries", queries.len());

    // Assert 100% exact equality for every single query (both unlimited and tight limit=5)!
    for q in &queries {
        let got_all = idx.query(q, 500);
        let exp_all = brute_force_query(&corpus, q, 500);
        assert_eq!(got_all, exp_all, "query(500) mismatch for {:?}", q);

        let got_5 = idx.query(q, 5);
        let exp_5 = brute_force_query(&corpus, q, 5);
        assert_eq!(got_5, exp_5, "query(5) mismatch for {:?}", q);
    }

    // Verify query_token_prefix equivalence on 30 queries!
    let prefix_queries: &[&[u8]] = &[
        b"tr",
        b"tri",
        b"voy",
        b"kints",
        b"alloc",
        b"proj_",
        b"sym_",
        b"pub fn",
        b"comp",
        b"ser",
        b"nonexist",
        b"0xdead",
        b"quick",
        b"line",
        b"nul",
        b"mix",
        b"ver",
        b"sub",
        b"xy",
        b"qz",
        b"alpha beta",
        b"shader pipeline",
        b"tomb comp",
        b"gallop inter",
        b"meta mani",
        b"enc jour",
        b"uni esc",
        b"no_st",
        b"fast_p",
        b"hot_l",
    ];
    for q in prefix_queries {
        assert_eq!(
            idx.query_token_prefix(q, 500),
            brute_force_token_prefix(&corpus, q, 500),
            "query_token_prefix(500) mismatch for {:?}",
            core::str::from_utf8(q)
        );
        assert_eq!(
            idx.query_token_prefix(q, 7),
            brute_force_token_prefix(&corpus, q, 7),
            "query_token_prefix(7) mismatch for {:?}",
            core::str::from_utf8(q)
        );
    }

    // Verify encode_v2() + decode_any() preserves ALL live docs (including escapes/UTF-8) & zero dead docs!
    let encoded = idx.encode_v2();
    let decoded = TrigramIndex::decode_any(&encoded);
    assert_eq!(decoded.len(), corpus.len());
    assert!(!decoded.is_dirty());
    for (p, c) in &corpus {
        let d = decoded.get(p).expect("missing doc after decode_any");
        assert_eq!(d.content_lower, c.to_ascii_lowercase());
        assert_eq!(decoded.path_for_key(fnv1a(p)).as_deref(), Some(p.as_slice()));
    }
    for q in queries.iter().take(80) {
        assert_eq!(
            decoded.query(q, 500),
            brute_force_query(&corpus, q, 500),
            "decoded query mismatch for {:?}",
            q
        );
    }
}

#[test]
fn token_extraction_boundaries_promotion_cap_and_escape_edge_cases() {
    fn ref_extract_tokens(content: &[u8]) -> Vec<Vec<u8>> {
        let lower = content[..content.len().min(voyeur::trigram::MAX_CONTENT_INDEX_BYTES)]
            .to_ascii_lowercase();
        let mut set = BTreeSet::new();
        for w in lower.split(|&b| !(b.is_ascii_alphanumeric() || b >= 0x80)) {
            if (2..=32).contains(&w.len()) {
                set.insert(w.to_vec());
                if set.len() >= voyeur::trigram::MAX_TOKENS_PER_DOC {
                    break;
                }
            }
        }
        set.into_iter().collect()
    }

    let mut idx = TrigramIndex::new();

    // 1. Test token counts across small-table -> big-table promotion (511, 512, 513, 1024, 4096, 5000).
    for &n_toks in &[0usize, 1, 511, 512, 513, 1024, 4095, 4096, 5000] {
        let mut body = Vec::new();
        // Include a >64-byte token (must be ignored) and boundary-straddling tokens.
        body.extend_from_slice(&[b'a'; 75]);
        body.push(b' ');
        for k in 0..n_toks {
            body.extend_from_slice(format!("Tok{:04X} ", k).as_bytes());
        }
        // End directly on a token with no trailing separator (tests EOF flush).
        body.extend_from_slice(b"eof_tail");
        let path = format!("/home/tok/n_{}.txt", n_toks).into_bytes();
        assert!(idx.upsert(&path, body.len() as u64, (n_toks + 1) as u64, &body));
        let doc = idx.get(&path).unwrap();
        assert_eq!(
            doc.tokens,
            ref_extract_tokens(&body),
            "token extraction mismatch at n_toks={}",
            n_toks
        );
    }

    // 2. Test tokens straddling exact 64-byte block boundaries + UTF-8 multibyte tokens.
    let mut boundary_doc = Vec::new();
    for offset in [0usize, 1, 61, 62, 63, 64, 65, 126, 127, 128] {
        let pad = offset.saturating_sub(boundary_doc.len() % 64);
        boundary_doc.resize(boundary_doc.len() + pad, b' ');
        boundary_doc.extend_from_slice(format!("bnd{}é", offset).as_bytes());
        boundary_doc.push(b'!');
    }
    assert!(idx.upsert(b"/home/tok/boundary.txt", boundary_doc.len() as u64, 99, &boundary_doc));
    assert_eq!(
        idx.get(b"/home/tok/boundary.txt").unwrap().tokens,
        ref_extract_tokens(&boundary_doc)
    );

    // 3. Test encode_v2/decode_any with escapes at every alignment (0..16), uppercase V2, trailing `\`, and unknown `\x`.
    let mut esc_body = Vec::new();
    for align in 0..16usize {
        esc_body.extend(core::iter::repeat_n(b'x', align));
        esc_body.extend_from_slice(b"\\\n\r\t\0abc\\def");
    }
    esc_body.push(b'\\'); // trailing backslash
    assert!(idx.upsert(b"/home/esc/all.bin", esc_body.len() as u64, 77, &esc_body));
    let v2 = idx.encode_v2();
    let dec = TrigramIndex::decode_any(&v2);
    assert_eq!(
        dec.get(b"/home/esc/all.bin").unwrap().content_lower,
        esc_body.to_ascii_lowercase()
    );

    // Hand-crafted V2 containing uppercase letters + unknown escape `\q` + trailing `\`
    let hand_v2 = b"V2\nF\t16\t5\t/home/esc/hand.txt\nC\tHeLLo\\n\\qWoRLd\\\n";
    let dec_hand = TrigramIndex::decode_any(hand_v2);
    assert_eq!(
        dec_hand.get(b"/home/esc/hand.txt").unwrap().content_lower,
        b"hello\n\\qworld\\"
    );

    // 4. Test SWAR contains_sub borrow-sensitive patterns (0x01 immediately after matching byte).
    let mut borrow_idx = TrigramIndex::new();
    let payload = b"abcdefgh\x00\x01\x02\x03aaaaab\x01xyz_target_end";
    assert!(borrow_idx.upsert(b"/home/b/p.txt", payload.len() as u64, 1, payload));
    assert_eq!(borrow_idx.query(b"\x01xyz", 10).len(), 1);
    assert_eq!(borrow_idx.query(b"aaaab", 10).len(), 1);
    assert_eq!(borrow_idx.query(b"target_end", 10).len(), 1);
    assert!(borrow_idx.query(b"target_end!", 10).is_empty());

    // 5. Explicit compact() preserves exact query results and path_for_key after partial deletes.
    let mut c_idx = TrigramIndex::new();
    for i in 0..80usize {
        let p = format!("/home/c/f_{:02}.txt", i).into_bytes();
        let b = format!("payload_common unique_{:02} {}", i, "x".repeat(600)).into_bytes();
        assert!(c_idx.upsert(&p, b.len() as u64, (i + 1) as u64, &b));
    }
    for i in (0..80).step_by(2) {
        let p = format!("/home/c/f_{:02}.txt", i).into_bytes();
        assert!(c_idx.remove(&p));
    }
    c_idx.compact();
    assert_eq!(c_idx.len(), 40);
    for i in 0..80usize {
        let p = format!("/home/c/f_{:02}.txt", i).into_bytes();
        let q = format!("unique_{:02}", i).into_bytes();
        if i % 2 == 0 {
            assert!(c_idx.get(&p).is_none());
            assert!(c_idx.path_for_key(fnv1a(&p)).is_none());
            assert!(c_idx.query(&q, 10).is_empty());
        } else {
            assert!(c_idx.get(&p).is_some());
            assert_eq!(c_idx.path_for_key(fnv1a(&p)).as_deref(), Some(p.as_slice()));
            assert_eq!(c_idx.query(&q, 10).len(), 1);
        }
    }
}

#[test]
fn gap_auditor_regressions_limit_max_non_ascii_boundary_and_many_terms() {
    // 1. P1 regression: query(..., usize::MAX) on >3-byte content hit must not overflow.
    let mut idx = TrigramIndex::new();
    assert!(idx.upsert(b"/home/opt/spec.txt", 10, 1, b"photonics!"));
    let hits = idx.query(b"photonics", usize::MAX);
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].path, b"/home/opt/spec.txt");
    assert!(hits[0].by_content_only);
    assert_eq!(idx.query_token_prefix(b"phot", usize::MAX).len(), 1);

    // 2. >= 512 B non-ASCII/binary (all 0x00..=0xFF bytes + UTF-8/emoji) exercising
    //    `use_tri_bitset && !slice.is_ascii()` and V2 round-trip.
    let mut bin_doc = Vec::with_capacity(1024);
    for b in 0u8..=255 {
        bin_doc.push(b);
    }
    bin_doc.extend_from_slice("  café naïve résumé 日本語 🦀🔥🚀 ".as_bytes());
    bin_doc.extend_from_slice(&[b'z'; 400]);
    bin_doc.extend_from_slice(b"tail_marker_\xfe\xff\x80_end");
    assert!(bin_doc.len() >= 512);
    assert!(idx.upsert(b"/home/opt/all_bytes.bin", bin_doc.len() as u64, 2, &bin_doc));

    let bin_queries: &[&[u8]] = &[
        b"\x00\x01\x02",
        b"\x7e\x7f\x80",
        b"\xfe\xff",
        b"\xfe\xff\x80",
        b"tail_marker_\xfe\xff\x80_end",
        "日本語".as_bytes(),
        "🦀🔥🚀".as_bytes(),
        "café naïve".as_bytes(),
        b"\xff\x00\xff", // absent
    ];
    let bin_corpus = vec![
        (b"/home/opt/spec.txt".to_vec(), b"photonics!".to_vec()),
        (b"/home/opt/all_bytes.bin".to_vec(), bin_doc.clone()),
    ];
    for q in bin_queries {
        assert_eq!(
            idx.query(q, usize::MAX),
            brute_force_query(&bin_corpus, q, usize::MAX),
            "non-ASCII >=512B query mismatch for {:?}",
            q
        );
    }
    // Reload via encode_v2/decode_any (also exercises scratch release after decode_into).
    let raw_v2 = idx.encode_v2();
    let reloaded = TrigramIndex::decode_any(&raw_v2);
    assert_eq!(reloaded.len(), 2);
    for q in bin_queries {
        assert_eq!(
            reloaded.query(q, usize::MAX),
            brute_force_query(&bin_corpus, q, usize::MAX),
            "reloaded non-ASCII query mismatch for {:?}",
            q
        );
    }

    // 3. Cross-boundary name_lower / content_lower must NOT synthesize cross-slice n-grams.
    let mut bnd_idx = TrigramIndex::new();
    let padded_body = format!("cd{}", "x".repeat(600)).into_bytes();
    assert!(bnd_idx.upsert(b"/home/dir/ab", padded_body.len() as u64, 1, &padded_body));
    assert!(bnd_idx.query(b"bc", 10).is_empty());
    assert!(bnd_idx.query(b"abc", 10).is_empty());
    assert!(bnd_idx.query(b"bcd", 10).is_empty());
    assert_eq!(bnd_idx.query(b"ab cd", 10).len(), 1);

    // 4. >64-term query exercising the `!use_mask` fallback path (both matching and non-matching).
    let mut many_idx = TrigramIndex::new();
    let mut matching_body = Vec::new();
    let mut query_70 = Vec::new();
    for i in 0..70usize {
        let term = format!("term{:03}_tok", i);
        if i > 0 {
            matching_body.push(b' ');
            query_70.push(b' ');
        }
        matching_body.extend_from_slice(term.as_bytes());
        query_70.extend_from_slice(term.as_bytes());
    }
    // False-positive decoy: contains all 3-byte trigrams of term069_tok split apart, plus terms 0..69.
    let mut missing_last = matching_body[..matching_body.len() - b"term069_tok".len()].to_vec();
    missing_last.extend_from_slice(b"term069 xxx 069_ _tok");
    assert!(many_idx.upsert(b"/home/many/match.txt", matching_body.len() as u64, 1, &matching_body));
    assert!(many_idx.upsert(b"/home/many/decoy.txt", missing_last.len() as u64, 2, &missing_last));
    let many_corpus = vec![
        (b"/home/many/match.txt".to_vec(), matching_body),
        (b"/home/many/decoy.txt".to_vec(), missing_last),
    ];
    let got_many = many_idx.query(&query_70, usize::MAX);
    let exp_many = brute_force_query(&many_corpus, &query_70, usize::MAX);
    assert_eq!(got_many, exp_many);
    assert_eq!(got_many.len(), 1);
    assert_eq!(got_many[0].path, b"/home/many/match.txt");
}
