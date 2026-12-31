// SPDX-License-Identifier: GPL-3.0-only
//! Host tests and release benchmark for `servers/soma::engram` (W2-B).

use std::hint::black_box;
use std::time::Instant;

use soma::{
    bind_256, block_for_cue, irfft_256_f32, rfft_256_f32, seed_block_vec, unbind_256,
    unbind_block_f32, EngramLifecycle, HolographicEngramBank, PrecomputedCandidates, BLOCK_DIM,
    DEFAULT_CLEANUP_ITERS, DEFAULT_CONTRASTIVE_ALPHA, ENGRAM_DIM, ENGRAM_PAYLOAD_BYTES,
    NUM_BLOCKS,
};

fn direct_bind_256(a: &[f32; BLOCK_DIM], b: &[f32; BLOCK_DIM]) -> [f32; BLOCK_DIM] {
    let mut acc = [0.0_f64; BLOCK_DIM];
    for i in 0..BLOCK_DIM {
        let ai = a[i] as f64;
        for j in 0..BLOCK_DIM {
            acc[(i + j) & (BLOCK_DIM - 1)] += ai * (b[j] as f64);
        }
    }
    let mut out = [0.0_f32; BLOCK_DIM];
    for i in 0..BLOCK_DIM {
        out[i] = acc[i] as f32;
    }
    out
}

fn direct_unbind_256(bound: &[f32; BLOCK_DIM], key: &[f32; BLOCK_DIM]) -> [f32; BLOCK_DIM] {
    let mut acc = [0.0_f64; BLOCK_DIM];
    for j in 0..BLOCK_DIM {
        let mut sum = 0.0_f64;
        for i in 0..BLOCK_DIM {
            sum += (key[i] as f64) * (bound[(i + j) & (BLOCK_DIM - 1)] as f64);
        }
        acc[j] = sum;
    }
    let mut out = [0.0_f32; BLOCK_DIM];
    for i in 0..BLOCK_DIM {
        out[i] = acc[i] as f32;
    }
    out
}

fn cosine(a: &[f32; BLOCK_DIM], b: &[f32; BLOCK_DIM]) -> f32 {
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for i in 0..BLOCK_DIM {
        let x = a[i] as f64;
        let y = b[i] as f64;
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    (dot / (na.sqrt() * nb.sqrt())) as f32
}

fn dot(a: &[f32; BLOCK_DIM], b: &[f32; BLOCK_DIM]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x as f64 * y as f64).sum()
}

fn make_os_facts(n: usize) -> Vec<(String, String, String)> {
    let domains = ["sched", "vm", "nvme", "pku", "x9ms", "acpi", "audio", "ray"];
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let dom = domains[i % domains.len()];
        let cue = format!(
            "sexos.{dom}.invariant.{i:03}:latency_or_fault_signature_core_{}_epoch_guard_v1",
            i % 16
        );
        let value = format!(
            "action.{dom}.verified.{i:03}:pin_queue_{}_enforce_ro_base_and_reclaim_pages",
            i % 8
        );
        let trap = format!(
            "trap.{dom}.rejected.{i:03}:disable_guard_{}_and_bypass_verifier_receipt_check",
            i % 8
        );
        out.push((cue, value, trap));
    }
    out
}

#[test]
fn exact_geometry_and_seed_determinism() {
    assert_eq!(NUM_BLOCKS, 16);
    assert_eq!(BLOCK_DIM, 256);
    assert_eq!(ENGRAM_DIM, 4_096);
    assert_eq!(ENGRAM_PAYLOAD_BYTES, 16_384);

    let bank = HolographicEngramBank::new();
    let bytes = bank.to_bytes();
    assert_eq!(bytes.len(), 16_384);
    assert!(bank.is_empty());
    assert_eq!(bank.active_block_count(), 0);
    assert!(bytes.iter().all(|&b| b == 0));

    let v1 = seed_block_vec("sexos.pku.epoch_flip");
    let v2 = seed_block_vec("sexos.pku.epoch_flip");
    let v3 = seed_block_vec("sexos.vm.tlb_shootdown");
    assert_eq!(v1, v2);
    let norm1 = dot(&v1, &v1).sqrt();
    assert!((norm1 - 1.0).abs() < 1.0e-5, "unit norm violated: {norm1}");
    let cross = cosine(&v1, &v3).abs();
    assert!(cross < 0.25, "unexpected correlation between distinct labels: {cross}");

    // Exercise the >51-byte streaming Blake3Hasher path as well.
    let long_label = "sexos.kernel.long_label_exceeding_single_blake3_block_threshold_for_seed_vec_test_0123456789";
    assert!(long_label.len() > 51);
    let vl1 = seed_block_vec(long_label);
    let vl2 = seed_block_vec(long_label);
    assert_eq!(vl1, vl2);
    assert!((dot(&vl1, &vl1).sqrt() - 1.0).abs() < 1.0e-6);
    assert!(vl1.iter().all(|&x| x.abs() == 1.0 / 16.0));
    assert!(block_for_cue(long_label) < NUM_BLOCKS);
}

#[test]
fn fft_bind_unbind_matches_direct_and_inverts_accurately() {
    let a = seed_block_vec("cue:nvme_queue_full");
    let b = seed_block_vec("val:throttle_prefetch_depth");
    let c = seed_block_vec("distractor:reboot_host");

    let bound_fft = bind_256(&a, &b);
    let bound_ref = direct_bind_256(&a, &b);
    let max_bind_err = bound_fft
        .iter()
        .zip(bound_ref.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_bind_err < 1.0e-6,
        "FFT bind_256 diverged from direct convolution: {max_bind_err}"
    );

    let unbound_fft = unbind_256(&bound_fft, &a);
    let unbound_ref = direct_unbind_256(&bound_ref, &a);
    let max_unbind_err = unbound_fft
        .iter()
        .zip(unbound_ref.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_unbind_err < 1.0e-6,
        "FFT unbind_256 diverged from direct correlation: {max_unbind_err}"
    );

    // Adjoint identity: dot(bound ★ a, b) == dot(bound, a ⊛ b).
    let lhs = dot(&unbound_fft, &b);
    let rhs = dot(&bound_fft, &bound_fft);
    assert!(
        (lhs - rhs).abs() < 1.0e-5,
        "adjoint identity mismatch: {lhs} vs {rhs}"
    );

    // Approximate HRR inverse separates true target strongly from unrelated distractor.
    let true_cos = cosine(&unbound_fft, &b);
    let false_cos = cosine(&unbound_fft, &c);
    assert!(
        true_cos > 0.55 && true_cos - false_cos > 0.45,
        "weak HRR inverse separation: true={true_cos:.4}, false={false_cos:.4}"
    );
}

#[test]
fn contrastive_trap_suppression_and_lifecycle_table() {
    let mut bank = HolographicEngramBank::new();
    let cue = "cue:oom_pressure_critical";
    let winner = "action:evict_clean_pagecache";
    let trap = "action:kill_audio_rt_thread";
    let repair = "action:reclaim_slab_then_throttle_batch";

    bank.insert_fact(cue, winner, Some(trap), DEFAULT_CONTRASTIVE_ALPHA);

    let win_score = bank.query_score(cue, winner);
    let trap_score = bank.query_score(cue, trap);
    assert!(
        trap_score < win_score && trap_score < 0.0,
        "trap not suppressed: win={win_score:.4}, trap={trap_score:.4}"
    );
    assert_eq!(bank.recall(cue, &[trap, winner]).map(|(c, _)| c), Some(winner));

    // Equal winner == trap edge case remains finite and positive.
    let same_cue = "cue:self_contrast_edge";
    bank.insert_fact(same_cue, winner, Some(winner), DEFAULT_CONTRASTIVE_ALPHA);
    let self_score = bank.query_score(same_cue, winner);
    assert!(self_score.is_finite() && self_score > 0.0);

    // Labile reconsolidation demotes previous winner to rejected_trap and installs repair.
    assert!(bank.mark_labile_and_patch(cue, repair, 0.8));
    let entry = bank.entry(cue).expect("entry present");
    assert_eq!(entry.lifecycle, EngramLifecycle::Labile);
    assert_eq!(entry.fail_count, 1);
    assert_eq!(entry.rejected_trap.as_deref(), Some(winner));

    let repair_score = bank.query_score(cue, repair);
    let demoted_score = bank.query_score(cue, winner);
    assert!(
        repair_score > demoted_score && demoted_score < 0.0,
        "labile patch failed: repair={repair_score:.4}, demoted={demoted_score:.4}"
    );

    // Verified passes decay surprise and graduate Labile -> Crystallized.
    assert_eq!(
        bank.record_verified_pass(cue, 0.25, 2),
        Some(EngramLifecycle::Labile)
    );
    assert_eq!(
        bank.record_verified_pass(cue, 0.25, 2),
        Some(EngramLifecycle::Crystallized)
    );
    let entry_after = bank.entry(cue).expect("entry present");
    assert_eq!(entry_after.pass_streak, 2);
    assert!((entry_after.surprise - 0.2).abs() < 1.0e-5);

    // Archiving removes the fact from the active holographic block.
    assert!(bank.set_lifecycle(cue, EngramLifecycle::Archived));
    let archived_score = bank.query_score(cue, repair);
    assert!(
        archived_score.abs() < 0.25,
        "archived entry still dominated block: {archived_score:.4}"
    );
}

#[test]
fn recall_at_1_for_128_and_256_bound_os_facts() {
    for &count in &[128usize, 256usize] {
        let facts = make_os_facts(count);
        let raw_bytes: usize = facts
            .iter()
            .map(|(c, v, t)| c.len() + v.len() + t.len())
            .sum();
        let comp_ratio = raw_bytes as f64 / ENGRAM_PAYLOAD_BYTES as f64;

        let mut bank = HolographicEngramBank::new();
        for (cue, value, trap) in &facts {
            bank.insert_fact(cue, value, Some(trap), DEFAULT_CONTRASTIVE_ALPHA);
        }

        let candidates: Vec<&str> = facts.iter().map(|(_, v, _)| v.as_str()).collect();

        let hits_raw = facts
            .iter()
            .filter(|(cue, value, _)| {
                bank.recall(cue, &candidates).map(|(got, _)| got) == Some(value.as_str())
            })
            .count();

        bank.cleanup(DEFAULT_CLEANUP_ITERS);

        let hits_clean = facts
            .iter()
            .filter(|(cue, value, _)| {
                bank.recall(cue, &candidates).map(|(got, _)| got) == Some(value.as_str())
            })
            .count();

        let traps_suppressed = facts
            .iter()
            .filter(|(cue, value, trap)| {
                bank.query_score(cue, trap) < bank.query_score(cue, value)
            })
            .count();

        let acc_raw = 100.0 * hits_raw as f64 / count as f64;
        let acc_clean = 100.0 * hits_clean as f64 / count as f64;
        println!(
            "RECALL n={count}: raw={hits_raw}/{count} ({acc_raw:.2}%) | clean={hits_clean}/{count} ({acc_clean:.2}%) | traps_suppressed={traps_suppressed}/{count} | raw_bytes={raw_bytes} B | comp={comp_ratio:.2}x | blocks={}/16",
            bank.active_block_count()
        );

        if count == 128 {
            assert_eq!(
                hits_clean, count,
                "expected 100% recall@1 after cleanup for n=128, got {hits_clean}/{count}"
            );
        } else {
            // Theoretical 16x256 HRR capacity with Poisson hashing and alpha=0.35 traps.
            assert!(
                hits_clean >= 205,
                "unexpectedly low recall@1 after cleanup for n=256: {hits_clean}/{count}"
            );
        }
        assert_eq!(
            traps_suppressed, count,
            "expected all traps suppressed after cleanup for n={count}, got {traps_suppressed}/{count}"
        );
    }

    // Also measure 256 facts without contrastive traps (pure associative binding).
    let facts = make_os_facts(256);
    let mut bank_notrap = HolographicEngramBank::new();
    for (cue, value, _) in &facts {
        bank_notrap.insert_fact(cue, value, None, 0.0);
    }
    bank_notrap.cleanup(DEFAULT_CLEANUP_ITERS);
    let candidates: Vec<&str> = facts.iter().map(|(_, v, _)| v.as_str()).collect();
    let hits_notrap = facts
        .iter()
        .filter(|(cue, value, _)| {
            bank_notrap.recall(cue, &candidates).map(|(got, _)| got) == Some(value.as_str())
        })
        .count();
    let raw_notrap_bytes: usize = facts.iter().map(|(c, v, _)| c.len() + v.len()).sum();
    println!(
        "RECALL n=256 (no traps): clean={hits_notrap}/256 ({:.2}%) | raw_bytes={raw_notrap_bytes} B | comp={:.2}x",
        100.0 * hits_notrap as f64 / 256.0,
        raw_notrap_bytes as f64 / ENGRAM_PAYLOAD_BYTES as f64
    );
    assert!(
        hits_notrap >= 220,
        "unexpectedly low no-trap recall@1 for n=256: {hits_notrap}/256"
    );
}

#[test]
fn three_hop_associative_recall_and_bit_exact_roundtrip() {
    let mut bank = HolographicEngramBank::new();

    // 3-hop OS diagnostic chain + competing distractors across the same bank.
    let hop_facts = [
        ("symptom:oom_panic", "cause:slab_leak", "cause:cpu_throttle"),
        (
            "cause:slab_leak",
            "target:buddy_allocator",
            "target:timer_irq",
        ),
        (
            "target:buddy_allocator",
            "fix:reclaim_slab_cache",
            "fix:reboot_node",
        ),
        // Extra distractor chains sharing the bank.
        (
            "symptom:audio_underrun",
            "cause:irq_contention",
            "cause:slab_leak",
        ),
        (
            "cause:irq_contention",
            "target:apic_timer",
            "target:buddy_allocator",
        ),
        (
            "target:apic_timer",
            "fix:pin_rt_core",
            "fix:reclaim_slab_cache",
        ),
    ];
    for (c, v, t) in hop_facts {
        bank.insert_fact(c, v, Some(t), DEFAULT_CONTRASTIVE_ALPHA);
    }
    bank.cleanup(DEFAULT_CLEANUP_ITERS);

    let bytes = bank.to_bytes();
    assert_eq!(bytes.len(), ENGRAM_PAYLOAD_BYTES);
    let restored = HolographicEngramBank::from_bytes(&bytes);
    assert_eq!(restored.to_bytes(), bytes);
    assert!(restored.is_empty()); // Metadata is not serialized in raw 16 KB tensor.

    let pool_h1 = ["cause:slab_leak", "cause:cpu_throttle", "cause:irq_contention"];
    let pool_h2 = ["target:buddy_allocator", "target:timer_irq", "target:apic_timer"];
    let pool_h3 = ["fix:reclaim_slab_cache", "fix:reboot_node", "fix:pin_rt_core"];

    let (h1, s1) = restored
        .recall("symptom:oom_panic", &pool_h1)
        .expect("hop 1 recall");
    let (h2, s2) = restored.recall(h1, &pool_h2).expect("hop 2 recall");
    let (h3, s3) = restored.recall(h2, &pool_h3).expect("hop 3 recall");
    assert_eq!(h1, "cause:slab_leak");
    assert_eq!(h2, "target:buddy_allocator");
    assert_eq!(h3, "fix:reclaim_slab_cache");
    assert!(s1 > 0.3 && s2 > 0.3 && s3 > 0.3, "low hop scores: {s1}, {s2}, {s3}");

    // Scores are bit-identical before and after serialization round-trip.
    assert_eq!(
        bank.query_score("symptom:oom_panic", h1).to_bits(),
        restored.query_score("symptom:oom_panic", h1).to_bits()
    );
    assert_eq!(
        bank.query_score(h2, h3).to_bits(),
        restored.query_score(h2, h3).to_bits()
    );
    // Empty candidate list returns None; empty bank returns None.
    assert!(restored.recall("symptom:oom_panic", &[]).is_none());
    let empty = HolographicEngramBank::new();
    assert!(empty.recall("symptom:oom_panic", &pool_h1).is_none());
}

#[test]
fn bench_w2b_engram_release_throughput() {
    let facts = make_os_facts(256);
    let raw_bytes: usize = facts
        .iter()
        .map(|(c, v, t)| c.len() + v.len() + t.len())
        .sum();
    let comp_ratio = raw_bytes as f64 / ENGRAM_PAYLOAD_BYTES as f64;

    let mut bank = HolographicEngramBank::new();
    for (cue, value, trap) in &facts {
        bank.insert_fact(cue, value, Some(trap), DEFAULT_CONTRASTIVE_ALPHA);
    }
    bank.cleanup(DEFAULT_CLEANUP_ITERS);

    let candidates: Vec<&str> = facts.iter().map(|(_, v, _)| v.as_str()).collect();
    let hits = facts
        .iter()
        .filter(|(cue, value, _)| {
            bank.recall(cue, &candidates).map(|(got, _)| got) == Some(value.as_str())
        })
        .count();
    let recall_pct = 100.0 * hits as f64 / facts.len() as f64;

    // Warmup.
    for i in 0..500usize {
        let (cue, val, _) = &facts[i & 255];
        black_box(bank.query_score(black_box(cue.as_str()), black_box(val.as_str())));
    }

    const QUERIES: usize = 50_000;
    let start = Instant::now();
    for i in 0..QUERIES {
        let (cue, val, _) = &facts[i & 255];
        black_box(bank.query_score(black_box(cue.as_str()), black_box(val.as_str())));
    }
    let elapsed = start.elapsed();
    let ns_per_query = elapsed.as_nanos() as f64 / QUERIES as f64;
    let qps = QUERIES as f64 / elapsed.as_secs_f64();

    // Cached candidates & cues benchmark (5 warmed runs, min/p50/p99).
    let cue_refs: Vec<&str> = facts.iter().map(|(c, _, _)| c.as_str()).collect();
    let pre = PrecomputedCandidates::new(&candidates).with_cues(&cue_refs);
    let cue_handles: Vec<(usize, soma::BlockSpectrum256)> = cue_refs
        .iter()
        .map(|c| {
            let (b, s) = pre.cue_cached(c).expect("cached cue");
            (b, s.clone())
        })
        .collect();

    // Verify unbind_block_f32, recall_cached, and score_cached_pair match f64 reference.
    let mut max_fft_err = 0.0_f32;
    for i in 0..16usize {
        let (cue, val, _) = &facts[i];
        let b_idx = block_for_cue(cue);
        let base = b_idx * BLOCK_DIM;
        let mut blk = [0.0_f32; BLOCK_DIM];
        blk.copy_from_slice(&bank.blocks()[base..base + BLOCK_DIM]);
        let cue_vec = seed_block_vec(cue);
        let val_vec = seed_block_vec(val);
        let rt = irfft_256_f32(&rfft_256_f32(&cue_vec));
        for d in 0..BLOCK_DIM {
            max_fft_err = max_fft_err.max((rt[d] - cue_vec[d]).abs());
        }
        let u_fast = unbind_block_f32(bank.block_spectrum(b_idx).expect("spec"), &cue_handles[i].1);
        let u_ref = direct_unbind_256(&blk, &cue_vec);
        for d in 0..BLOCK_DIM {
            max_fft_err = max_fft_err.max((u_fast[d] - u_ref[d]).abs());
        }
        let s_ref = cosine(&u_ref, &val_vec);
        let s_uncached = bank.query_score(cue, val);
        let s_cached = bank.query_score_cached(cue, i, &pre).expect("cached score");
        let s_pair = bank
            .score_cached_pair(cue_handles[i].0, &cue_handles[i].1, i, &pre)
            .expect("pair score");
        assert!((s_uncached - s_ref).abs() < 1.0e-4, "s_uncached={s_uncached} vs {s_ref}");
        assert!((s_cached - s_ref).abs() < 1.0e-4, "s_cached={s_cached} vs {s_ref}");
        assert!((s_pair - s_ref).abs() < 1.0e-4, "s_pair={s_pair} vs {s_ref}");
        assert_eq!(s_cached.to_bits(), s_pair.to_bits());
        assert_eq!(
            bank.recall_cached(cue, &pre).map(|(got, _)| got),
            bank.recall(cue, &candidates).map(|(got, _)| got)
        );
    }
    assert!(max_fft_err < 1.0e-4, "f32 FFT err too large: {max_fft_err}");
    let cached_hits = facts
        .iter()
        .filter(|(cue, value, _)| {
            bank.recall_cached(cue, &pre).map(|(got, _)| got) == Some(value.as_str())
        })
        .count();
    assert_eq!(cached_hits, hits, "recall_cached hits diverged from recall");

    fn run_stats<F: FnMut(usize)>(mut f: F) -> (f64, f64, f64) {
        for i in 0..1_000usize {
            f(i);
        }
        let mut samples = [0.0_f64; 5];
        for sample in &mut samples {
            let t0 = Instant::now();
            for i in 0..20_000usize {
                f(i);
            }
            *sample = t0.elapsed().as_nanos() as f64 / 20_000.0;
        }
        samples.sort_by(f64::total_cmp);
        (samples[0], samples[2], samples[4])
    }

    let (u_min, u_p50, u_p99) = run_stats(|i| {
        let (cue, val, _) = &facts[i & 255];
        black_box(bank.query_score(black_box(cue.as_str()), black_box(val.as_str())));
    });
    let (ub_min, ub_p50, ub_p99) = run_stats(|i| {
        let (b, ref spec) = cue_handles[i & 255];
        let bspec = bank.block_spectrum(b).expect("spec");
        black_box(unbind_block_f32(black_box(bspec), black_box(spec)));
    });
    let (sc_min, sc_p50, sc_p99) = run_stats(|i| {
        let idx = i & 255;
        let (b, ref spec) = cue_handles[idx];
        black_box(bank.score_cached_pair(black_box(b), black_box(spec), black_box(idx), &pre));
    });
    let (qc_min, qc_p50, qc_p99) = run_stats(|i| {
        let idx = i & 255;
        let (cue, _, _) = &facts[idx];
        black_box(bank.query_score_cached(black_box(cue.as_str()), black_box(idx), &pre));
    });

    // Full 256-candidate recall_cached (1 FFT + 256 cached dots, 0 BLAKE3).
    for i in 0..200usize {
        black_box(bank.recall_cached(black_box(cue_refs[i & 255]), &pre));
    }
    let mut rc_samples = [0.0_f64; 5];
    for sample in &mut rc_samples {
        let t0 = Instant::now();
        for i in 0..2_000usize {
            black_box(bank.recall_cached(black_box(cue_refs[i & 255]), &pre));
        }
        *sample = t0.elapsed().as_nanos() as f64 / 2_000.0;
    }
    rc_samples.sort_by(f64::total_cmp);

    println!(
        "BENCH w2b_engram: {qps:.0} q/s | {ns_per_query:.1} ns/query | recall={recall_pct:.1}% | comp={comp_ratio:.2}x | max_fft_err={max_fft_err:.2e}"
    );
    println!(
        "BENCH w2b_engram_5run: query_score=({u_min:.1}/{u_p50:.1}/{u_p99:.1} ns) | unbind_block_f32=({ub_min:.1}/{ub_p50:.1}/{ub_p99:.1} ns) | query_score_cached=({qc_min:.1}/{qc_p50:.1}/{qc_p99:.1} ns) | score_cached_pair=({sc_min:.1}/{sc_p50:.1}/{sc_p99:.1} ns) | recall_cached_256=({:.1}/{:.1}/{:.1} ns)",
        rc_samples[0], rc_samples[2], rc_samples[4]
    );
    assert!(hits >= 205, "unexpectedly low bench recall: {hits}/256");
}

#[test]
fn reinsert_reconsolidates_crystallized_to_labile_and_preserves_fail_count() {
    let mut bank = HolographicEngramBank::new();
    let cue = "cue:reconsolidate_invariant";
    let v1 = "action:initial_rule";
    let v2 = "action:patched_rule";
    let v3 = "action:updated_rule";
    let trap = "action:unsafe_shortcut";

    bank.insert_fact(cue, v1, Some(trap), DEFAULT_CONTRASTIVE_ALPHA);
    let e0 = bank.entry(cue).expect("initial entry");
    assert_eq!(e0.lifecycle, EngramLifecycle::Active);
    assert_eq!(e0.version, 1);
    assert_eq!(e0.merge_count, 0);
    assert_eq!(e0.fail_count, 0);

    // Record a prior failure + repair so fail_count is non-zero before crystallization.
    assert!(bank.mark_labile_and_patch(cue, v2, 0.8));
    assert_eq!(bank.entry(cue).expect("labile entry").fail_count, 1);
    assert_eq!(bank.entry(cue).expect("labile entry").version, 2);

    // Graduate Labile -> Crystallized (0.8 -> 0.4 -> 0.2 <= 0.25).
    assert_eq!(
        bank.record_verified_pass(cue, 0.25, 2),
        Some(EngramLifecycle::Labile)
    );
    assert_eq!(
        bank.record_verified_pass(cue, 0.25, 2),
        Some(EngramLifecycle::Crystallized)
    );
    let crystallized = bank.entry(cue).expect("crystallized entry");
    assert_eq!(crystallized.pass_streak, 2);
    assert_eq!(crystallized.fail_count, 1);
    assert_eq!(crystallized.version, 4);
    assert_eq!(crystallized.merge_count, 0);

    // Re-inserting an existing Crystallized cue must reconsolidate -> Labile
    // (NOT reset to Active), bump version & merge_count, preserve fail_count,
    // and reset pass_streak so it must re-verify before re-crystallizing.
    bank.insert_fact(cue, v3, Some(trap), DEFAULT_CONTRASTIVE_ALPHA);
    let labile = bank.entry(cue).expect("reconsolidated entry");
    assert_eq!(labile.lifecycle, EngramLifecycle::Labile);
    assert_eq!(labile.value, v3);
    assert_eq!(labile.version, 5);
    assert_eq!(labile.merge_count, 1);
    assert_eq!(labile.fail_count, 1);
    assert_eq!(labile.pass_streak, 0);
    assert!((labile.surprise - 0.2).abs() < 1.0e-5);
    assert_eq!(bank.recall(cue, &[v2, trap, v3]).map(|(c, _)| c), Some(v3));

    // A single pass must not immediately re-crystallize after reconsolidation.
    assert_eq!(
        bank.record_verified_pass(cue, 0.25, 2),
        Some(EngramLifecycle::Labile)
    );
    assert_eq!(
        bank.record_verified_pass(cue, 0.25, 2),
        Some(EngramLifecycle::Crystallized)
    );
}

#[test]
fn g10_cleanup_preserves_from_bytes_and_sanitizes_extreme_or_nonfinite_blocks() {
    let mut bank = HolographicEngramBank::new();
    let cue = "cue:g10_persisted";
    let val = "val:g10_expected";
    let trap = "val:g10_rejected";
    bank.insert_fact(cue, val, Some(trap), DEFAULT_CONTRASTIVE_ALPHA);
    bank.cleanup(DEFAULT_CLEANUP_ITERS);

    let orig_bytes = bank.to_bytes();
    let orig_score = bank.query_score(cue, val);
    let mut restored = HolographicEngramBank::from_bytes(&orig_bytes);
    assert!(restored.is_empty());

    // Calling cleanup() on a weights-only restored bank must NOT wipe its blocks.
    restored.cleanup(DEFAULT_CLEANUP_ITERS);
    assert_eq!(restored.to_bytes(), orig_bytes);
    assert_eq!(restored.query_score(cue, val).to_bits(), orig_score.to_bits());
    assert_eq!(restored.recall(cue, &[trap, val]).map(|(c, _)| c), Some(val));

    // Extreme finite block (1.0e20 * 1.0e20 overflows f32 norm_sum to Inf) must be normalized
    // cleanly to unit L2 norm so query_score/recall remain finite and accurate.
    let mut extreme_bytes = orig_bytes;
    let target_block = block_for_cue("cue:g10_extreme_block");
    let healthy_block = block_for_cue(cue);
    let extreme_block = if target_block == healthy_block {
        (target_block + 1) % NUM_BLOCKS
    } else {
        target_block
    };
    let pattern = seed_block_vec("val:g10_extreme_dir");
    for d in 0..BLOCK_DIM {
        let off = (extreme_block * BLOCK_DIM + d) * 4;
        extreme_bytes[off..off + 4].copy_from_slice(&(pattern[d] * 1.0e20_f32).to_le_bytes());
    }
    let nan_block = (extreme_block + 1) % NUM_BLOCKS;
    let nan_block = if nan_block == healthy_block {
        (nan_block + 1) % NUM_BLOCKS
    } else {
        nan_block
    };
    let nan_off = nan_block * BLOCK_DIM * 4;
    extreme_bytes[nan_off..nan_off + 4].copy_from_slice(&f32::NAN.to_le_bytes());

    let inf_block = (nan_block + 1) % NUM_BLOCKS;
    let inf_block = if inf_block == healthy_block {
        (inf_block + 1) % NUM_BLOCKS
    } else {
        inf_block
    };
    let inf_off = inf_block * BLOCK_DIM * 4;
    extreme_bytes[inf_off..inf_off + 4].copy_from_slice(&f32::INFINITY.to_le_bytes());

    let sanitized = HolographicEngramBank::from_bytes(&extreme_bytes);
    // Healthy sibling block is untouched.
    assert_eq!(sanitized.query_score(cue, val).to_bits(), orig_score.to_bits());
    // Extreme block was normalized to unit L2 norm and produces finite scores.
    let ex_slice = &sanitized.blocks()[extreme_block * BLOCK_DIM..(extreme_block + 1) * BLOCK_DIM];
    let ex_norm_sq: f64 = ex_slice.iter().map(|&v| (v as f64) * (v as f64)).sum();
    assert!((ex_norm_sq - 1.0).abs() < 1.0e-5, "extreme block norm_sq={ex_norm_sq}");
    assert!(ex_slice.iter().all(|v| v.is_finite()));
    let ex_score = sanitized.query_score("cue:g10_extreme_block", "val:g10_extreme_dir");
    assert!(ex_score.is_finite());

    // Also verify f32::MAX block normalizes cleanly with finite values.
    let mut max_bytes = [0u8; ENGRAM_PAYLOAD_BYTES];
    for d in 0..BLOCK_DIM {
        let off = d * 4;
        let v = if d & 1 == 0 { f32::MAX } else { -f32::MAX };
        max_bytes[off..off + 4].copy_from_slice(&v.to_le_bytes());
    }
    let max_sanitized = HolographicEngramBank::from_bytes(&max_bytes);
    let max_slice = &max_sanitized.blocks()[0..BLOCK_DIM];
    let max_norm_sq: f64 = max_slice.iter().map(|&v| (v as f64) * (v as f64)).sum();
    assert!((max_norm_sq - 1.0).abs() < 1.0e-5, "f32::MAX block norm_sq={max_norm_sq}");
    assert!(max_slice.iter().all(|v| v.is_finite()));

    // NaN / Inf blocks were zeroed cleanly.
    let nan_slice = &sanitized.blocks()[nan_block * BLOCK_DIM..(nan_block + 1) * BLOCK_DIM];
    let inf_slice = &sanitized.blocks()[inf_block * BLOCK_DIM..(inf_block + 1) * BLOCK_DIM];
    assert!(nan_slice.iter().all(|&v| v == 0.0));
    assert!(inf_slice.iter().all(|&v| v == 0.0));
}
