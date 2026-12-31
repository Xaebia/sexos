// SPDX-License-Identifier: Apache-2.0
//! Exhaustive tests and release benchmark for `sex_soma::strata_pager`.

use std::collections::VecDeque;
use std::hint::black_box;

use sex_soma::{
    align_down_4k, align_up_4k, plan_coalesced_reads, schedule_expert_centric_prefill,
    ExpertBlockRequest, ExpertKey, KvBudgetHint, TinyLfuExpertCache, TokenExpertRoute,
    DEFAULT_MAX_GAP_BYTES, PAGE_BYTES,
};
use soma_kernels::{TurboKvCodec, TurboKvMode};

struct Lcg(u64);

impl Lcg {
    fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0
    }

    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64)
    }
}

fn build_zipf_cdf(n: usize, exponent: f64) -> Vec<f64> {
    let mut weights = Vec::with_capacity(n);
    let mut sum = 0.0f64;
    for rank in 1..=n {
        let w = 1.0 / (rank as f64).powf(exponent);
        sum += w;
        weights.push(sum);
    }
    for v in &mut weights {
        *v /= sum;
    }
    weights
}

fn sample_zipf(cdf: &[f64], rng: &mut Lcg) -> u32 {
    let u = rng.next_f64();
    let mut lo = 0usize;
    let mut hi = cdf.len() - 1;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if cdf[mid] < u {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo as u32
}

struct FifoCache {
    cap: usize,
    entries: VecDeque<ExpertKey>,
    hits: u64,
    requests: u64,
}

impl FifoCache {
    fn new(cap: usize) -> Self {
        Self {
            cap,
            entries: VecDeque::with_capacity(cap),
            hits: 0,
            requests: 0,
        }
    }

    fn access(&mut self, layer: u16, expert_id: u32) -> bool {
        let key = ExpertKey::new(layer, expert_id);
        self.requests += 1;
        if self.entries.contains(&key) {
            self.hits += 1;
            return true;
        }
        if self.cap > 0 {
            if self.entries.len() >= self.cap {
                self.entries.pop_front();
            }
            self.entries.push_back(key);
        }
        false
    }

    fn hit_rate(&self) -> f64 {
        if self.requests == 0 {
            0.0
        } else {
            self.hits as f64 / self.requests as f64
        }
    }
}

struct LruCache {
    cap: usize,
    entries: VecDeque<ExpertKey>,
    hits: u64,
    requests: u64,
}

impl LruCache {
    fn new(cap: usize) -> Self {
        Self {
            cap,
            entries: VecDeque::with_capacity(cap),
            hits: 0,
            requests: 0,
        }
    }

    fn access(&mut self, layer: u16, expert_id: u32) -> bool {
        let key = ExpertKey::new(layer, expert_id);
        self.requests += 1;
        if let Some(pos) = self.entries.iter().position(|&k| k == key) {
            self.entries.remove(pos);
            self.entries.push_back(key);
            self.hits += 1;
            return true;
        }
        if self.cap > 0 {
            if self.entries.len() >= self.cap {
                self.entries.pop_front();
            }
            self.entries.push_back(key);
        }
        false
    }

    fn hit_rate(&self) -> f64 {
        if self.requests == 0 {
            0.0
        } else {
            self.hits as f64 / self.requests as f64
        }
    }
}

fn assert_coalesced_invariants(plan: &[sex_soma::CoalescedRead]) {
    for read in plan {
        assert_eq!(read.offset_bytes % PAGE_BYTES, 0);
        assert_eq!(read.len_bytes % PAGE_BYTES, 0);
        assert!(read.len_bytes > 0);
        assert!(read.offset_bytes.checked_add(read.len_bytes).is_some());
        assert!(!read.expert_ids.is_empty());
    }
    for win in plan.windows(2) {
        let prev_end = win[0].offset_bytes + win[0].len_bytes;
        assert!(prev_end <= win[1].offset_bytes);
    }
}

#[test]
fn alignment_helpers_and_saturation() {
    let last_aligned = align_down_4k(u64::MAX);
    assert_eq!(last_aligned, u64::MAX - (PAGE_BYTES - 1));
    assert_eq!(last_aligned % PAGE_BYTES, 0);

    assert_eq!(align_down_4k(0), 0);
    assert_eq!(align_down_4k(4095), 0);
    assert_eq!(align_down_4k(4096), 4096);
    assert_eq!(align_down_4k(8191), 4096);

    assert_eq!(align_up_4k(0), 0);
    assert_eq!(align_up_4k(1), 4096);
    assert_eq!(align_up_4k(4095), 4096);
    assert_eq!(align_up_4k(4096), 4096);
    assert_eq!(align_up_4k(4097), 8192);
    assert_eq!(align_up_4k(last_aligned), last_aligned);
    assert_eq!(align_up_4k(last_aligned + 1), u64::MAX);
    assert_eq!(align_up_4k(u64::MAX), u64::MAX);
}

#[test]
fn coalesced_reads_edge_cases_and_gaps() {
    // Empty and zero-len only.
    assert!(plan_coalesced_reads(&[], DEFAULT_MAX_GAP_BYTES).is_empty());
    assert!(plan_coalesced_reads(
        &[
            ExpertBlockRequest {
                offset_bytes: 0,
                len_bytes: 0,
                expert_id: 1,
            },
            ExpertBlockRequest {
                offset_bytes: 8192,
                len_bytes: 0,
                expert_id: 2,
            },
        ],
        DEFAULT_MAX_GAP_BYTES,
    )
    .is_empty());

    // Exact 1-page gap: separate with max_gap_bytes=0, merged with max_gap_bytes=4096.
    let gapped = [
        ExpertBlockRequest {
            offset_bytes: 8192,
            len_bytes: 4096,
            expert_id: 2,
        },
        ExpertBlockRequest {
            offset_bytes: 0,
            len_bytes: 4096,
            expert_id: 1,
        },
        // Duplicate exact request + overlapping request for same expert_id.
        ExpertBlockRequest {
            offset_bytes: 0,
            len_bytes: 4096,
            expert_id: 1,
        },
        ExpertBlockRequest {
            offset_bytes: 100,
            len_bytes: 2000,
            expert_id: 3,
        },
    ];

    let no_gap = plan_coalesced_reads(&gapped, 0);
    assert_coalesced_invariants(&no_gap);
    assert_eq!(no_gap.len(), 2);
    assert_eq!(no_gap[0].offset_bytes, 0);
    assert_eq!(no_gap[0].len_bytes, 4096);
    assert_eq!(no_gap[0].expert_ids, vec![1, 3]);
    assert_eq!(no_gap[1].offset_bytes, 8192);
    assert_eq!(no_gap[1].len_bytes, 4096);
    assert_eq!(no_gap[1].expert_ids, vec![2]);

    let one_page_gap = plan_coalesced_reads(&gapped, PAGE_BYTES);
    assert_coalesced_invariants(&one_page_gap);
    assert_eq!(one_page_gap.len(), 1);
    assert_eq!(one_page_gap[0].offset_bytes, 0);
    assert_eq!(one_page_gap[0].len_bytes, 12288);
    assert_eq!(one_page_gap[0].expert_ids, vec![1, 3, 2]);

    // Sub-page gap behaves like 0 because aligned ranges are multiples of 4096.
    assert_eq!(plan_coalesced_reads(&gapped, PAGE_BYTES - 1), no_gap);

    // u64::MAX saturation: every emitted read must remain 4 KiB-aligned and non-empty.
    let last_aligned = align_down_4k(u64::MAX);
    let tail_only = [
        ExpertBlockRequest {
            offset_bytes: u64::MAX,
            len_bytes: 1,
            expert_id: 10,
        },
        ExpertBlockRequest {
            offset_bytes: u64::MAX - 10,
            len_bytes: 100,
            expert_id: 11,
        },
    ];
    let tail_plan = plan_coalesced_reads(&tail_only, u64::MAX);
    assert_coalesced_invariants(&tail_plan);
    assert!(tail_plan.is_empty());

    let saturating_span = [
        ExpertBlockRequest {
            offset_bytes: 0,
            len_bytes: u64::MAX,
            expert_id: 1,
        },
        ExpertBlockRequest {
            offset_bytes: last_aligned - PAGE_BYTES,
            len_bytes: u64::MAX,
            expert_id: 2,
        },
    ];
    let sat_plan = plan_coalesced_reads(&saturating_span, u64::MAX);
    assert_coalesced_invariants(&sat_plan);
    assert_eq!(sat_plan.len(), 1);
    assert_eq!(sat_plan[0].offset_bytes, 0);
    assert_eq!(sat_plan[0].len_bytes, last_aligned);
    assert_eq!(sat_plan[0].expert_ids, vec![1, 2]);
}

#[test]
fn tinylfu_capacity_zero_and_one_and_window_clamping() {
    let mut cap0 = TinyLfuExpertCache::new(0);
    assert_eq!(cap0.capacity(), 0);
    assert!(cap0.is_empty());
    assert_eq!(cap0.select_victim(), None);
    assert!(!cap0.access(0, 42));
    let res = cap0.admit(0, 42);
    assert!(!res.admitted);
    assert_eq!(res.evicted, None);
    assert_eq!(cap0.requests(), 1);
    assert_eq!(cap0.hits(), 0);
    assert_eq!(cap0.hit_rate(), 0.0);

    let mut cap1 = TinyLfuExpertCache::new(1);
    assert_eq!(cap1.select_victim(), None);
    assert!(!cap1.access(0, 1));
    assert!(cap1.admit(0, 1).admitted);
    assert_eq!(cap1.len(), 1);
    assert_eq!(cap1.select_victim(), Some(ExpertKey::new(0, 1)));
    // Warm expert 1 so a single-hit challenger is rejected.
    assert!(cap1.access(0, 1));
    assert!(!cap1.access(0, 2));
    let rej = cap1.admit(0, 2);
    assert!(!rej.admitted);
    assert_eq!(rej.evicted, None);
    assert!(cap1.contains(0, 1));
    // Warm expert 2 past expert 1 (freq 3 >= 2) -> replaces expert 1.
    assert!(!cap1.access(0, 2));
    assert!(!cap1.access(0, 2));
    let acc = cap1.admit(0, 2);
    assert!(acc.admitted);
    assert_eq!(acc.evicted, Some(ExpertKey::new(0, 1)));
    assert!(cap1.contains(0, 2));

    // Explicit window_cap > capacity clamps cleanly to capacity (pure window LRU).
    let mut all_win = TinyLfuExpertCache::with_window(2, 99);
    assert!(all_win.admit(0, 10).admitted);
    assert!(all_win.admit(0, 20).admitted);
    let evicted = all_win.admit(0, 30);
    assert!(evicted.admitted);
    assert_eq!(evicted.evicted, Some(ExpertKey::new(0, 10)));
    assert!(all_win.contains(0, 20) && all_win.contains(0, 30));
}

#[test]
fn tinylfu_cms_saturates_at_15_and_halves_periodically() {
    let mut cache = TinyLfuExpertCache::new(8);
    // width = (8 * 8).max(64) = 64, reset_threshold = 256.
    for _ in 0..25 {
        cache.access(3, 7);
    }
    assert_eq!(cache.estimated_frequency(3, 7), 15);

    // Cross reset_threshold with unrelated accesses so halving runs once.
    for i in 0..240u32 {
        cache.access(1, 1000 + i);
    }
    let after_halve = cache.estimated_frequency(3, 7);
    assert!(
        after_halve <= 8 && after_halve >= 7,
        "expected CMS frequency ~7 after halving (allowing rare collision), got {after_halve}"
    );
}

#[test]
fn tinylfu_pure_admission_protects_hot_set_from_scan() {
    let mut cache = TinyLfuExpertCache::with_window(4, 0);
    for e in 0..4 {
        for _ in 0..5 {
            cache.access(0, e);
            cache.admit(0, e);
        }
    }
    assert_eq!(cache.len(), 4);

    for cold in 100..120 {
        assert!(!cache.access(0, cold));
        let res = cache.admit(0, cold);
        assert!(!res.admitted);
        assert_eq!(res.evicted, None);
    }
    for hot in 0..4 {
        assert!(cache.contains(0, hot));
    }
}

#[test]
fn expert_centric_prefill_edge_cases_and_grouping() {
    assert!(schedule_expert_centric_prefill(&[]).is_empty());

    let mut routes = Vec::new();
    for token in (0..16u32).rev() {
        for layer in (0..2u16).rev() {
            let e0 = (token + layer as u32) % 4;
            let e1 = (token + layer as u32 + 1) % 4;
            routes.push(TokenExpertRoute {
                token_idx: token,
                layer,
                expert_id: e0,
                weight: 0.6,
            });
            routes.push(TokenExpertRoute {
                token_idx: token,
                layer,
                expert_id: e1,
                weight: 0.4,
            });
        }
    }

    let groups = schedule_expert_centric_prefill(&routes);
    assert_eq!(groups.len(), 8);
    let total: usize = groups.iter().map(|g| g.assignments.len()).sum();
    assert_eq!(total, routes.len());
    for win in groups.windows(2) {
        assert!((win[0].layer, win[0].expert_id) < (win[1].layer, win[1].expert_id));
    }
    for g in &groups {
        assert_eq!(g.assignments.len(), 8);
        for w in g.assignments.windows(2) {
            assert!(w[0].token_idx <= w[1].token_idx);
        }
    }
}

#[test]
fn kv_budget_hint_pairs_with_turbo_kv_and_saturates() {
    let head_dim = 128usize;
    let layers = 32u32;
    let kv_heads = 8u32;
    let tokens = 4096u64;

    let fp16 = KvBudgetHint::new(layers, kv_heads, (head_dim * 2) as u64);
    let tq3_bytes = TurboKvCodec::compressed_bytes_for(head_dim, TurboKvMode::Bits3Qjl1) as u64;
    let tq3 = KvBudgetHint::new(layers, kv_heads, tq3_bytes);
    let tq2_bytes = TurboKvCodec::compressed_bytes_for(head_dim, TurboKvMode::Bits2Qjl1) as u64;
    let tq2 = KvBudgetHint::new(layers, kv_heads, tq2_bytes);

    assert_eq!(fp16.pages_needed(0), 0);
    assert_eq!(fp16.aligned_bytes(0), 0);

    // Exact compression ratios for head_dim=128: FP16=256B, Bits3Qjl1=72B, Bits2Qjl1=56B.
    assert_eq!(fp16.bytes_per_token(), 32 * 8 * 2 * 256);
    assert_eq!(tq3.bytes_per_token(), 32 * 8 * 2 * 72);
    assert_eq!(tq2.bytes_per_token(), 32 * 8 * 2 * 56);
    assert!(tq2.pages_needed(tokens) < tq3.pages_needed(tokens));
    assert!(tq3.pages_needed(tokens) * 3 < fp16.pages_needed(tokens));

    // Boundary rounding: 1 byte needs 1 page; 4096 bytes needs 1 page; 4097 needs 2 pages.
    let tiny = KvBudgetHint::new(1, 1, 1);
    assert_eq!(tiny.pages_needed(1), 1);
    assert_eq!(tiny.pages_needed(2048), 1);
    assert_eq!(tiny.pages_needed(2049), 2);

    // Overflow saturation: exact ceil(u64::MAX / 4096) == (u64::MAX / 4096) + 1.
    let huge = KvBudgetHint::new(u32::MAX, u32::MAX, u64::MAX);
    assert_eq!(huge.bytes_per_token(), u64::MAX);
    assert_eq!(huge.total_bytes(u64::MAX), u64::MAX);
    assert_eq!(huge.aligned_bytes(u64::MAX), u64::MAX);
    assert_eq!(huge.pages_needed(u64::MAX), (u64::MAX / PAGE_BYTES) + 1);
}

#[test]
fn bench_w2d_strata_coalescing_and_tinylfu_vs_fifo_lru() {
    // 1. DMA burst coalescing workload: 128 unsorted expert extents packed in 32-page stripes
    // with 0- or 1-page gaps between neighbors.
    let mut requests = Vec::with_capacity(128);
    let mut rng = Lcg(0xfeed_face_cafe_babe);
    for i in 0..128u32 {
        let group = (i / 16) as u64;
        let slot = (i % 16) as u64;
        let stripe_base = group * 32 * PAGE_BYTES;
        let offset = stripe_base + slot * PAGE_BYTES + (rng.next_u64() % 512);
        let len = 2048 + (rng.next_u64() % 1800);
        requests.push(ExpertBlockRequest {
            offset_bytes: offset,
            len_bytes: len,
            expert_id: i,
        });
    }
    // Fisher-Yates shuffle to simulate unsorted router dispatch.
    for i in (1..requests.len()).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        requests.swap(i, j);
    }

    let raw_reads = requests.len();
    let plan = plan_coalesced_reads(black_box(&requests), black_box(DEFAULT_MAX_GAP_BYTES));
    assert_coalesced_invariants(&plan);
    let coalesced = black_box(plan.len());
    let reduction = raw_reads as f64 / coalesced as f64;
    assert!(coalesced < raw_reads);

    // 2. Zipfian + periodic cold-scan workload: W-TinyLFU vs FIFO and LRU.
    let num_experts = 128usize;
    let cache_slots = 32usize;
    let cdf = build_zipf_cdf(num_experts, 1.15);
    let mut workload_rng = Lcg(0x5eed_1234_9999_0001);
    let total_accesses = 20_000usize;

    let mut tinylfu = TinyLfuExpertCache::new(cache_slots);
    let mut fifo = FifoCache::new(cache_slots);
    let mut lru = LruCache::new(cache_slots);

    for step in 0..total_accesses {
        let layer = (step % 2) as u16;
        // Inject a one-hit-wonder cold scan burst every 500 accesses.
        let expert = if (step % 500) >= 440 {
            10_000 + (step as u32)
        } else {
            sample_zipf(&cdf, &mut workload_rng)
        };
        let expert = black_box(expert);
        if !tinylfu.access(layer, expert) {
            tinylfu.admit(layer, expert);
        }
        fifo.access(layer, expert);
        lru.access(layer, expert);
    }

    let tinylfu_pct = black_box(tinylfu.hit_rate()) * 100.0;
    let fifo_pct = black_box(fifo.hit_rate()) * 100.0;
    let lru_pct = black_box(lru.hit_rate()) * 100.0;

    println!(
        "BENCH w2d_strata: raw_reads={raw_reads} coalesced={coalesced} ({reduction:.2}x fewer DMA bursts) | tinylfu_hit={tinylfu_pct:.2}% vs fifo_hit={fifo_pct:.2}%"
    );

    assert!(
        tinylfu_pct > fifo_pct,
        "expected W-TinyLFU ({tinylfu_pct:.2}%) > FIFO ({fifo_pct:.2}%)"
    );
    assert!(
        tinylfu_pct > lru_pct,
        "expected W-TinyLFU ({tinylfu_pct:.2}%) > LRU ({lru_pct:.2}%)"
    );
    assert_eq!(tinylfu.len(), cache_slots);
}

#[test]
fn coalesced_reads_large_overlapping_burst_dedups_fast() {
    use std::collections::BTreeSet;
    use std::time::Instant;

    const UNIQUE_EXPERTS: u32 = 4_096;
    let mut requests = Vec::with_capacity((UNIQUE_EXPERTS * 2) as usize);
    // All ranges overlap into a single contiguous burst with repeated expert_ids.
    for i in (0..UNIQUE_EXPERTS).rev() {
        let offset = (i as u64) * 512;
        requests.push(ExpertBlockRequest {
            offset_bytes: offset,
            len_bytes: PAGE_BYTES,
            expert_id: i,
        });
        requests.push(ExpertBlockRequest {
            offset_bytes: offset + 128,
            len_bytes: 1024,
            expert_id: i,
        });
    }

    let start = Instant::now();
    let plan = plan_coalesced_reads(black_box(&requests), 0);
    let elapsed = start.elapsed();

    assert_coalesced_invariants(&plan);
    assert_eq!(plan.len(), 1);
    assert_eq!(plan[0].offset_bytes, 0);
    let expected_end = align_up_4k(((UNIQUE_EXPERTS - 1) as u64) * 512 + PAGE_BYTES);
    assert_eq!(plan[0].len_bytes, expected_end);
    assert_eq!(plan[0].expert_ids.len(), UNIQUE_EXPERTS as usize);

    let unique_out: BTreeSet<u32> = plan[0].expert_ids.iter().copied().collect();
    assert_eq!(unique_out.len(), UNIQUE_EXPERTS as usize);
    // Deterministic first-appearance order matches offset-sorted ascending IDs.
    let expected_ids: Vec<u32> = (0..UNIQUE_EXPERTS).collect();
    assert_eq!(plan[0].expert_ids, expected_ids);
    assert!(
        elapsed.as_millis() < 2_000,
        "expected O(k log k) burst dedup in milliseconds, got {elapsed:?}"
    );
}
