// SPDX-License-Identifier: GPL-3.0-only
//! Parity, adversarial edge-case, and `--release` `black_box` micro-benchmarks
//! for `sex-build` across all five core modules (`dag`, `cache`, `scan`, `spec`,
//! `neutralize`).

use std::collections::BTreeMap;
use std::hint::black_box;
use std::time::Instant;

use sex_build::cache::{
    compute_merkle_root, sha256, ArtifactKey, ArtifactKeyInputs, BuildCache, CachePolicy,
    CacheTelemetry, Digest, MerkleEntry, RestoreMode, Sha256,
};
use sex_build::dag::{
    sexos_80_crate_graph, BuildGraph, CompileStage, CoreSlot, CrateNode, DagError, SchedulePlan,
    SchedulePolicy, SchedulerConfig,
};
use sex_build::neutralize::{
    apply_rel32_shift, neutralize_elf_text, neutralize_plan, NeutralizeConfig, NeutralizeError,
    PaddingKind, PaddingRange,
};
use sex_build::scan::{
    classify_after_0f, scan_elf_or_raw, scan_raw_bytes, scan_slice_swar, ForbiddenInstruction,
};
use sex_build::spec::{
    parse_build_spec, BuildTarget, HotswapDeployDescriptor, SpecError,
};

// ============================================================================
// Helpers
// ============================================================================

fn build_layered_graph(layers: usize, width: usize) -> BuildGraph {
    let mut g = BuildGraph::new();
    for layer in 0..layers {
        for i in 0..width {
            let name = format!("c_{layer}_{i}");
            let mut deps = Vec::new();
            if layer > 0 {
                deps.push(format!("c_{}_{}", layer - 1, i));
                deps.push(format!("c_{}_{}", layer - 1, (i + 7) % width));
                if i % 3 == 0 {
                    deps.push(format!("c_{}_{}", layer - 1, (i + 19) % width));
                }
            }
            let dep_refs: Vec<&str> = deps.iter().map(|s| s.as_str()).collect();
            let node = if layer + 1 == layers {
                CrateNode::binary(
                    name,
                    "x86_64-sex-app",
                    "lean-fast",
                    300 + (i as u64 * 17) % 900,
                    1200 + (i as u64 * 53) % 4000,
                    400 + (i as u64 * 13) % 800,
                    120,
                    &dep_refs,
                )
            } else {
                CrateNode::library(
                    name,
                    "x86_64-sex",
                    "release",
                    200 + (i as u64 * 11) % 600,
                    800 + (i as u64 * 37) % 2500,
                    &dep_refs,
                )
            };
            g.add_crate(node).unwrap();
        }
    }
    g
}

fn verify_schedule_invariants(plan: &SchedulePlan, graph: &BuildGraph) {
    let mut by_core: BTreeMap<CoreSlot, Vec<(u64, u64)>> = BTreeMap::new();
    let mut task_times: BTreeMap<(String, CompileStage), (u64, u64)> = BTreeMap::new();
    let mut total_cpu = 0u64;
    let mut p_busy = 0u64;
    let mut e_busy = 0u64;
    let mut makespan = 0u64;

    for t in &plan.tasks {
        assert_eq!(t.end_ms, t.start_ms.saturating_add(t.duration_ms));
        total_cpu = total_cpu.saturating_add(t.duration_ms);
        makespan = makespan.max(t.end_ms);
        match t.core.class {
            sex_build::dag::CoreClass::PCore => {
                assert!(t.core.index < plan.p_cores);
                p_busy = p_busy.saturating_add(t.duration_ms);
            }
            sex_build::dag::CoreClass::ECore => {
                assert!(t.core.index < plan.e_cores);
                e_busy = e_busy.saturating_add(t.duration_ms);
            }
        }
        if t.duration_ms > 0 {
            by_core.entry(t.core).or_default().push((t.start_ms, t.end_ms));
        }
        let prev = task_times.insert((t.crate_name.clone(), t.stage), (t.start_ms, t.end_ms));
        assert!(prev.is_none(), "duplicate scheduled task {:?}", (t.crate_name.clone(), t.stage));
    }

    assert_eq!(plan.total_cpu_ms, total_cpu);
    assert_eq!(plan.p_core_busy_ms, p_busy);
    assert_eq!(plan.e_core_busy_ms, e_busy);
    assert_eq!(plan.makespan_ms, makespan);

    // Zero overlapping tasks on any core slot.
    for (slot, mut spans) in by_core {
        spans.sort_unstable();
        for pair in spans.windows(2) {
            assert!(
                pair[0].1 <= pair[1].0,
                "overlapping tasks on {slot}: {:?} vs {:?}",
                pair[0],
                pair[1]
            );
        }
    }

    // Intra-crate stage ordering and inter-crate dependency ordering.
    for node in graph.nodes() {
        let mut prev_end = 0u64;
        for &stage in &CompileStage::ALL {
            if let Some(&(s, e)) = task_times.get(&(node.name.clone(), stage)) {
                assert!(
                    s >= prev_end,
                    "intra-crate ordering violation on {}:{}: start {s} < prev end {prev_end}",
                    node.name,
                    stage
                );
                prev_end = e;
            }
        }

        let first_start = CompileStage::ALL
            .iter()
            .filter_map(|&st| task_times.get(&(node.name.clone(), st)).map(|x| x.0))
            .next();
        if let Some(fs) = first_start {
            for dep in &node.deps {
                let dep_node = graph.get(dep).unwrap();
                let required_end = if plan.rmeta_pipelining && !dep_node.is_binary {
                    task_times
                        .get(&(dep.clone(), CompileStage::Metadata))
                        .map(|x| x.1)
                        .unwrap_or(0)
                } else {
                    CompileStage::ALL
                        .iter()
                        .rev()
                        .filter_map(|&st| task_times.get(&(dep.clone(), st)).map(|x| x.1))
                        .next()
                        .unwrap_or(0)
                };
                assert!(
                    fs >= required_end,
                    "dep ordering violation: {} starts at {fs} before dep {} unblocks at {required_end}",
                    node.name,
                    dep
                );
            }
        }
    }
}

fn make_exec_elf(vaddr: u64, code: &[u8]) -> Vec<u8> {
    let off = 0x100usize;
    let mut elf = vec![0u8; off + code.len()];
    elf[0..4].copy_from_slice(b"\x7fELF");
    elf[4] = 2;
    elf[5] = 1;
    elf[16..18].copy_from_slice(&2u16.to_le_bytes());
    elf[32..40].copy_from_slice(&64u64.to_le_bytes());
    elf[54..56].copy_from_slice(&56u16.to_le_bytes());
    elf[56..58].copy_from_slice(&1u16.to_le_bytes());
    let ph = 64usize;
    elf[ph..ph + 4].copy_from_slice(&1u32.to_le_bytes());
    elf[ph + 4..ph + 8].copy_from_slice(&5u32.to_le_bytes());
    elf[ph + 8..ph + 16].copy_from_slice(&(off as u64).to_le_bytes());
    elf[ph + 16..ph + 24].copy_from_slice(&vaddr.to_le_bytes());
    elf[ph + 32..ph + 40].copy_from_slice(&(code.len() as u64).to_le_bytes());
    elf[ph + 40..ph + 48].copy_from_slice(&(code.len() as u64).to_le_bytes());
    elf[off..off + code.len()].copy_from_slice(code);
    elf
}

fn build_120_stage_spec() -> String {
    let mut s = String::from(
        "[spec]\nversion = \"1.0.0\"\nabi_version_hash = \"abc\"\ncontract_sha256 = \"def\"\ntarget = \"x86_64-sex.json\"\n\n\
         [forbidden_env]\nvars = [\"A\", \"B\", \"C\"]\nprefixes = [\"CARGO_\"]\n\n\
         [allowed]\ncrates = [\"sex-kernel\", \"sex-pdx\"]\n\n\
         [[stage]]\nid = \"prep_iso_root\"\naction = \"prep_iso_root\"\nartifacts = [\"iso_root\"]\n\n",
    );
    for i in 0..118usize {
        s.push_str(&format!(
            "[[stage]]\nid = \"stage_{i}\"\naction = \"cargo_manifest\"\ntarget = \"x86_64-sex-app.json\"\nprofile = \"lean-fast\"\n\
             manifest = \"apps/app_{i}/Cargo.toml\" # inline comment\n\
             rustflags = \"-C target-cpu=x86-64-v3\"\n\
             dest_artifact = \"iso_root/programs/app_{i}\"\n"
        ));
        if i > 0 {
            s.push_str(&format!(
                "consumed_inputs = [\"iso_root/programs/app_{}\"]\n",
                i - 1
            ));
        }
        s.push('\n');
    }
    s.push_str("[[stage]]\nid = \"boot_image\"\naction = \"boot_image\"\nartifacts = [\"boot.img\"]\n");
    s
}

// ============================================================================
// 1. DAG Parity & Adversarial Tests
// ============================================================================

#[test]
fn dag_schedule_and_topo_invariants_across_all_modes_and_wide_cores() {
    let g80 = sexos_80_crate_graph();
    let topo = g80.topological_order().unwrap();
    assert_eq!(topo.len(), 80);

    // Every dependency appears strictly before its dependent in topological order.
    let mut pos = vec![0usize; 80];
    for (rank, &node_idx) in topo.iter().enumerate() {
        pos[node_idx] = rank;
    }
    for (i, node) in g80.nodes().iter().enumerate() {
        for dep in &node.deps {
            let dep_idx = g80.nodes().iter().position(|n| &n.name == dep).unwrap();
            assert!(pos[dep_idx] < pos[i], "topo violation: {dep} after {}", node.name);
        }
    }

    for policy in [SchedulePolicy::CriticalPath, SchedulePolicy::Fifo] {
        for rmeta_pipelining in [true, false] {
            for allow_core_spillover in [true, false] {
                let cfg = SchedulerConfig {
                    p_cores: 6,
                    e_cores: 4,
                    rmeta_pipelining,
                    policy,
                    p_core_threshold_ms: 800,
                    allow_core_spillover,
                };
                let plan = g80.schedule(&cfg).unwrap();
                verify_schedule_invariants(&plan, &g80);
            }
        }
    }

    // >64 cores exercises the multi-word `CoreBitset::extra` path.
    let wide_cfg = SchedulerConfig {
        p_cores: 80,
        e_cores: 72,
        rmeta_pipelining: true,
        policy: SchedulePolicy::CriticalPath,
        p_core_threshold_ms: 800,
        allow_core_spillover: true,
    };
    let g400 = build_layered_graph(8, 50);
    let wide_plan = g400.schedule(&wide_cfg).unwrap();
    verify_schedule_invariants(&wide_plan, &g400);
}

#[test]
fn dag_adversarial_deep_chain_cycles_zero_dur_and_no_core_deadlock() {
    // Deep 4,000-node acyclic chain (would overflow stack under recursive DFS).
    let mut deep = BuildGraph::new();
    for i in 0..4000usize {
        let deps = if i == 0 {
            Vec::new()
        } else {
            vec![format!("n_{}", i - 1)]
        };
        deep.add_crate(CrateNode {
            name: format!("n_{i}"),
            target: "x86_64-sex".to_string(),
            profile: "release".to_string(),
            deps,
            metadata_ms: 1,
            codegen_ms: 1,
            link_ms: 0,
            pack_ms: 0,
            is_binary: false,
            rustflags: String::new(),
        })
        .unwrap();
    }
    deep.validate().unwrap();
    let order = deep.topological_order().unwrap();
    assert_eq!(order.len(), 4000);
    assert_eq!(order[0], 0);
    assert_eq!(order[3999], 3999);

    // Self-loop cycle.
    let mut self_loop = BuildGraph::new();
    self_loop
        .add_crate(CrateNode::library("self", "x86_64-sex", "release", 10, 10, &["self"]))
        .unwrap();
    assert!(matches!(self_loop.validate(), Err(DagError::CycleDetected(_))));

    // Duplicate crate.
    let mut dup = BuildGraph::new();
    dup.add_crate(CrateNode::library("x", "x86_64-sex", "release", 10, 10, &[]))
        .unwrap();
    assert_eq!(
        dup.add_crate(CrateNode::library("x", "x86_64-sex", "release", 10, 10, &[])),
        Err(DagError::DuplicateCrate("x".to_string()))
    );

    // Zero cores -> NoCoresConfigured.
    let mut single = BuildGraph::new();
    single
        .add_crate(CrateNode::binary("app", "x86_64-sex", "release", 1000, 5000, 500, 100, &[]))
        .unwrap();
    assert_eq!(
        single.schedule(&SchedulerConfig {
            p_cores: 0,
            e_cores: 0,
            ..Default::default()
        }),
        Err(DagError::NoCoresConfigured)
    );

    // Spillover disabled + p_cores=0 with PCore-preferred task must return NoCoresConfigured
    // instead of spinning forever!
    assert_eq!(
        single.schedule(&SchedulerConfig {
            p_cores: 0,
            e_cores: 2,
            allow_core_spillover: false,
            ..Default::default()
        }),
        Err(DagError::NoCoresConfigured)
    );

    // Zero-duration placeholder chain + saturating u64::MAX duration without overflow panic.
    let mut edge_g = BuildGraph::new();
    edge_g
        .add_crate(CrateNode::library("z0", "x86_64-sex", "release", 0, 0, &[]))
        .unwrap();
    edge_g
        .add_crate(CrateNode::library("z1", "x86_64-sex", "release", 0, 0, &["z0"]))
        .unwrap();
    edge_g
        .add_crate(CrateNode::library("big", "x86_64-sex", "release", u64::MAX - 10, 100, &["z1"]))
        .unwrap();
    let plan = edge_g.schedule(&SchedulerConfig::default()).unwrap();
    assert_eq!(plan.makespan_ms, u64::MAX);
}

// ============================================================================
// 2. Cache, SHA-256, Merkle & Differential LRU Oracle Tests
// ============================================================================

#[test]
fn cache_sha256_streaming_hex_and_merkle_parity() {
    // Streaming chunk-size parity across block boundaries (55, 56, 63, 64, 65, 128, 1024).
    let data: Vec<u8> = (0..4096usize).map(|i| ((i * 73 + 29) & 0xFF) as u8).collect();
    for len in [0usize, 1, 55, 56, 57, 63, 64, 65, 119, 120, 127, 128, 129, 1000, 4096] {
        let slice = &data[..len];
        let oneshot = sha256(slice);
        for step in [1usize, 7, 13, 63, 64, 65] {
            let mut h = Sha256::new();
            for chunk in slice.chunks(step) {
                h.update(chunk);
            }
            assert_eq!(h.finalize(), oneshot, "SHA-256 mismatch len={len} step={step}");
        }
    }

    // Digest hex round-trip across all 256 byte values + uppercase + invalid rejections.
    for base in (0u16..256).step_by(32) {
        let mut raw = [0u8; 32];
        for (i, dst) in raw.iter_mut().enumerate() {
            *dst = (base as usize + i) as u8;
        }
        let d = Digest(raw);
        let hex = d.to_hex();
        assert_eq!(Digest::from_hex(&hex), Some(d));
        assert_eq!(Digest::from_hex(&hex.to_ascii_uppercase()), Some(d));
    }
    assert!(Digest::from_hex("short").is_none());
    assert!(Digest::from_hex(&"0".repeat(63)).is_none());
    assert!(Digest::from_hex(&"0".repeat(65)).is_none());
    assert!(Digest::from_hex(&format!("{}g", "0".repeat(63))).is_none());
    assert!(Digest::from_hex(&format!("{}\x00", "0".repeat(63))).is_none());
    assert!(Digest::from_hex(&format!("{}\x7f", "0".repeat(63))).is_none());

    // Merkle root order independence across odd & even counts (0..=17, 65).
    for count in [0usize, 1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 65] {
        let sorted: Vec<MerkleEntry> = (0..count)
            .map(|i| MerkleEntry {
                path: format!("src/f_{i:03}.rs"),
                content_hash: sha256(&i.to_le_bytes()),
            })
            .collect();
        let mut reversed = sorted.clone();
        reversed.reverse();
        assert_eq!(compute_merkle_root(&sorted), compute_merkle_root(&reversed));
    }

    // Telemetry manifest rejects C0/DEL/C1 control characters.
    assert!(CacheTelemetry::from_manifest_string("lookups=1\x00\n").is_none());
    assert!(CacheTelemetry::from_manifest_string("lookups=1\x7f\n").is_none());
    assert!(CacheTelemetry::from_manifest_string("lookups=1\u{0085}\n").is_none());
}

#[test]
fn cache_differential_lru_oracle_2000_ops() {
    // Naive BTreeMap reference LRU matching the exact BuildCache contract.
    struct OracleCache {
        max_bytes: u64,
        max_entries: usize,
        entries: BTreeMap<ArtifactKey, (u64, u64, u64)>, // (size, cpu_ms, tick)
        used_bytes: u64,
        tick: u64,
        lookups: u64,
        hits: u64,
        misses: u64,
        evictions: u64,
        saved_cpu_ms: u64,
        restored_bytes: u64,
    }

    impl OracleCache {
        fn new(max_bytes: u64, max_entries: usize) -> Self {
            Self {
                max_bytes,
                max_entries,
                entries: BTreeMap::new(),
                used_bytes: 0,
                tick: 0,
                lookups: 0,
                hits: 0,
                misses: 0,
                evictions: 0,
                saved_cpu_ms: 0,
                restored_bytes: 0,
            }
        }

        fn lookup(&mut self, key: &ArtifactKey) -> bool {
            self.lookups += 1;
            self.tick += 1;
            if let Some(e) = self.entries.get_mut(key) {
                e.2 = self.tick;
                self.hits += 1;
                self.saved_cpu_ms += e.1;
                self.restored_bytes += e.0;
                true
            } else {
                self.misses += 1;
                false
            }
        }

        fn insert(&mut self, key: ArtifactKey, size: u64, cpu_ms: u64) -> Vec<ArtifactKey> {
            self.tick += 1;
            if let Some(old) = self.entries.remove(&key) {
                self.used_bytes -= old.0;
            }
            let mut evicted = Vec::new();
            if size > self.max_bytes || self.max_entries == 0 {
                return evicted;
            }
            while !self.entries.is_empty()
                && (self.used_bytes + size > self.max_bytes || self.entries.len() >= self.max_entries)
            {
                let (&victim, _) = self.entries.iter().min_by_key(|(&k, e)| (e.2, k)).unwrap();
                let removed = self.entries.remove(&victim).unwrap();
                self.used_bytes -= removed.0;
                self.evictions += 1;
                evicted.push(victim);
            }
            self.used_bytes += size;
            self.entries.insert(key, (size, cpu_ms, self.tick));
            evicted
        }
    }

    let policy = CachePolicy {
        max_bytes: 4096,
        max_entries: 19,
        restore_mode: RestoreMode::CoWReflink,
        allow_hardlink_fallback: true,
    };
    let mut fast = BuildCache::new(policy);
    let mut oracle = OracleCache::new(4096, 19);

    let keys: Vec<ArtifactKey> = (0..64usize)
        .map(|i| ArtifactKey(sha256(&i.to_le_bytes())))
        .collect();

    let mut rng: u64 = 0x5EED_CAFE_BABE_1234;
    for step in 0..2000usize {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let k_idx = ((rng >> 32) as usize) % keys.len();
        let op = (rng >> 16) % 5;
        let key = keys[k_idx];

        if op < 3 {
            let f_hit = fast.lookup(&key).is_some();
            let o_hit = oracle.lookup(&key);
            assert_eq!(f_hit, o_hit, "lookup mismatch at step {step}");
        } else {
            // Occasionally inject oversized items (> max_bytes) to test rejection.
            let size = if op == 4 && step % 37 == 0 {
                5000
            } else {
                64 + ((rng >> 24) % 512)
            };
            let cpu = 50 + ((rng >> 40) % 1000);
            let f_ev = fast.insert(key, "crate", CompileStage::Codegen, key.0, size, cpu);
            let o_ev = oracle.insert(key, size, cpu);
            assert_eq!(f_ev, o_ev, "eviction mismatch at step {step}");
        }

        assert_eq!(fast.len(), oracle.entries.len(), "len mismatch at step {step}");
        assert_eq!(fast.used_bytes(), oracle.used_bytes, "bytes mismatch at step {step}");
    }

    let tel = fast.telemetry();
    assert_eq!(tel.lookups, oracle.lookups);
    assert_eq!(tel.hits, oracle.hits);
    assert_eq!(tel.misses, oracle.misses);
    assert_eq!(tel.evictions, oracle.evictions);
    assert_eq!(tel.saved_cpu_ms, oracle.saved_cpu_ms);
    assert_eq!(tel.restored_bytes, oracle.restored_bytes);
}

// ============================================================================
// 3. SWAR Scanner Exhaustive Parity Tests
// ============================================================================

#[test]
fn scan_swar_exhaustive_alignment_and_classification_parity() {
    // Exhaustive 256x256 check of `classify_after_0f` against reference formula.
    for b1 in 0u8..=255 {
        for b2 in 0u8..=255 {
            let expected = if b1 == 0x01 && b2 == 0xEF {
                Some(ForbiddenInstruction::Wrpkru)
            } else if b1 == 0xAE && ((b2 >> 3) & 7) == 5 && (b2 >> 6) != 3 {
                Some(ForbiddenInstruction::Xrstor)
            } else if b1 == 0xC7 && ((b2 >> 3) & 7) == 3 && (b2 >> 6) != 3 {
                Some(ForbiddenInstruction::Xrstors)
            } else {
                None
            };
            assert_eq!(classify_after_0f(b1, b2), expected, "b1={b1:#x} b2={b2:#x}");
        }
    }

    // Naive reference oracle.
    let oracle = |data: &[u8]| -> Vec<(usize, ForbiddenInstruction)> {
        if data.len() < 3 {
            return Vec::new();
        }
        let mut out = Vec::new();
        for i in 0..data.len() - 2 {
            if data[i] == 0x0F {
                if let Some(inst) = classify_after_0f(data[i + 1], data[i + 2]) {
                    out.push((i, inst));
                }
            }
        }
        out
    };

    // Every offset across 64-byte SIMD + 8-byte SWAR + scalar tail boundaries.
    let triples: [[u8; 3]; 5] = [
        [0x0F, 0x01, 0xEF],
        [0x0F, 0xAE, 0x28],
        [0x0F, 0xC7, 0x18],
        [0x0F, 0x0E, 0xEF], // SWAR borrow false-positive trap
        [0x0F, 0x0F, 0x01], // overlapping 0x0F chain
    ];
    for pat in triples {
        for len in [0usize, 1, 2, 3, 7, 8, 9, 63, 64, 65, 66, 127, 128, 131] {
            for pos in 0..len.saturating_sub(2) {
                let mut buf = vec![0x90u8; len];
                buf[pos..pos + 3].copy_from_slice(&pat);
                assert_eq!(
                    scan_slice_swar(&buf),
                    oracle(&buf),
                    "mismatch len={len} pos={pos} pat={pat:02x?}"
                );
            }
        }
    }

    // Dense adversarial buffer with alternating 0x0F, 0x0E, 0x01, 0xEF, 0xAE, 0x28, 0xC7, 0x18.
    let alphabet = [0x0Fu8, 0x0E, 0x01, 0xEF, 0xAE, 0x28, 0xC7, 0x18, 0x0F, 0x0F];
    let dense: Vec<u8> = (0..517).map(|i| alphabet[(i * 7 + 3) % alphabet.len()]).collect();
    assert_eq!(scan_slice_swar(&dense), oracle(&dense));
    let verdict = scan_raw_bytes(&dense);
    assert_eq!(verdict.findings().len(), oracle(&dense).len());
}

// ============================================================================
// 4. Spec TOML & SXSX Hardening Tests
// ============================================================================

#[test]
fn spec_rejects_control_chars_unclosed_arrays_and_section_confusion() {
    let valid_base = "[spec]\nversion = \"1.0.0\"\n";
    assert!(parse_build_spec(valid_base).is_ok());

    // Valid non-ASCII UTF-8 (non-C1) is allowed.
    let valid_utf8 = "[spec]\nversion = \"1.0.0\"\n# café résumé\n";
    assert!(parse_build_spec(valid_utf8).is_ok());

    // C0, DEL (0x7F), and C1 (U+0080..=U+009F) MUST be rejected.
    let bad_inputs = [
        "[spec]\nversion = \"1.0\x00.0\"\n",
        "[spec]\nversion = \"1.0\x1b.0\"\n",
        "[spec]\nversion = \"1.0\x7f.0\"\n",
        "[spec]\nversion = \"1.0\u{0080}.0\"\n",
        "[spec]\nversion = \"1.0\u{0085}.0\"\n",
        "[spec]\nversion = \"1.0\u{009f}.0\"\n",
        "[spec]\nversion = \"1.0.0\" # bad\x7fcomment\n",
    ];
    for bad in bad_inputs {
        assert!(
            matches!(parse_build_spec(bad), Err(SpecError::ParseError { .. })),
            "expected ParseError for {bad:?}"
        );
    }

    // Unterminated multi-line array at EOF MUST fail.
    let unclosed = "[spec]\nversion = \"1.0.0\"\n[allowed]\ncrates = [\n  \"sex-kernel\"\n";
    assert!(matches!(
        parse_build_spec(unclosed),
        Err(SpecError::ParseError { .. })
    ));

    // Section scoping: `vars = [...]` inside `[[stage]]` must NOT overwrite `[forbidden_env].vars`!
    let scoped = r#"
[spec]
version = "1.0.0"

[forbidden_env]
vars = ["REAL_VAR"]

[[stage]]
id = "s1"
action = "prep_iso_root"
vars = ["HIJACK_ATTEMPT"]
artifacts = ["iso_root"]
"#;
    let parsed = parse_build_spec(scoped).unwrap();
    assert_eq!(parsed.forbidden_env_vars, vec!["REAL_VAR".to_string()]);

    // SXSX descriptor hardening: control chars, invalid target_id, non-zero reserved byte.
    let bad_desc = HotswapDeployDescriptor::fast_dev_hotswap(
        "bad\x1bname",
        1,
        1,
        1,
        BuildTarget::X86_64Sex,
        sha256(b"elf"),
        sha256(b"cap"),
    );
    let wire_bad = bad_desc.encode();
    assert!(matches!(
        HotswapDeployDescriptor::decode(&wire_bad),
        Err(SpecError::ParseError { .. })
    ));

    // Re-sign a frame with non-zero reserved byte (offset 27) -> must reject!
    let good_desc = HotswapDeployDescriptor::fast_dev_hotswap(
        "sexfiles",
        1,
        1,
        1,
        BuildTarget::X86_64Sex,
        sha256(b"elf"),
        sha256(b"cap"),
    );
    let mut forged = good_desc.encode();
    let body_len = forged.len() - 32;
    forged[27] = 1; // reserved byte != 0
    let sig = sha256(&forged[..body_len]);
    forged[body_len..].copy_from_slice(sig.as_bytes());
    assert_eq!(
        HotswapDeployDescriptor::decode(&forged),
        Err(SpecError::TruncatedDescriptor)
    );

    // Re-sign a frame with invalid target_id = 99 (offset 24) -> must reject!
    let mut forged_tgt = good_desc.encode();
    forged_tgt[24] = 99;
    let sig2 = sha256(&forged_tgt[..body_len]);
    forged_tgt[body_len..].copy_from_slice(sig2.as_bytes());
    assert_eq!(
        HotswapDeployDescriptor::decode(&forged_tgt),
        Err(SpecError::TruncatedDescriptor)
    );
}

// ============================================================================
// 5. Neutralizer Batched-CFG Parity & Hardening Tests
// ============================================================================

#[test]
fn neutralize_batched_cfg_multi_hit_and_dominance() {
    // 24 valid shiftable `call rel32` hits with branches -> solved in 1 pass & clean after shift!
    let mut code = vec![0x90u8; 512];
    for i in 0..24usize {
        code.extend_from_slice(&[0xE8, 0x0F, 0x01, 0xEF, 0x00]);
        code.extend_from_slice(&[0x90u8; 8]);
        if i % 3 == 0 {
            code.extend_from_slice(&[0x74, 0x02, 0x90, 0x90]);
        }
    }
    code.push(0xC3);
    let elf = make_exec_elf(0x401000, &code);
    let plan = neutralize_plan(&elf, &NeutralizeConfig::strict()).unwrap();
    assert_eq!(plan.hits.len(), 24);
    assert!(plan.shift_plan.is_some());
    let mut shifted = elf.clone();
    apply_rel32_shift(&mut shifted, &plan).unwrap();
    assert!(scan_elf_or_raw(&shifted).unwrap().is_clean());

    // Genuine WRPKRU appended after 24 operand hits MUST dominate and fail closed!
    let mut code_with_genuine = code.clone();
    code_with_genuine.pop(); // remove RET
    code_with_genuine.extend_from_slice(&[0x0F, 0x01, 0xEF, 0xC3]);
    let elf_genuine = make_exec_elf(0x401000, &code_with_genuine);
    assert!(matches!(
        neutralize_plan(&elf_genuine, &NeutralizeConfig::strict()),
        Err(NeutralizeError::GenuineForbiddenInstruction(_))
    ));

    // CFG budget exhaustion (> 16,384 NOPs before an operand hit) fails closed!
    let mut huge = vec![0x90u8; 16_500];
    huge.extend_from_slice(&[0xE8, 0x0F, 0x01, 0xEF, 0x00, 0xC3]);
    let elf_huge = make_exec_elf(0x401000, &huge);
    assert!(matches!(
        neutralize_plan(&elf_huge, &NeutralizeConfig::strict()),
        Err(NeutralizeError::GenuineForbiddenInstruction(_))
    ));

    // Unreachable verified padding after RET neutralizes cleanly with multiple hits.
    let mut pad_code = vec![0x90u8; 64];
    pad_code[0] = 0xC3;
    pad_code[16..19].copy_from_slice(&[0x0F, 0x01, 0xEF]);
    pad_code[32..35].copy_from_slice(&[0x0F, 0xAE, 0x28]);
    let elf_pad = make_exec_elf(0x401000, &pad_code);
    let cfg = NeutralizeConfig::with_padding_ranges(vec![PaddingRange::new(
        0x108,
        0x140,
        PaddingKind::NopSled,
    )]);
    let out = neutralize_elf_text(&elf_pad, &cfg).unwrap();
    assert_eq!(out.rewrites_applied, 2);
    assert!(scan_elf_or_raw(&out.bytes).unwrap().is_clean());
}

// ============================================================================
// 6. Release black_box Micro-Benchmarks
// ============================================================================

#[test]
fn release_black_box_microbenchmarks() {
    let release_mode = !cfg!(debug_assertions);
    let scale = |rel: u32, dbg: u32| if release_mode { rel } else { dbg };

    let run_bench = |name: &str, iters: u32, mut f: Box<dyn FnMut()>| {
        f();
        let t0 = Instant::now();
        for _ in 0..iters {
            f();
        }
        let dt = t0.elapsed();
        let ns_per = dt.as_nanos() as f64 / iters as f64;
        println!("{name:<36} {ns_per:12.1} ns/iter  ({iters} iters)");
    };

    let g80 = sexos_80_crate_graph();
    let cfg = SchedulerConfig::default();
    run_bench(
        "dag::schedule(80 crates)",
        scale(500, 3),
        Box::new(|| {
            black_box(g80.schedule(black_box(&cfg)).unwrap());
        }),
    );

    let g400 = build_layered_graph(8, 50);
    run_bench(
        "dag::schedule(400 crates)",
        scale(40, 2),
        Box::new(|| {
            black_box(g400.schedule(black_box(&cfg)).unwrap());
        }),
    );

    run_bench(
        "dag::topological_order(400)",
        scale(1000, 5),
        Box::new(|| {
            black_box(g400.topological_order().unwrap());
        }),
    );

    let buf_1m: Vec<u8> = (0..1024 * 1024)
        .map(|i| ((i * 131 + 17) & 0xFF) as u8)
        .collect();
    run_bench(
        "cache::sha256(1 MiB)",
        scale(60, 1),
        Box::new(|| {
            black_box(sha256(black_box(&buf_1m)));
        }),
    );

    let d = sha256(b"hex-bench");
    run_bench(
        "cache::Digest::to_hex+from_hex",
        scale(50_000, 200),
        Box::new(|| {
            let s = black_box(d).to_hex();
            black_box(Digest::from_hex(black_box(&s)).unwrap());
        }),
    );

    let merkle_entries: Vec<MerkleEntry> = (0..512usize)
        .map(|i| MerkleEntry {
            path: format!("crates/mod_{i:03}/src/lib.rs"),
            content_hash: sha256(&i.to_le_bytes()),
        })
        .collect();
    run_bench(
        "cache::compute_merkle_root(512)",
        scale(200, 2),
        Box::new(|| {
            black_box(compute_merkle_root(black_box(&merkle_entries)));
        }),
    );

    let dep_hashes: Vec<(String, Digest)> = (0..32usize)
        .map(|i| (format!("dep_{i:02}"), sha256(&i.to_le_bytes())))
        .collect();
    let dep_refs: Vec<(&str, Digest)> = dep_hashes.iter().map(|(s, d)| (s.as_str(), *d)).collect();
    let src_root = compute_merkle_root(&merkle_entries);
    run_bench(
        "cache::ArtifactKey::compute(32deps)",
        scale(5000, 20),
        Box::new(|| {
            black_box(ArtifactKey::compute(black_box(&ArtifactKeyInputs {
                crate_name: "splicy-studio",
                stage: CompileStage::Codegen,
                source_merkle_root: src_root,
                toolchain: "rustc-1.99.0-nightly",
                target: "x86_64-sex-app",
                profile: "lean-fast",
                rustflags: "-C target-cpu=x86-64-v3",
                dep_rmeta_hashes: &dep_refs,
            })));
        }),
    );

    let keys: Vec<ArtifactKey> = (0..4608usize)
        .map(|i| ArtifactKey(sha256(&i.to_le_bytes())))
        .collect();
    run_bench(
        "cache::BuildCache(4096 + 512 evict)",
        scale(20, 1),
        Box::new(|| {
            let mut c = BuildCache::new(CachePolicy {
                max_bytes: 4096 * 1024,
                max_entries: 4096,
                restore_mode: RestoreMode::CoWReflink,
                allow_hardlink_fallback: true,
            });
            for &k in &keys[..4096] {
                c.insert(k, "k", CompileStage::Codegen, k.0, 1024, 100);
            }
            for i in 0..512 {
                black_box(c.lookup(&keys[i * 4]));
                black_box(c.insert(keys[4096 + i], "k", CompileStage::Codegen, keys[4096 + i].0, 1024, 100));
            }
            black_box(c.telemetry());
        }),
    );

    let mut scan_buf = vec![0x90u8; 4 * 1024 * 1024];
    for pos in (1000..scan_buf.len() - 16).step_by(65536) {
        scan_buf[pos] = 0x0F;
        scan_buf[pos + 1] = 0x1F;
        scan_buf[pos + 2] = 0x44;
    }
    run_bench(
        "scan::scan_slice_swar(4 MiB)",
        scale(200, 1),
        Box::new(|| {
            black_box(scan_slice_swar(black_box(&scan_buf)));
        }),
    );

    let spec_toml = build_120_stage_spec();
    run_bench(
        "spec::parse_build_spec(120 stages)",
        scale(500, 3),
        Box::new(|| {
            black_box(parse_build_spec(black_box(&spec_toml)).unwrap());
        }),
    );

    let parsed_spec = parse_build_spec(&spec_toml).unwrap();
    run_bench(
        "spec::to_build_graph(120 stages)",
        scale(500, 3),
        Box::new(|| {
            black_box(parsed_spec.to_build_graph());
        }),
    );

    let mut multi_code = vec![0x90u8; 8000];
    for i in 0..32usize {
        multi_code.extend_from_slice(&[0xE8, 0x0F, 0x01, 0xEF, 0x00]);
        multi_code.extend_from_slice(&[0x90u8; 16]);
        if i % 4 == 0 {
            multi_code.extend_from_slice(&[0x74, 0x02, 0x90, 0x90]);
        }
    }
    multi_code.push(0xC3);
    let elf = make_exec_elf(0x401000, &multi_code);
    let ncfg = NeutralizeConfig::strict();
    run_bench(
        "neutralize::plan(8KB+32 hits)",
        scale(200, 2),
        Box::new(|| {
            black_box(neutralize_plan(black_box(&elf), black_box(&ncfg)).unwrap());
        }),
    );
}
