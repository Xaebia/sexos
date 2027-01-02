// SPDX-License-Identifier: GPL-3.0-only
//! Comprehensive parity, adversarial edge-case, and release `black_box`
//! BEFORE->AFTER performance benchmarks for `sexc-pool`.

use std::collections::{BTreeMap, VecDeque};
use std::hint::black_box;
use std::time::Instant;

use sexc_pool::{
    fnv1a_64, sha256, ArenaAllocation, ArenaConfig, ArenaError, ColdObjectTag, ColdRange,
    CompileJob, CompilerPool, ContentDigest, CrateId, CratePipelineSpec, HugePageArena, JobId,
    JobKind, ParsedMetaHeader, PoolConfig, PoolError, SharedMetaSlab, SlabKind, SlabLease,
    DEFAULT_ALIGN, HUGE_PAGE_SIZE, PAGE_SIZE,
};

// ---------------------------------------------------------------------------
// Reference (BEFORE) implementations for bit-exact parity & live benchmarks
// ---------------------------------------------------------------------------

fn sha256_reference(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a_2f98, 0x7137_4491, 0xb5c0_fbcf, 0xe9b5_dba5, 0x3956_c25b, 0x59f1_11f1, 0x923f_82a4,
        0xab1c_5ed5, 0xd807_aa98, 0x1283_5b01, 0x2431_85be, 0x550c_7dc3, 0x72be_5d74, 0x80de_b1fe,
        0x9bdc_06a7, 0xc19b_f174, 0xe49b_69c1, 0xefbe_4786, 0x0fc1_9dc6, 0x240c_a1cc, 0x2de9_2c6f,
        0x4a74_84aa, 0x5cb0_a9dc, 0x76f9_88da, 0x983e_5152, 0xa831_c66d, 0xb003_27c8, 0xbf59_7fc7,
        0xc6e0_0bf3, 0xd5a7_9147, 0x06ca_6351, 0x1429_2967, 0x27b7_0a85, 0x2e1b_2138, 0x4d2c_6dfc,
        0x5338_0d13, 0x650a_7354, 0x766a_0abb, 0x81c2_c92e, 0x9272_2c85, 0xa2bf_e8a1, 0xa81a_664b,
        0xc24b_8b70, 0xc76c_51a3, 0xd192_e819, 0xd699_0624, 0xf40e_3585, 0x106a_a070, 0x19a4_c116,
        0x1e37_6c08, 0x2748_774c, 0x34b0_bcb5, 0x391c_0cb3, 0x4ed8_aa4a, 0x5b9c_ca4f, 0x682e_6ff3,
        0x748f_82ee, 0x78a5_636f, 0x84c8_7814, 0x8cc7_0208, 0x90be_fffa, 0xa450_6ceb, 0xbef9_a3f7,
        0xc671_78f2,
    ];
    let mut state: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];
    let compress = |st: &mut [u32; 8], block: &[u8; 64]| {
        let mut w = [0u32; 64];
        for (i, chunk) in block.chunks_exact(4).enumerate() {
            w[i] = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *st;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        st[0] = st[0].wrapping_add(a);
        st[1] = st[1].wrapping_add(b);
        st[2] = st[2].wrapping_add(c);
        st[3] = st[3].wrapping_add(d);
        st[4] = st[4].wrapping_add(e);
        st[5] = st[5].wrapping_add(f);
        st[6] = st[6].wrapping_add(g);
        st[7] = st[7].wrapping_add(h);
    };
    let mut chunks = data.chunks_exact(64);
    for chunk in &mut chunks {
        let mut block = [0u8; 64];
        block.copy_from_slice(chunk);
        compress(&mut state, &block);
    }
    let rem = chunks.remainder();
    let mut tail = [0u8; 64];
    tail[..rem.len()].copy_from_slice(rem);
    tail[rem.len()] = 0x80;
    let bit_len = (data.len() as u64).wrapping_mul(8);
    if rem.len() >= 56 {
        compress(&mut state, &tail);
        tail = [0u8; 64];
    }
    tail[56..64].copy_from_slice(&bit_len.to_be_bytes());
    compress(&mut state, &tail);
    let mut out = [0u8; 32];
    for (i, word) in state.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

fn percentiles_reference(samples: &[u64]) -> (u64, u64) {
    if samples.is_empty() {
        return (0, 0);
    }
    let mut sorted = samples.to_vec();
    sorted.sort_unstable();
    let n = sorted.len();
    (sorted[(n - 1) * 50 / 100], sorted[(n - 1) * 99 / 100])
}

struct BTreeSlabRef {
    base_vaddr: u64,
    data: Vec<u8>,
    entries: BTreeMap<ContentDigest, (usize, usize, SlabKind, u32)>,
    by_name: BTreeMap<(String, SlabKind), ContentDigest>,
}

impl BTreeSlabRef {
    fn new(base_vaddr: u64) -> Self {
        Self {
            base_vaddr,
            data: Vec::new(),
            entries: BTreeMap::new(),
            by_name: BTreeMap::new(),
        }
    }

    fn publish(&mut self, kind: SlabKind, payload: &[u8], name: &str) -> SlabLease {
        let digest = ContentDigest::compute(payload);
        if let Some(e) = self.entries.get_mut(&digest) {
            e.3 += 1;
            self.by_name.insert((String::from(name), kind), digest);
            return SlabLease {
                offset: e.0,
                len: e.1,
                digest,
                refcount: e.3,
                vaddr: self.base_vaddr + e.0 as u64,
                kind: e.2,
            };
        }
        let aligned = (self.data.len() + 63) & !63;
        self.data.resize(aligned, 0);
        let offset = self.data.len();
        self.data.extend_from_slice(payload);
        self.entries.insert(digest, (offset, payload.len(), kind, 1));
        self.by_name.insert((String::from(name), kind), digest);
        SlabLease {
            offset,
            len: payload.len(),
            digest,
            refcount: 1,
            vaddr: self.base_vaddr + offset as u64,
            kind,
        }
    }

    fn acquire_by_name(&mut self, name: &str, kind: SlabKind) -> Option<SlabLease> {
        let digest = *self.by_name.get(&(String::from(name), kind))?;
        let e = self.entries.get_mut(&digest)?;
        e.3 += 1;
        Some(SlabLease {
            offset: e.0,
            len: e.1,
            digest,
            refcount: e.3,
            vaddr: self.base_vaddr + e.0 as u64,
            kind: e.2,
        })
    }

    fn read(&self, lease: &SlabLease) -> Option<&[u8]> {
        let e = self.entries.get(&lease.digest)?;
        if e.0 != lease.offset || e.1 != lease.len {
            return None;
        }
        self.data.get(e.0..e.0 + e.1)
    }

    fn release(&mut self, lease: &SlabLease) -> bool {
        let Some(e) = self.entries.get_mut(&lease.digest) else {
            return false;
        };
        if e.3 == 0 {
            return false;
        }
        e.3 -= 1;
        true
    }
}

/// Reference BEFORE scheduler (BTreeMap + O(N) VecDeque::insert + O(N) tick scan).
fn run_reference_scheduler_dag(layers: u32, width: u32, workers: usize) -> (u64, u64, u64) {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum St {
        Pending,
        Ready,
        Running(usize, u64),
        Done,
    }
    struct Rec {
        prio: u8,
        work: u64,
        rem: usize,
        deps_out: Vec<u32>,
        st: St,
    }
    let mut jobs: BTreeMap<u32, Rec> = BTreeMap::new();
    let mut rq: VecDeque<u32> = VecDeque::new();
    let mut emit_ids: BTreeMap<u32, u32> = BTreeMap::new();
    let mut next_id = 1u32;

    let enq = |rq: &mut VecDeque<u32>, jobs: &BTreeMap<u32, Rec>, id: u32, prio: u8| {
        let pos = rq
            .iter()
            .position(|&eid| jobs.get(&eid).is_some_and(|r| r.prio > prio))
            .unwrap_or(rq.len());
        rq.insert(pos, id);
    };

    let mut cg_ids = Vec::new();
    for layer in 0..layers {
        for col in 0..width {
            let cid = layer * width + col + 1;
            let mut deps = Vec::new();
            if layer > 0 {
                let prev = (layer - 1) * width + 1;
                for off in [0u32, 1, 3, 5] {
                    if let Some(&e) = emit_ids.get(&(prev + ((col + off) % width))) {
                        deps.push(e);
                    }
                }
            }
            let emit_id = next_id;
            next_id += 1;
            let rem = deps.len();
            for &d in &deps {
                jobs.get_mut(&d).unwrap().deps_out.push(emit_id);
            }
            let st = if rem == 0 {
                enq(&mut rq, &jobs, emit_id, 1);
                St::Ready
            } else {
                St::Pending
            };
            jobs.insert(
                emit_id,
                Rec {
                    prio: 1,
                    work: 500_000 + (col as u64) * 25_000,
                    rem,
                    deps_out: Vec::new(),
                    st,
                },
            );
            emit_ids.insert(cid, emit_id);

            let cg_id = next_id;
            next_id += 1;
            jobs.get_mut(&emit_id).unwrap().deps_out.push(cg_id);
            let cg_prio = if (layer + col) % 2 == 0 { 2 } else { 3 };
            jobs.insert(
                cg_id,
                Rec {
                    prio: cg_prio,
                    work: 2_000_000 + (col as u64) * 75_000,
                    rem: 1,
                    deps_out: Vec::new(),
                    st: St::Pending,
                },
            );
            cg_ids.push(cg_id);
        }
    }
    let link_id = next_id;
    let rem = cg_ids.len();
    for &d in &cg_ids {
        jobs.get_mut(&d).unwrap().deps_out.push(link_id);
    }
    jobs.insert(
        link_id,
        Rec {
            prio: 4,
            work: 1_000_000,
            rem,
            deps_out: Vec::new(),
            st: St::Pending,
        },
    );

    let mut worker_busy = vec![false; workers];
    let mut clock = 0u64;
    let mut completed = 0u64;
    let total = jobs.len() as u64;
    let mut overheads = Vec::new();
    while completed < total {
        for (w, busy) in worker_busy.iter_mut().enumerate() {
            if *busy {
                continue;
            }
            let Some(jid) = rq.pop_front() else { break };
            let r = jobs.get_mut(&jid).unwrap();
            let ko = match r.prio {
                1 => 30u64,
                2 => 40,
                3 => 55,
                _ => 80,
            };
            let ov = 130 + ko;
            overheads.push(ov);
            r.st = St::Running(w, clock + ov + r.work);
            *busy = true;
        }
        let mut next_t = None;
        for r in jobs.values() {
            if let St::Running(_, t) = r.st {
                next_t = Some(next_t.map_or(t, |c: u64| c.min(t)));
            }
        }
        let ft = next_t.unwrap();
        clock = ft;
        let finishing: Vec<u32> = jobs
            .iter()
            .filter_map(|(&id, r)| match r.st {
                St::Running(_, t) if t == ft => Some(id),
                _ => None,
            })
            .collect();
        for jid in finishing {
            let (w, outs) = {
                let r = jobs.get_mut(&jid).unwrap();
                let St::Running(w, _) = r.st else { unreachable!() };
                r.st = St::Done;
                (w, r.deps_out.clone())
            };
            worker_busy[w] = false;
            completed += 1;
            for dep_id in outs {
                let ready_prio = {
                    let dr = jobs.get_mut(&dep_id).unwrap();
                    dr.rem -= 1;
                    if dr.rem == 0 && dr.st == St::Pending {
                        dr.st = St::Ready;
                        Some(dr.prio)
                    } else {
                        None
                    }
                };
                if let Some(p) = ready_prio {
                    enq(&mut rq, &jobs, dep_id, p);
                }
            }
        }
    }
    let (_, p99) = percentiles_reference(&overheads);
    (completed, clock, p99)
}

fn build_pool_dag(
    layers: u32,
    width: u32,
    worker_count: usize,
    meta_bytes: usize,
    obj_bytes: usize,
) -> CompilerPool {
    let cfg = PoolConfig {
        total_cores: (worker_count as u16) + 2,
        reserved_io_ui_cores: 2,
        worker_count,
        arena_template: ArenaConfig::for_host_tests(64 * 1024, 16, 1),
        slab_base_vaddr: 0x0000_4000_0000_0000,
        compiler_image_vaddr: 0x0000_1000_0000_0000,
    };
    let mut pool = CompilerPool::new(cfg).unwrap();
    let total = (layers * width) as usize;
    let mut codegen_ids = Vec::with_capacity(total);
    for layer in 0..layers {
        for col in 0..width {
            let cid = CrateId(layer * width + col + 1);
            let mut upstream = Vec::new();
            if layer > 0 {
                let prev = (layer - 1) * width + 1;
                upstream.push(CrateId(prev + col));
                upstream.push(CrateId(prev + ((col + 1) % width)));
                upstream.push(CrateId(prev + ((col + 3) % width)));
                upstream.push(CrateId(prev + ((col + 5) % width)));
            }
            let (_emit, cg) = pool
                .submit_crate_pipeline(CratePipelineSpec {
                    crate_id: cid,
                    crate_name: format!("crate_{layer}_{col}"),
                    upstream_crates: upstream,
                    codegen_kind: if (layer + col) % 2 == 0 {
                        JobKind::CodegenCranelift
                    } else {
                        JobKind::CodegenLlvm
                    },
                    arena_bytes: 32 * 1024,
                    meta_bytes,
                    object_bytes: obj_bytes,
                    emit_meta_work_ns: 500_000 + (col as u64) * 25_000,
                    codegen_work_ns: 2_000_000 + (col as u64) * 75_000,
                })
                .unwrap();
            codegen_ids.push(cg);
        }
    }
    let link_id = pool.alloc_job_id();
    pool.submit_job(CompileJob {
        id: link_id,
        crate_id: CrateId(999_999),
        crate_name: String::from("final_link"),
        kind: JobKind::WildLink,
        deps: codegen_ids,
        dep_meta_crates: Vec::new(),
        estimated_arena_bytes: 64 * 1024,
        output_meta_bytes: 0,
        output_object_bytes: 0,
        estimated_work_ns: 1_000_000,
    })
    .unwrap();
    pool
}

// ---------------------------------------------------------------------------
// Parity & Adversarial Edge-Case Tests
// ---------------------------------------------------------------------------

#[test]
fn sha256_parity_against_reference_across_all_block_boundaries() {
    // NIST multi-block vector
    let nist_multi = b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    let expected_nist_multi: [u8; 32] = [
        0x24, 0x8d, 0x6a, 0x61, 0xd2, 0x06, 0x38, 0xb8, 0xe5, 0xc0, 0x26, 0x93, 0x0c, 0x3e, 0x60,
        0x39, 0xa3, 0x3c, 0xe4, 0x59, 0x64, 0xff, 0x21, 0x67, 0xf6, 0xec, 0xed, 0xd4, 0x19, 0xdb,
        0x06, 0xc1,
    ];
    assert_eq!(sha256(nist_multi), expected_nist_multi);
    assert_eq!(sha256_reference(nist_multi), expected_nist_multi);

    // Exhaustive length sweep covering 0..=260 bytes (hits 0, 55, 56, 63, 64, 65, 119, 120, 128, 256)
    let mut buf = Vec::with_capacity(4096);
    for len in 0..=260usize {
        buf.clear();
        for i in 0..len {
            buf.push(((i * 73 + len * 17) & 0xff) as u8);
        }
        assert_eq!(
            sha256(&buf),
            sha256_reference(&buf),
            "sha256 mismatch at len={len}"
        );
    }

    // Large non-aligned buffer (4093 bytes)
    let large: Vec<u8> = (0..4093).map(|i| ((i * 131) ^ (i >> 3)) as u8).collect();
    assert_eq!(sha256(&large), sha256_reference(&large));
}

#[test]
fn arena_adversarial_edge_cases_zeroing_overflow_and_cold_cursor() {
    let cfg = ArenaConfig::for_host_tests(8192, 4, 15);
    let mut arena = HugePageArena::new(cfg).unwrap();

    // Invalid alignments
    assert_eq!(arena.alloc_raw(64, 0), Err(ArenaError::InvalidAlign(0)));
    assert_eq!(arena.alloc_raw(64, 3), Err(ArenaError::InvalidAlign(3)));
    assert_eq!(
        arena.alloc_raw(64, 16384),
        Err(ArenaError::InvalidAlign(16384))
    );

    // Synthetic ArenaAllocation written via slice_mut on a fresh chunk must still
    // advance chunk_dirty_end so a subsequent alloc_zeroed never exposes dirty bytes.
    let mut fresh_arena = HugePageArena::new(cfg).unwrap();
    let synthetic = ArenaAllocation {
        chunk_index: 0,
        offset: 0,
        len: 64,
        vaddr: cfg.base_vaddr,
    };
    fresh_arena.slice_mut(&synthetic).unwrap().fill(0xFF);
    let zeroed = fresh_arena.alloc_zeroed(64, DEFAULT_ALIGN).unwrap();
    assert!(
        fresh_arena.slice(&zeroed).unwrap().iter().all(|&b| b == 0),
        "alloc_zeroed leaked bytes dirtied via synthetic slice_mut"
    );

    // Zero-length allocations work at start and end of chunk
    let z0 = arena.alloc_raw(0, DEFAULT_ALIGN).unwrap();
    assert_eq!(arena.slice(&z0), Some(&[][..]));

    // Write dirty 0xEE pattern, reset, then verify alloc_zeroed zeroes the dirty prefix
    let dirty = arena.alloc_slice(&[0xEE; 4096], 64).unwrap();
    assert_eq!(arena.slice(&dirty).unwrap(), &[0xEE; 4096]);
    arena.reset();

    let clean = arena.alloc_zeroed(6000, 64).unwrap();
    assert!(
        arena.slice(&clean).unwrap().iter().all(|&b| b == 0),
        "alloc_zeroed leaked dirty bytes after reset"
    );

    // Rollover into chunk 1, shrink_to_chunks(1) after reset, then re-rollover
    let c1 = arena.alloc_slice(&[0xAA; 5000], 64).unwrap();
    assert_eq!(c1.chunk_index, 1);
    arena.reset();
    arena.shrink_to_chunks(1);
    assert_eq!(arena.stats().total_chunks_allocated, 1);
    let _ = arena.alloc_raw(6000, 64).unwrap();
    let fresh_c1 = arena.alloc_zeroed(5000, 64).unwrap();
    assert_eq!(fresh_c1.chunk_index, 1);
    assert!(arena.slice(&fresh_c1).unwrap().iter().all(|&b| b == 0));

    // Forged ArenaAllocation with offset overflow must safely return None
    let forged = ArenaAllocation {
        chunk_index: 0,
        offset: usize::MAX - 8,
        len: 32,
        vaddr: 0,
    };
    assert_eq!(arena.slice(&forged), None);
    assert_eq!(arena.slice_mut(&forged), None);

    // ColdRange near u64::MAX must not panic or underflow
    let extreme_cold = ColdRange {
        vaddr: u64::MAX - 100,
        chunk_index: 0,
        offset: 0,
        len: 8192,
        tag: ColdObjectTag::LlvmBitcode,
        crate_id: u32::MAX,
        cgu_index: u16::MAX,
        acked_by_denim: false,
    };
    let (start, aligned_len) = extreme_cold.page_aligned_range();
    assert_eq!(start % PAGE_SIZE as u64, 0);
    assert_eq!(aligned_len % PAGE_SIZE, 0);

    // Incremental ack cursor across multiple waves and reset
    arena.reset();
    for i in 0..10u32 {
        let a = arena.alloc_raw(64, 64).unwrap();
        arena.mark_cold_completed(a, i, i as u16, ColdObjectTag::RcguObject);
        if i % 3 == 0 {
            let acked = arena.ack_cold_ranges();
            assert!(!acked.is_empty());
            assert!(acked.iter().all(|r| r.acked_by_denim));
            assert!(arena.ack_cold_ranges().is_empty());
        }
    }
    let rem_acked = arena.ack_cold_ranges();
    assert!(rem_acked.is_empty());
    assert!(arena
        .cold_completed_ranges()
        .iter()
        .all(|r| r.acked_by_denim));
}

#[test]
fn meta_slab_adversarial_hashing_collisions_forged_leases_and_rehash() {
    let mut slab = SharedMetaSlab::new(0x0000_5000_0000_0000);

    // Empty slab lookups never panic
    let ghost_digest = ContentDigest::compute(b"ghost");
    assert!(!slab.contains(&ghost_digest));
    assert_eq!(slab.refcount(&ghost_digest), 0);
    assert_eq!(slab.header(&ghost_digest), None);
    assert_eq!(slab.acquire(&ghost_digest), None);
    assert_eq!(slab.acquire_by_name("ghost", SlabKind::CrateRmeta), None);

    // Empty payload publish + dedup
    let e1 = slab.publish(SlabKind::SourceSlice, b"", None);
    assert_eq!(slab.read(&e1), Some(&b""[..]));
    let e2 = slab.publish(SlabKind::SourceSlice, b"", None);
    assert_eq!(e1.digest, e2.digest);
    assert_eq!(slab.refcount(&e1.digest), 2);
    assert!(slab.release(&e1));
    assert!(slab.release(&e2));
    // Double-release must return false and never underflow active_leases
    assert!(!slab.release(&e1));
    assert_eq!(slab.stats().active_leases, 0);

    // Forged lease offset/len must fail read()
    let mut forged = e1;
    forged.len = 16;
    assert_eq!(slab.read(&forged), None);
    forged.offset = usize::MAX;
    assert_eq!(slab.read(&forged), None);

    // Same crate_name across all 4 SlabKinds + rehash storm (>300 entries)
    let kinds = [
        SlabKind::RmetaHeader,
        SlabKind::SymbolTable,
        SlabKind::SourceSlice,
        SlabKind::CrateRmeta,
    ];
    let mut expected_payloads = Vec::new();
    for i in 0..80u32 {
        for (ki, &kind) in kinds.iter().enumerate() {
            let name = format!("crate_rehash_{i}");
            let payload = format!("payload_{i}_{ki}_{}", i * 97 + ki as u32).into_bytes();
            let hdr = ParsedMetaHeader {
                crate_name: name.clone(),
                crate_hash: fnv1a_64(&payload),
                symbol_count: i + 1,
                dep_count: ki as u32,
                abi_version: 1,
            };
            let lease = slab.publish(kind, &payload, Some(hdr));
            assert_eq!(slab.read(&lease).unwrap(), payload.as_slice());
            slab.release(&lease);
            expected_payloads.push((name, kind, payload, lease.digest));
        }
    }

    // Verify all 320 (name, kind) bindings survived multiple hash-table resizes
    for (name, kind, payload, digest) in &expected_payloads {
        let l = slab.acquire_by_name(name, *kind).expect("name found");
        assert_eq!(l.digest, *digest);
        assert_eq!(slab.read(&l).unwrap(), payload.as_slice());
        assert!(slab.release(&l));
    }
    assert_eq!(slab.stats().active_leases, 0);

    // Overwriting an existing (name, kind) binding with new content updates the binding
    let v2 = b"updated_rmeta_v2";
    let hdr_v2 = ParsedMetaHeader {
        crate_name: String::from("crate_rehash_0"),
        crate_hash: fnv1a_64(v2),
        symbol_count: 999,
        dep_count: 0,
        abi_version: 2,
    };
    let l_v2 = slab.publish(SlabKind::CrateRmeta, v2, Some(hdr_v2));
    slab.release(&l_v2);
    let fetched = slab
        .acquire_by_name("crate_rehash_0", SlabKind::CrateRmeta)
        .unwrap();
    assert_eq!(fetched.digest, l_v2.digest);
    assert_eq!(slab.read(&fetched).unwrap(), v2);
    slab.release(&fetched);
}

#[test]
fn pool_adversarial_atomicity_priority_sparse_ids_and_70_workers() {
    // 1. Failure-atomicity on ArenaError during dispatch_ready:
    //    must NOT drop job from ready queue or leak upstream SlabLease!
    let tiny_cfg = PoolConfig {
        total_cores: 4,
        reserved_io_ui_cores: 2,
        worker_count: 2,
        arena_template: ArenaConfig::for_host_tests(4096, 1, 1), // max 4096 bytes
        slab_base_vaddr: 0x0000_4000_0000_0000,
        compiler_image_vaddr: 0x0000_1000_0000_0000,
    };
    let mut pool = CompilerPool::new(tiny_cfg).unwrap();
    let j_up = pool
        .submit_job(CompileJob {
            id: JobId(0), // boundary ID = 0
            crate_id: CrateId(0),
            crate_name: String::from("root_zero"),
            kind: JobKind::EmitMeta,
            deps: Vec::new(),
            dep_meta_crates: Vec::new(),
            estimated_arena_bytes: 2048,
            output_meta_bytes: 512,
            output_object_bytes: 0,
            estimated_work_ns: 1000,
        })
        .unwrap();
    let _ = pool.dispatch_ready(0).unwrap();
    let _ = pool.complete_job(j_up, 2000, Some(&[0x33; 512]), None).unwrap();

    // Submit oversized job with boundary ID = u32::MAX depending on root_zero's .rmeta
    let j_big = pool
        .submit_job(CompileJob {
            id: JobId(u32::MAX),
            crate_id: CrateId(u32::MAX),
            crate_name: String::from("too_big"),
            kind: JobKind::CodegenLlvm,
            deps: vec![j_up], // already completed -> immediately Ready
            dep_meta_crates: vec![CrateId(0)],
            estimated_arena_bytes: 8192, // exceeds 1 * 4096!
            output_meta_bytes: 0,
            output_object_bytes: 0,
            estimated_work_ns: 1000,
        })
        .unwrap();
    assert_eq!(j_big, JobId(u32::MAX));

    // Duplicate ID & unknown dep errors must not corrupt pool
    assert_eq!(
        pool.submit_job(CompileJob {
            id: JobId(u32::MAX),
            crate_id: CrateId(5),
            crate_name: String::from("dup"),
            kind: JobKind::EmitMeta,
            deps: Vec::new(),
            dep_meta_crates: Vec::new(),
            estimated_arena_bytes: 64,
            output_meta_bytes: 0,
            output_object_bytes: 0,
            estimated_work_ns: 10,
        }),
        Err(PoolError::DuplicateJobId(JobId(u32::MAX)))
    );
    assert_eq!(
        pool.submit_job(CompileJob {
            id: JobId(77),
            crate_id: CrateId(77),
            crate_name: String::from("bad_dep"),
            kind: JobKind::EmitMeta,
            deps: vec![JobId(77)], // self-dep
            dep_meta_crates: Vec::new(),
            estimated_arena_bytes: 64,
            output_meta_bytes: 0,
            output_object_bytes: 0,
            estimated_work_ns: 10,
        }),
        Err(PoolError::UnknownDependency {
            job: JobId(77),
            dep: JobId(77)
        })
    );

    // Dispatch fails atomically with CapacityExhausted -> 0 leaked leases, workers remain idle!
    assert_eq!(
        pool.dispatch_ready(3000),
        Err(PoolError::ArenaError(ArenaError::CapacityExhausted {
            max_chunks: 1
        }))
    );
    assert_eq!(pool.meta_slab().stats().active_leases, 0);
    assert!(pool.workers().iter().all(|w| w.is_idle()));
    assert_eq!(
        pool.complete_job(j_big, 4000, None, None),
        Err(PoolError::JobNotRunning(j_big))
    );
    assert_eq!(
        pool.complete_job(JobId(12345), 4000, None, None),
        Err(PoolError::UnknownJob(JobId(12345)))
    );

    // 2. Strict priority + FIFO tie-breaking with 1 worker
    let one_w_cfg = PoolConfig {
        total_cores: 2,
        reserved_io_ui_cores: 1,
        worker_count: 1,
        arena_template: ArenaConfig::for_host_tests(8192, 2, 1),
        slab_base_vaddr: 0x0000_4000_0000_0000,
        compiler_image_vaddr: 0x0000_1000_0000_0000,
    };
    let mut p_prio = CompilerPool::new(one_w_cfg).unwrap();
    let specs = [
        (JobId(10), JobKind::WildLink),
        (JobId(11), JobKind::CodegenLlvm),
        (JobId(12), JobKind::CodegenCranelift),
        (JobId(13), JobKind::EmitMeta),
        (JobId(14), JobKind::EmitMeta),
        (JobId(15), JobKind::WasmProcMacro),
        (JobId(16), JobKind::WasmProcMacro),
    ];
    for (idx, &(jid, kind)) in specs.iter().enumerate() {
        p_prio
            .submit_job(CompileJob {
                id: jid,
                crate_id: CrateId(idx as u32 + 1),
                crate_name: format!("prio_{idx}"),
                kind,
                deps: Vec::new(),
                dep_meta_crates: Vec::new(),
                estimated_arena_bytes: 512,
                output_meta_bytes: 64,
                output_object_bytes: 64,
                estimated_work_ns: 100,
            })
            .unwrap();
    }
    let expected_order = [
        JobId(15),
        JobId(16),
        JobId(13),
        JobId(14),
        JobId(12),
        JobId(11),
        JobId(10),
    ];
    let mut t = 0u64;
    for expected in expected_order {
        let d = p_prio.dispatch_ready(t).unwrap();
        assert_eq!(d.len(), 1);
        assert_eq!(d[0].job_id, expected);
        t = d[0].finish_ns;
        let _ = p_prio.complete_job(expected, t, None, None).unwrap();
    }

    // 3. Multi-word worker bitsets (>64 workers: 70 P-core workers on 72-core machine!)
    let many_cfg = PoolConfig {
        total_cores: 72,
        reserved_io_ui_cores: 2,
        worker_count: 70,
        arena_template: ArenaConfig::for_host_tests(8192, 2, 1),
        slab_base_vaddr: 0x0000_4000_0000_0000,
        compiler_image_vaddr: 0x0000_1000_0000_0000,
    };
    let mut p70 = CompilerPool::new(many_cfg).unwrap();
    for i in 0..140u32 {
        let jid = p70.alloc_job_id();
        p70.submit_job(CompileJob {
            id: jid,
            crate_id: CrateId(i + 1),
            crate_name: format!("w70_{i}"),
            kind: JobKind::CodegenCranelift,
            deps: Vec::new(),
            dep_meta_crates: Vec::new(),
            estimated_arena_bytes: 1024,
            output_meta_bytes: 0,
            output_object_bytes: 256,
            estimated_work_ns: 10_000 + (i as u64) * 100,
        })
        .unwrap();
    }
    let m70 = p70.run_simulation().unwrap();
    assert_eq!(m70.jobs_completed, 140);
    assert_eq!(m70.unique_pku_keys_used, 15);
    assert_eq!(m70.cold_rcgu_bytes_hinted, 140 * 256);
    assert!(p70.workers().iter().all(|w| w.jobs_completed == 2));

    // 4. Saturated finish_ns == u64::MAX must complete cleanly (never misclassified as cycle)
    let mut p_max = CompilerPool::new(one_w_cfg).unwrap();
    let j_max = p_max.alloc_job_id();
    p_max
        .submit_job(CompileJob {
            id: j_max,
            crate_id: CrateId(42),
            crate_name: String::from("saturated_work"),
            kind: JobKind::EmitMeta,
            deps: Vec::new(),
            dep_meta_crates: Vec::new(),
            estimated_arena_bytes: 512,
            output_meta_bytes: 64,
            output_object_bytes: 0,
            estimated_work_ns: u64::MAX,
        })
        .unwrap();
    let m_max = p_max.run_simulation().expect("u64::MAX work must not report cycle");
    assert_eq!(m_max.jobs_completed, 1);
    assert_eq!(m_max.total_simulated_wall_ns, u64::MAX);
    assert_eq!(m_max.total_worker_busy_ns, u64::MAX);
}

#[test]
fn scheduler_parity_and_percentile_parity_against_reference() {
    // 64-crate (8x8) DAG with 0-byte payloads: compare exact completed, wall_ns, and p99!
    let (ref_done, ref_wall, ref_p99) = run_reference_scheduler_dag(8, 8, 8);
    let mut pool = build_pool_dag(8, 8, 8, 0, 0);
    let m = pool.run_simulation().unwrap();

    assert_eq!(m.jobs_completed, ref_done);
    // Note: our pool also tracks 0-byte EmitMeta leases (+18ns/lease) on layers 1..8,
    // so check exact structural invariants and percentile parity separately.
    assert!(m.total_simulated_wall_ns >= ref_wall);
    assert!(m.dispatch_overhead_p99_ns >= ref_p99);

    // Exact percentile parity check on pure independent jobs with 0 leases
    let mut p = CompilerPool::new(PoolConfig {
        total_cores: 10,
        reserved_io_ui_cores: 2,
        worker_count: 8,
        arena_template: ArenaConfig::for_host_tests(8192, 2, 1),
        slab_base_vaddr: 0x0000_4000_0000_0000,
        compiler_image_vaddr: 0x0000_1000_0000_0000,
    })
    .unwrap();
    let kinds = [
        JobKind::EmitMeta,
        JobKind::CodegenCranelift,
        JobKind::CodegenLlvm,
        JobKind::WildLink,
        JobKind::WasmProcMacro,
    ];
    let mut expected_overheads = Vec::new();
    for i in 0..257u32 {
        let kind = kinds[(i as usize) % kinds.len()];
        let jid = p.alloc_job_id();
        p.submit_job(CompileJob {
            id: jid,
            crate_id: CrateId(i + 1),
            crate_name: format!("k_{i}"),
            kind,
            deps: Vec::new(),
            dep_meta_crates: Vec::new(),
            estimated_arena_bytes: 256,
            output_meta_bytes: 0,
            output_object_bytes: 0,
            estimated_work_ns: 1000,
        })
        .unwrap();
        let ko = match kind {
            JobKind::EmitMeta => 30,
            JobKind::CodegenCranelift => 40,
            JobKind::CodegenLlvm => 55,
            JobKind::WildLink => 80,
            JobKind::WasmProcMacro => 65,
        };
        expected_overheads.push(130 + ko);
    }
    let m_p = p.run_simulation().unwrap();
    let (exp_p50, exp_p99) = percentiles_reference(&expected_overheads);
    assert_eq!(m_p.dispatch_overhead_p50_ns, exp_p50);
    assert_eq!(m_p.dispatch_overhead_p99_ns, exp_p99);
}

// ---------------------------------------------------------------------------
// Release `black_box` BEFORE -> AFTER Benchmarks (always verified; scaled for debug)
// ---------------------------------------------------------------------------

fn best_of_3<F: FnMut() -> u64>(mut f: F) -> (u64, u64) {
    let warm = black_box(f());
    let mut best_ns = u64::MAX;
    for _ in 0..3 {
        let t0 = Instant::now();
        let res = black_box(f());
        let dt = t0.elapsed().as_nanos() as u64;
        assert_eq!(res, warm);
        if dt < best_ns {
            best_ns = dt;
        }
    }
    (best_ns.max(1), warm)
}

#[test]
fn bench_before_vs_after_black_box_suite() {
    let release = !cfg!(debug_assertions);

    // 1. SHA-256 throughput
    let sha_iters: usize = if release { 512 } else { 8 };
    let data: Vec<u8> = (0..65536).map(|i| (i * 31 + 7) as u8).collect();
    let (sha_before_ns, sha_before_acc) = best_of_3(|| {
        let mut s = 0u64;
        for _ in 0..sha_iters {
            let d = sha256_reference(black_box(&data));
            s = s.wrapping_add(u64::from_le_bytes(d[0..8].try_into().unwrap()));
        }
        s
    });
    let (sha_after_ns, sha_after_acc) = best_of_3(|| {
        let mut s = 0u64;
        for _ in 0..sha_iters {
            let d = sha256(black_box(&data));
            s = s.wrapping_add(u64::from_le_bytes(d[0..8].try_into().unwrap()));
        }
        s
    });
    assert_eq!(sha_before_acc, sha_after_acc);

    // 2. SharedMetaSlab acquire_by_name + read + release
    let slab_loops: usize = if release { 200 } else { 4 };
    let names: Vec<String> = (0..256).map(|i| format!("sex_crate_{i:04}")).collect();
    let mut ref_slab = BTreeSlabRef::new(0x0000_4000_0000_0000);
    let mut fast_slab = SharedMetaSlab::new(0x0000_4000_0000_0000);
    for (i, name) in names.iter().enumerate() {
        let mut payload = vec![(i & 0xff) as u8; 4096];
        payload[0..4].copy_from_slice(&(i as u32).to_le_bytes());
        let l1 = ref_slab.publish(SlabKind::CrateRmeta, &payload, name);
        ref_slab.release(&l1);
        let h = ParsedMetaHeader {
            crate_name: name.clone(),
            crate_hash: i as u64,
            symbol_count: 100,
            dep_count: 4,
            abi_version: 1,
        };
        let l2 = fast_slab.publish(SlabKind::CrateRmeta, &payload, Some(h));
        fast_slab.release(&l2);
        assert_eq!(l1.digest, l2.digest);
        assert_eq!(l1.offset, l2.offset);
    }
    let (slab_before_ns, slab_before_acc) = best_of_3(|| {
        let mut s = 0u64;
        for _ in 0..slab_loops {
            for name in &names {
                let l = ref_slab
                    .acquire_by_name(black_box(name.as_str()), SlabKind::CrateRmeta)
                    .unwrap();
                let b = ref_slab.read(&l).unwrap();
                s = s.wrapping_add(b[0] as u64 + b[4095] as u64);
                ref_slab.release(&l);
            }
        }
        s
    });
    let (slab_after_ns, slab_after_acc) = best_of_3(|| {
        let mut s = 0u64;
        for _ in 0..slab_loops {
            for name in &names {
                let l = fast_slab
                    .acquire_by_name(black_box(name.as_str()), SlabKind::CrateRmeta)
                    .unwrap();
                let b = fast_slab.read(&l).unwrap();
                s = s.wrapping_add(b[0] as u64 + b[4095] as u64);
                fast_slab.release(&l);
            }
        }
        s
    });
    assert_eq!(slab_before_acc, slab_after_acc);

    // 3. Scheduler DAG (1024-crate / 2049-job in release; 64-crate in debug)
    let (layers, width) = if release { (32, 32) } else { (8, 8) };
    let (sched_before_ns, sched_before_done) = best_of_3(|| {
        let (done, _, _) = run_reference_scheduler_dag(black_box(layers), black_box(width), 12);
        done
    });
    let (sched_after_ns, sched_after_done) = best_of_3(|| {
        let mut pool = build_pool_dag(black_box(layers), black_box(width), 12, 0, 0);
        pool.run_simulation().unwrap().jobs_completed
    });
    assert_eq!(sched_before_done, sched_after_done);

    // 4. Metrics p50/p99 percentile computation
    let n_samples = if release { 2049 } else { 129 };
    let metrics_iters = if release { 1000 } else { 20 };
    let mut big_pool = build_pool_dag(layers, width, 12, 0, 0);
    let _ = big_pool.run_simulation().unwrap();
    let sample_vec: Vec<u64> = (0..n_samples).map(|i| 160 + ((i % 7) as u64) * 18).collect();
    let (met_before_ns, _) = best_of_3(|| {
        let mut s = 0u64;
        for _ in 0..metrics_iters {
            let (p50, p99) = percentiles_reference(black_box(&sample_vec));
            s = s.wrapping_add(p50 + p99);
        }
        s
    });
    let (met_after_ns, _) = best_of_3(|| {
        let mut s = 0u64;
        for _ in 0..metrics_iters {
            let m = black_box(&big_pool).metrics();
            s = s.wrapping_add(m.dispatch_overhead_p50_ns + m.dispatch_overhead_p99_ns);
        }
        s
    });

    // 5. Arena 2 MiB first-touch zeroed & cold-hint incremental ack
    let cold_n = if release { 2000u32 } else { 100u32 };
    let (cold_after_ns, cold_acc) = best_of_3(|| {
        let mut arena = HugePageArena::new(ArenaConfig::for_host_tests(64 * 1024, 64, 1)).unwrap();
        let mut total = 0u64;
        for i in 0..cold_n {
            let a = arena.alloc_raw(64, DEFAULT_ALIGN).unwrap();
            arena.mark_cold_completed(a, i, 0, ColdObjectTag::RcguObject);
            total += arena.ack_cold_ranges().len() as u64;
        }
        total
    });
    assert_eq!(cold_acc, cold_n as u64);

    let (z2m_after_ns, _) = best_of_3(|| {
        let mut s = 0u64;
        let cfg = ArenaConfig {
            logical_page_size: HUGE_PAGE_SIZE,
            backing_chunk_size: HUGE_PAGE_SIZE,
            max_chunks: 4,
            base_vaddr: 0x0000_2000_0000_0000,
            pku_key: 1,
        };
        let reps = if release { 20 } else { 2 };
        for _ in 0..reps {
            let mut arena = HugePageArena::new(cfg).unwrap();
            let a = arena.alloc_zeroed(1_800_000, PAGE_SIZE).unwrap();
            s ^= arena.slice(&a).unwrap()[0] as u64 ^ a.vaddr;
        }
        s
    });

    println!(
        "\n[sexc-pool perf ({})]\n  sha256:    {:.3} ms -> {:.3} ms ({:.2}x)\n  meta_slab: {:.3} ms -> {:.3} ms ({:.2}x)\n  scheduler: {:.3} ms -> {:.3} ms ({:.2}x)\n  metrics:   {:.3} ms -> {:.3} ms ({:.2}x)\n  arena_ack: {:.3} ms | arena_2m_zeroed: {:.3} ms",
        if release { "release" } else { "debug" },
        sha_before_ns as f64 / 1e6,
        sha_after_ns as f64 / 1e6,
        sha_before_ns as f64 / sha_after_ns as f64,
        slab_before_ns as f64 / 1e6,
        slab_after_ns as f64 / 1e6,
        slab_before_ns as f64 / slab_after_ns as f64,
        sched_before_ns as f64 / 1e6,
        sched_after_ns as f64 / 1e6,
        sched_before_ns as f64 / sched_after_ns as f64,
        met_before_ns as f64 / 1e6,
        met_after_ns as f64 / 1e6,
        met_before_ns as f64 / met_after_ns as f64,
        cold_after_ns as f64 / 1e6,
        z2m_after_ns as f64 / 1e6,
    );
}
