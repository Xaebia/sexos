// SPDX-License-Identifier: GPL-3.0-only
//! Host `--release` micro-benchmark for `bind_cache` (Woof-like 500-bind/frame trace)
//! and `smp_sched` (4-vCPU multi-thread placement & atomic park/wake throughput).
//!
//! Run on host with:
//! `rustc --edition=2021 -C opt-level=3 apps/crossdress-vk/tests/bench_bind_cache_smp.rs -o /tmp/mw8-c/bench_bind_cache_smp && /tmp/mw8-c/bench_bind_cache_smp`

#[allow(dead_code)]
#[path = "../src/bind_cache.rs"]
mod bind_cache;
#[allow(dead_code)]
#[path = "../src/smp_sched.rs"]
mod smp_sched;

use bind_cache::{BindCache, Decision};
use smp_sched::{PinKind, SmpConfig, SmpScheduler};
use std::time::Instant;

struct BenchMem {
    base: u64,
    bytes: Vec<u8>,
}

impl BenchMem {
    fn new(size: usize) -> Self {
        Self { base: 0x1000_0000, bytes: vec![0u8; size] }
    }

    fn write_u64s(&mut self, offset: usize, words: &[u64]) -> u64 {
        for (i, w) in words.iter().enumerate() {
            let at = offset + i * 8;
            self.bytes[at..at + 8].copy_from_slice(&w.to_le_bytes());
        }
        self.base + offset as u64
    }

    #[inline]
    fn read(&self, va: u64, out: &mut [u8]) -> bool {
        let off = va.wrapping_sub(self.base) as usize;
        if off + out.len() > self.bytes.len() {
            return false;
        }
        out.copy_from_slice(&self.bytes[off..off + out.len()]);
        true
    }
}

fn bench_woof_bind_trace() {
    const FRAMES: u64 = 2_000;
    const GROUPS_PER_FRAME: u64 = 125; // 4 binds/group = 500 binds/frame
    let mut cache = BindCache::new(true);
    let mut mem = BenchMem::new(16 * 1024);

    // Pre-populate guest slot blocks (realistic Woof/VKD3D working set per frame).
    let s_begin = mem.write_u64s(0, &[0xC1, 0]);
    let mut pipe_slots = [0u64; 8];
    let mut ib_slots = [0u64; 4];
    let mut vb_slots = [0u64; 4];
    let mut mem_slots = [0u64; 8];
    let mut off = 64usize;
    for i in 0..8 {
        pipe_slots[i] = mem.write_u64s(off, &[0xC1, 0, 0x100 + i as u64]);
        off += 32;
    }
    for i in 0..4 {
        ib_slots[i] = mem.write_u64s(off, &[0xC1, 0x200 + i as u64, 0, 0]);
        off += 40;
    }
    for i in 0..4 {
        let bva = mem.write_u64s(off, &[0x300 + i as u64]);
        let ova = mem.write_u64s(off + 16, &[0]);
        vb_slots[i] = mem.write_u64s(off + 32, &[0xC1, 0, 1, bva, ova]);
        off += 80;
    }
    for i in 0..8 {
        mem_slots[i] = mem.write_u64s(off, &[0xD1, 0x400 + i as u64, 0x9000 + i as u64, 0]);
        off += 40;
    }

    let start = Instant::now();
    let mut dispatched = 0u64;
    for _ in 0..FRAMES {
        let mut r = |va: u64, out: &mut [u8]| mem.read(va, out);
        let _ = cache.inspect_call("vkBeginCommandBuffer\0", s_begin, false, &mut r);
        for g in 0..GROUPS_PER_FRAME {
            let p_va = pipe_slots[(g / 16) as usize % 8];
            let ib_va = ib_slots[(g / 32) as usize % 4];
            let vb_va = vb_slots[(g / 32) as usize % 4];
            let m_va = mem_slots[(g as usize) % 8];
            for (name, va, batched) in [
                ("vkCmdBindPipeline\0", p_va, true),
                ("vkCmdBindIndexBuffer\0", ib_va, true),
                ("vkCmdBindVertexBuffers\0", vb_va, true),
                ("vkBindBufferMemory\0", m_va, false),
            ] {
                let mut reader = |a: u64, out: &mut [u8]| mem.read(a, out);
                match cache.inspect_call(name, va, batched, &mut reader) {
                    Decision::HitReturnZero => {}
                    Decision::Dispatch(pending) => {
                        dispatched += 1;
                        cache.commit(pending, 0, false);
                    }
                }
            }
        }
    }
    let elapsed = start.elapsed();
    let st = cache.stats();
    let total = FRAMES * GROUPS_PER_FRAME * 4;
    let ns_per_op = elapsed.as_nanos() as f64 / total as f64;
    let hit_pct = (st.hits as f64 * 100.0) / total as f64;
    assert_eq!(st.hits + st.misses, total);
    assert_eq!(dispatched, st.misses);
    println!(
        "[bench.bind_cache] frames={FRAMES} binds={total} hits={} misses={} hit_rate={hit_pct:.2}% elided_batched={} time_ms={:.2} ns_per_op={ns_per_op:.1}",
        st.hits,
        st.misses,
        st.elided_batched,
        elapsed.as_secs_f64() * 1000.0,
    );
}

fn bench_smp_4vcpu_placement() {
    const ITERS: u64 = 100_000;
    let sched = SmpScheduler::new(SmpConfig::from_kv(Some("1"), Some("4")));
    let mut id = 0u64;
    sched.provision_vcpus(|| { let v = id; id += 1; Ok(v) }).unwrap();

    let main_teb = 0x7FF7_FFFE_0000u64;
    sched.register_thread(0x104, main_teb, PinKind::MainUi).unwrap();
    let mut tebs = [0u64; 16];
    tebs[0] = main_teb;
    for i in 1..16usize {
        tebs[i] = 0x7FF6_0000_0000 + (i as u64) * 0x10000;
        let _ = sched.resolve_teb_vcpu(tebs[i], main_teb);
    }

    let start = Instant::now();
    let mut routed = 0usize;
    for i in 0..ITERS {
        let teb = tebs[(i as usize) & 15];
        let v = sched.resolve_teb_vcpu(teb, main_teb);
        if sched.try_acquire_run(v) {
            routed ^= v;
            sched.release_run(v);
        }
        if i & 31 == 0 {
            let _ = sched.park(v);
            let _ = sched.wake(v);
        }
    }
    let elapsed = start.elapsed();
    let st = sched.stats();
    let ns_per_op = elapsed.as_nanos() as f64 / ITERS as f64;
    assert_eq!(st.per_vcpu_loads, vec![4, 4, 4, 4]);
    assert_eq!(st.total_slices, ITERS);
    println!(
        "[bench.smp_sched] active_vcpus={} threads={} loads={:?} slices={} parks={} wakes={} time_ms={:.2} ns_per_op={ns_per_op:.1} sink={routed}",
        st.active_vcpus,
        st.live_threads,
        st.per_vcpu_loads,
        st.total_slices,
        st.total_parks,
        st.total_wakes,
        elapsed.as_secs_f64() * 1000.0,
    );
}

fn main() {
    bench_woof_bind_trace();
    bench_smp_4vcpu_placement();
}
