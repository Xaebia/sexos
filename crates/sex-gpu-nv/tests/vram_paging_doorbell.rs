// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Integration tests for 48-bit Per-Client GPU VAS (`ClientVas48`), dynamic
//! 8 GiB GDDR6 VRAM oversubscription & LRU eviction (`VramPager`), and
//! zero-syscall `USERD` doorbell submission + MSI `0x54` wakeup
//! (`DirectDoorbellChannel`).

use core::cell::Cell;

use sex_gpu_nv::msi_doorbell::{
    DirectDoorbellChannel, DoorbellCapability, MsiCompletionBackend, WaitOutcome,
    MSI_COMPLETION_VECTOR,
};
use sex_gpu_nv::userd_ring::DoorbellTransport;
use sex_gpu_nv::vram_alloc::{VramAllocator, PAGE_2M, PAGE_64K, RTX_3070_VRAM_BYTES};
use sex_gpu_nv::vram_paging::{
    ClientVas48, DmaTransferKind, ResidencyState, VasMapFlags, VramPager, AMPERE_DMA_COPY_B,
    CLIENT_VAS48_BASE, CLIENT_VAS48_LIMIT,
};

struct SimDoorbellTransport {
    gp_get: u32,
    gp_put: u32,
    last_token: u32,
    writes: u64,
}

impl SimDoorbellTransport {
    fn new() -> Self {
        Self {
            gp_get: 0,
            gp_put: 0,
            last_token: 0,
            writes: 0,
        }
    }
}

impl DoorbellTransport for SimDoorbellTransport {
    fn read_gp_get(&self) -> u32 {
        self.gp_get
    }

    fn write_gp_put(&mut self, put: u32) {
        self.gp_put = put;
    }

    fn ring_doorbell(&mut self, token: u32) {
        self.last_token = token;
        self.writes += 1;
        // Hardware PBDMA immediately consumes the published entry.
        self.gp_get = self.gp_put;
    }
}

struct HybridMsiBackend {
    fence: Cell<u64>,
    clock_ns: Cell<u64>,
    /// Every Nth submission completes via MSI 0x54 IRQ; others complete inline in spin.
    msi_every: u64,
    current_submit: Cell<u64>,
    spin_reads_this_wait: Cell<u32>,
    msi_vectors_seen: Vec<u8>,
}

impl HybridMsiBackend {
    fn new(msi_every: u64) -> Self {
        Self {
            fence: Cell::new(0),
            clock_ns: Cell::new(10_000),
            msi_every,
            current_submit: Cell::new(0),
            spin_reads_this_wait: Cell::new(0),
            msi_vectors_seen: Vec::new(),
        }
    }

    fn begin_submit(&self, fence: u64) {
        self.current_submit.set(fence);
        self.spin_reads_this_wait.set(0);
    }
}

impl MsiCompletionBackend for HybridMsiBackend {
    fn read_fence(&self) -> u64 {
        let target = self.current_submit.get();
        let reads = self.spin_reads_this_wait.get();
        self.spin_reads_this_wait.set(reads + 1);
        self.clock_ns.set(self.clock_ns.get() + 25); // 25 ns coherent poll

        // Non-MSI submissions complete inline on the 2nd spin read (~50 ns).
        if target > 0 && target % self.msi_every != 0 && reads >= 1 {
            self.fence.set(target);
        }
        self.fence.get()
    }

    fn wait_for_msi(
        &mut self,
        vector: u8,
        target_fence: u64,
        _timeout_us: u32,
    ) -> Result<bool, sex_gpu_nv::msi_doorbell::DoorbellError> {
        self.msi_vectors_seen.push(vector);
        self.clock_ns.set(self.clock_ns.get() + 900); // 0.9 µs MSI 0x54 wakeup
        self.fence.set(target_fence);
        Ok(true)
    }

    fn now_ns(&self) -> u64 {
        self.clock_ns.get()
    }
}

/// Proves 10 GiB oversubscription across 8 GiB RTX 3070 GDDR6 VRAM with:
/// - pinned scanout framebuffer protection,
/// - strict LRU eviction emitting `AMPERE_DMA_COPY_B` (`0xC7B5`) `EvictToSysmem`,
/// - on-demand `PromoteToVram` migration,
/// - per-client 48-bit GPU VAS (`ClientVas48`) mapping/lookup/coalescing, and
/// - leak-free per-client teardown.
#[test]
fn oversubscribe_10gib_across_8gib_gddr6_with_lru_eviction_promotion_and_pinned_scanout() {
    let gib = 1024 * 1024 * 1024u64;
    let vram = VramAllocator::new(0, RTX_3070_VRAM_BYTES).unwrap();
    let mut pager = VramPager::new(vram);

    let mut compositor_vas = ClientVas48::new(1);
    let mut llm_vas = ClientVas48::new(2);

    // 1. Compositor allocates a pinned 512 MiB display scanout framebuffer (oldest LRU).
    let scanout_size = 512 * 1024 * 1024u64;
    let scanout = pager.alloc_buffer(scanout_size, PAGE_2M, 1, true).unwrap();
    let scanout_va = compositor_vas
        .map(scanout_size, PAGE_2M, scanout.buffer_id, VasMapFlags::READ_WRITE)
        .unwrap();
    assert_eq!(scanout_va.gpu_va % PAGE_2M, 0);
    assert!(scanout_va.gpu_va >= CLIENT_VAS48_BASE && scanout_va.end() <= CLIENT_VAS48_LIMIT);
    assert_eq!(
        compositor_vas.lookup(scanout_va.gpu_va + 0x1000),
        Some(scanout_va)
    );

    // 2. LLM client allocates 10 GiB (20 x 512 MiB weight/KV shards) across the 8 GiB GPU.
    //    Together with the 512 MiB pinned scanout, total working set is 10.5 GiB > 8 GiB!
    let shard_size = 512 * 1024 * 1024u64;
    let mut shard_ids = Vec::new();
    let mut shard_vas = Vec::new();
    for i in 0..20usize {
        let align = if i % 2 == 0 { PAGE_2M } else { PAGE_64K };
        let res = pager.alloc_buffer(shard_size, align, 2, false).unwrap();
        let mapping = llm_vas
            .map(shard_size, align, res.buffer_id, VasMapFlags::READ_WRITE)
            .unwrap();
        assert_eq!(mapping.gpu_va % align, 0);
        shard_ids.push(res.buffer_id);
        shard_vas.push(mapping.gpu_va);

        // Every emitted eviction must use AMPERE_DMA_COPY_B (0xC7B5) and never evict scanout!
        for desc in &res.dma_transfers {
            assert_eq!(desc.engine_class, AMPERE_DMA_COPY_B);
            assert_eq!(desc.kind, DmaTransferKind::EvictToSysmem);
            assert_ne!(desc.buffer_id, scanout.buffer_id);
            assert!(desc.encode_c7b5_methods().is_some());
        }
    }

    // Verify pinned scanout stayed resident at its exact original GDDR6 physical address.
    assert_eq!(
        pager.buffer_info(scanout.buffer_id).unwrap().state,
        ResidencyState::Resident {
            vram_addr: scanout.vram_addr
        }
    );

    // 8 GiB VRAM holds 1 pinned scanout (0.5 GiB) + 15 resident shards (7.5 GiB);
    // the 5 coldest shards (indices 0..5) were evicted to sysmem (2.5 GiB).
    let stats = pager.stats();
    assert_eq!(stats.resident_bytes, RTX_3070_VRAM_BYTES);
    assert_eq!(stats.pinned_bytes, scanout_size);
    assert_eq!(stats.evicted_bytes, 5 * shard_size);
    assert_eq!(stats.eviction_count, 5);
    assert_eq!(stats.promotion_count, 0);

    for &cold_id in &shard_ids[0..5] {
        assert!(matches!(
            pager.buffer_info(cold_id).unwrap().state,
            ResidencyState::Evicted { .. }
        ));
    }
    for &hot_id in &shard_ids[5..20] {
        assert!(matches!(
            pager.buffer_info(hot_id).unwrap().state,
            ResidencyState::Resident { .. }
        ));
    }

    // 3. On-demand promotion of coldest shard 0 -> must evict shard 5 and promote shard 0.
    let promoted = pager.promote(shard_ids[0]).unwrap();
    assert_eq!(promoted.dma_transfers.len(), 2);
    assert_eq!(promoted.dma_transfers[0].kind, DmaTransferKind::EvictToSysmem);
    assert_eq!(promoted.dma_transfers[0].buffer_id, shard_ids[5]);
    assert_eq!(promoted.dma_transfers[1].kind, DmaTransferKind::PromoteToVram);
    assert_eq!(promoted.dma_transfers[1].buffer_id, shard_ids[0]);
    assert_eq!(promoted.dma_transfers[1].dst_addr, promoted.vram_addr);
    assert!(promoted.dma_transfers[1].encode_c7b5_methods().is_some());

    let stats_after = pager.stats();
    assert_eq!(stats_after.resident_bytes, 8 * gib);
    assert_eq!(stats_after.evicted_bytes, 5 * shard_size);
    assert_eq!(stats_after.eviction_count, 6);
    assert_eq!(stats_after.promotion_count, 1);

    // Drain queued DMA descriptors and verify chronological fence monotonicity.
    let drained = pager.drain_dma_transfers();
    assert_eq!(drained.len(), 7); // 5 initial evictions + 1 eviction + 1 promotion
    for pair in drained.windows(2) {
        assert!(pair[0].fence_value < pair[1].fence_value);
    }

    // 4. Unmap all LLM virtual ranges and verify full VAS coalescing + VRAM teardown.
    for va in shard_vas {
        llm_vas.unmap(va).unwrap();
    }
    assert_eq!(llm_vas.mapped_bytes(), 0);
    assert_eq!(llm_vas.free_range_count(), 1);

    let llm_reclaim = pager.free_owner(2);
    assert_eq!(llm_reclaim.freed_buffers, 20);
    assert_eq!(llm_reclaim.freed_resident_bytes, 15 * shard_size);
    assert_eq!(llm_reclaim.freed_evicted_bytes, 5 * shard_size);

    let comp_reclaim = pager.free_owner(1);
    assert_eq!(comp_reclaim.freed_buffers, 1);
    assert_eq!(pager.stats().resident_bytes, 0);
    assert_eq!(pager.stats().evicted_bytes, 0);
    assert_eq!(pager.stats().pinned_bytes, 0);
    assert_eq!(pager.vram().stats().free_bytes, RTX_3070_VRAM_BYTES);
    assert_eq!(pager.vram().free_extent_count(), 1);
}

/// Proves 10,000 zero-syscall `USERD` doorbell submissions with GPFIFO ring
/// wrap-around, inline spin fast-path completions, and MSI `0x54` IRQ wakeups.
#[test]
fn ten_thousand_zero_syscall_doorbell_submits_with_msi_0x54_wakeup() {
    let cap = DoorbellCapability::new(99, 3, 0x0099_0003, 0x8000_0000, 0x8001_0000, 256);
    let mut channel = DirectDoorbellChannel::new(cap).unwrap().with_spin_budget(8);
    let mut transport = SimDoorbellTransport::new();
    let mut backend = HybridMsiBackend::new(4); // 25% MSI 0x54 wakeups, 75% inline spin

    const TOTAL_SUBMITS: u64 = 10_000;
    let mut expected_inline = 0u64;
    let mut expected_msi = 0u64;

    for i in 1..=TOTAL_SUBMITS {
        backend.begin_submit(i);
        let push_va = CLIENT_VAS48_BASE + ((i % 256) * 4096);
        let (receipt, outcome) = channel
            .submit_and_wait(&mut transport, &mut backend, push_va, 16, i % 16 == 0, 5_000)
            .unwrap();

        assert_eq!(receipt.fence, i);
        match outcome {
            WaitOutcome::InlineSpin { observed_fence, .. } => {
                assert_eq!(observed_fence, i);
                expected_inline += 1;
            }
            WaitOutcome::MsiWakeup {
                vector,
                observed_fence,
                wakeups,
            } => {
                assert_eq!(vector, MSI_COMPLETION_VECTOR);
                assert_eq!(observed_fence, i);
                assert_eq!(wakeups, 1);
                expected_msi += 1;
            }
        }
    }

    assert_eq!(expected_msi, 2_500);
    assert_eq!(expected_inline, 7_500);
    assert_eq!(backend.msi_vectors_seen.len(), 2_500);
    assert!(backend
        .msi_vectors_seen
        .iter()
        .all(|&v| v == MSI_COMPLETION_VECTOR));

    let t = channel.telemetry();
    assert_eq!(t.submits, TOTAL_SUBMITS);
    assert_eq!(t.doorbell_writes, TOTAL_SUBMITS);
    assert_eq!(t.entries_pushed, TOTAL_SUBMITS);
    assert_eq!(t.inline_completions, 7_500);
    assert_eq!(t.irq_wakeups, 2_500);
    // Both inline spin (~50 ns) and MSI 0x54 wakeup (~1.1 µs) stay under 2 µs!
    assert!(t.max_latency_ns < 2_000);
    assert_eq!(transport.writes, TOTAL_SUBMITS);
    assert_eq!(transport.last_token, cap.doorbell_token);
}

/// Combined end-to-end flow: VRAM eviction generates a `0xC7B5` DMA pushbuffer
/// which is submitted via zero-syscall `DirectDoorbellChannel` and awaited via
/// MSI `0x54`.
#[test]
fn pager_eviction_dma_submitted_over_direct_doorbell_with_msi_0x54() {
    let mib = 1024 * 1024u64;
    let vram = VramAllocator::new(0, 32 * mib).unwrap();
    let mut pager = VramPager::new(vram);
    let mut vas = ClientVas48::new(5);

    let a = pager.alloc_buffer(16 * mib, PAGE_2M, 5, false).unwrap();
    let _b = pager.alloc_buffer(16 * mib, PAGE_2M, 5, false).unwrap();
    // Third allocation evicts `a`.
    let c = pager.alloc_buffer(16 * mib, PAGE_2M, 5, false).unwrap();
    assert_eq!(c.dma_transfers.len(), 1);
    let methods = c.dma_transfers[0].encode_c7b5_methods().unwrap();
    assert_eq!(methods[1], AMPERE_DMA_COPY_B);
    assert_eq!(c.dma_transfers[0].buffer_id, a.buffer_id);

    // Map a pushbuffer VA in the client's 48-bit VAS and submit via direct doorbell.
    let push_map = vas.map(PAGE_64K, PAGE_64K, 999, VasMapFlags::READ_ONLY).unwrap();
    let cap = DoorbellCapability::new(5, 1, 0x0005_0001, 0x9000_0000, 0x9001_0000, 32);
    let mut ch = DirectDoorbellChannel::new(cap).unwrap().with_spin_budget(2);
    let mut transport = SimDoorbellTransport::new();
    let mut backend = HybridMsiBackend::new(1); // force MSI 0x54 completion
    backend.begin_submit(1);

    let (receipt, outcome) = ch
        .submit_and_wait(
            &mut transport,
            &mut backend,
            push_map.gpu_va,
            methods.len() as u32,
            true,
            1_000,
        )
        .unwrap();

    assert_eq!(receipt.fence, 1);
    assert_eq!(
        outcome,
        WaitOutcome::MsiWakeup {
            vector: 0x54,
            observed_fence: 1,
            wakeups: 1,
        }
    );
}
