// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Integration tests for `sex-cuda`: full CUDA context lifecycle, 8 GiB GDDR6
//! VRAM management, overlapping async `AMPERE_DMA_COPY_B` (`0xC7B5`) + compute
//! `AMPERE_COMPUTE_B` (`0xC7C0`), 1,000-dispatch zero-syscall `UserdRing`
//! batching, 2 MiB GDDR6 KV-cache & LLM weight slab pool with GPUDirect Storage
//! `dma_lend` descriptors, and leak-free context teardown reclamation.

use sex_cuda::{
    CopyKind, CuDeviceAttribute, CuError, CuStreamFlags, CudaDriver, Dim3, DmaLendAccess,
    KernelLaunchConfig, SimulatedDoorbell, TensorDType, TensorRole, TensorSlabPool,
    AMPERE_COMPUTE_B, AMPERE_DMA_COPY_B, DMA_LEND_MAX_WINDOW_BYTES, GA104_VRAM_BYTES,
    SLAB_SIZE_BYTES, TENSOR_CORE_ALIGN,
};
use sex_gpu_nv::layout::FbLayout;
use sex_gpu_nv::media_engines::{
    NV2080_ENGINE_TYPE_NVDEC0, NV2080_ENGINE_TYPE_NVENC0, NV2080_ENGINE_TYPE_OFA,
};
use sex_gpu_nv::runtime_stack::GpuRuntimeStack;
use sex_gpu_nv::tsg_preempt::{PowerState, PowerTransition, DEFAULT_IDLE_TIMEOUT_MS};
use sex_gpu_nv::vram_alloc::{PAGE_2M, PAGE_64K};

const GA104_ENGINES: &[u32] = &[
    1, // GR0
    9, // COPY0
    NV2080_ENGINE_TYPE_NVDEC0,
    NV2080_ENGINE_TYPE_NVENC0,
    NV2080_ENGINE_TYPE_OFA,
];

fn make_rtx3070_driver() -> CudaDriver {
    // Full 8 GiB RTX 3070 Laptop GPU layout with 64 MiB low display/page-table
    // reservation and GSP-RM WPR2 carveout at top of VRAM.
    let layout = FbLayout::compute(GA104_VRAM_BYTES, None, 64 << 10, 32 << 20).unwrap();
    let stack =
        GpuRuntimeStack::from_fb_layout_d3cold(&layout, 64 << 20, GA104_ENGINES, 0).unwrap();
    CudaDriver::new(stack)
}

#[test]
fn full_cuda_context_lifecycle_wakes_d3cold_and_sleeps_on_destroy() {
    let mut drv = make_rtx3070_driver();

    // Must fail before cu_init.
    assert_eq!(drv.cu_device_get(0), Err(CuError::NotInitialized));
    assert_eq!(drv.power_state(), PowerState::D3Cold);

    drv.cu_init(0).unwrap();
    let dev = drv.cu_device_get(0).unwrap();
    assert_eq!(drv.cu_device_get(1), Err(CuError::InvalidDevice(1)));

    // Verify GA104 SM 86 attributes.
    assert_eq!(
        drv.cu_device_get_attribute(CuDeviceAttribute::ComputeCapabilityMajor, dev),
        Ok(8)
    );
    assert_eq!(
        drv.cu_device_get_attribute(CuDeviceAttribute::ComputeCapabilityMinor, dev),
        Ok(6)
    );
    assert_eq!(
        drv.cu_device_get_attribute(CuDeviceAttribute::MultiprocessorCount, dev),
        Ok(46)
    );
    assert_eq!(
        drv.cu_device_get_attribute(CuDeviceAttribute::TpcCount, dev),
        Ok(20)
    );
    assert_eq!(
        drv.cu_device_get_attribute(CuDeviceAttribute::TotalMemoryBytes, dev),
        Ok(8 * 1024 * 1024 * 1024)
    );
    assert_eq!(
        drv.cu_device_get_attribute(CuDeviceAttribute::WarpSize, dev),
        Ok(32)
    );
    assert_eq!(
        drv.cu_device_get_attribute(CuDeviceAttribute::MaxThreadsPerBlock, dev),
        Ok(1024)
    );
    assert_eq!(
        drv.cu_device_get_attribute(CuDeviceAttribute::MaxSharedMemoryPerBlock, dev),
        Ok(48 * 1024)
    );

    // Creating the first CUDA context automatically wakes RTX 3070 from D3cold -> D0.
    let ctx = drv.cu_ctx_create(dev, 1001, 2_000).unwrap();
    assert_eq!(drv.ctx_power_transition(ctx), Ok(PowerTransition::WakeToD0));
    assert_eq!(drv.power_state(), PowerState::D0);

    let (c_dev, owner_pd, _tsg_id, _ch_id) = drv.ctx_info(ctx).unwrap();
    assert_eq!(c_dev, dev);
    assert_eq!(owner_pd, 1001);

    // Destroying the context closes the client session; after idle timeout, dGPU returns to D3cold.
    let summary = drv.cu_ctx_destroy(ctx, 3_000).unwrap();
    assert!(summary.close.existed);
    assert!(summary.close.ring_torn_down);
    assert_eq!(
        drv.stack_mut().tick_power(3_000 + DEFAULT_IDLE_TIMEOUT_MS - 1),
        PowerTransition::HoldD0
    );
    assert_eq!(
        drv.stack_mut().tick_power(3_000 + DEFAULT_IDLE_TIMEOUT_MS),
        PowerTransition::EnterD3Cold
    );
    assert_eq!(drv.power_state(), PowerState::D3Cold);
}

#[test]
fn eight_gib_vram_alloc_free_alignment_and_64bit_addressing() {
    let mut drv = make_rtx3070_driver();
    drv.cu_init(0).unwrap();
    let dev = drv.cu_device_get(0).unwrap();
    let ctx = drv.cu_ctx_create(dev, 2001, 100).unwrap();

    let info0 = drv.cu_mem_get_info(ctx).unwrap();
    assert!(info0.total_bytes > 7 * (1u64 << 30));
    assert_eq!(info0.free_bytes, info0.total_bytes);
    assert_eq!(info0.context_allocated_bytes, 0);

    // Small allocation (< 2 MiB) receives 64 KiB alignment.
    let small = drv.cu_mem_alloc(ctx, 128 * 1024).unwrap();
    assert_eq!(small.as_u64() % PAGE_64K, 0);

    // Large allocations (>= 2 MiB) receive 2 MiB alignment and span > 4 GiB boundary.
    let buf_a = drv.cu_mem_alloc(ctx, 3 << 30).unwrap();
    let buf_b = drv.cu_mem_alloc(ctx, 3 << 30).unwrap();
    assert_eq!(buf_a.as_u64() % PAGE_2M, 0);
    assert_eq!(buf_b.as_u64() % PAGE_2M, 0);
    assert!(buf_b.as_u64() + (3 << 30) > (1u64 << 32));

    let info1 = drv.cu_mem_get_info(ctx).unwrap();
    assert_eq!(info1.context_allocated_bytes, (6 << 30) + (128 * 1024));
    assert_eq!(info1.free_bytes + info1.context_allocated_bytes, info1.total_bytes);

    // Requesting another 3 GiB must fail cleanly with OutOfMemory.
    assert!(matches!(
        drv.cu_mem_alloc(ctx, 3 << 30),
        Err(CuError::OutOfMemory { .. })
    ));

    // Freeing all allocations restores 100% contiguous free VRAM.
    assert_eq!(drv.cu_mem_free(ctx, small), Ok(128 * 1024));
    assert_eq!(drv.cu_mem_free(ctx, buf_a), Ok(3 << 30));
    assert_eq!(drv.cu_mem_free(ctx, buf_b), Ok(3 << 30));

    // Double-free is rejected.
    assert_eq!(
        drv.cu_mem_free(ctx, buf_b),
        Err(CuError::InvalidPointer(buf_b.as_u64()))
    );

    let info2 = drv.cu_mem_get_info(ctx).unwrap();
    assert_eq!(info2.free_bytes, info0.total_bytes);
    assert_eq!(info2.largest_free_block, info0.total_bytes);
    assert_eq!(info2.context_allocated_bytes, 0);
}

#[test]
fn async_htod_dtoh_dtod_copy_overlaps_with_compute_on_separate_streams() {
    let mut drv = make_rtx3070_driver();
    drv.cu_init(0).unwrap();
    let dev = drv.cu_device_get(0).unwrap();
    let ctx = drv.cu_ctx_create(dev, 3001, 500).unwrap();

    // Two independent zero-syscall streams: one for Compute (0xC7C0), one for Async Copy (0xC7B5).
    let compute_stream = drv.cu_stream_create(ctx, CuStreamFlags::NonBlocking).unwrap();
    let copy_stream = drv.cu_stream_create(ctx, CuStreamFlags::NonBlocking).unwrap();

    let cs_stats = drv.stream_stats(compute_stream).unwrap();
    let cp_stats = drv.stream_stats(copy_stream).unwrap();
    assert_ne!(cs_stats.channel_id, cp_stats.channel_id);
    assert_ne!(cs_stats.doorbell_token, cp_stats.doorbell_token);

    let dev_a = drv.cu_mem_alloc(ctx, 4 << 20).unwrap();
    let dev_b = drv.cu_mem_alloc(ctx, 4 << 20).unwrap();
    let host_src_va: u64 = 0x0000_0020_0000_0000;
    let host_dst_va: u64 = 0x0000_0020_0100_0000;

    // Non-auto-draining doorbells model real hardware where compute and copy are in flight simultaneously!
    let mut compute_db = SimulatedDoorbell::new(false);
    let mut copy_db = SimulatedDoorbell::new(false);

    // 1. Launch compute kernel on compute_stream (remains in flight).
    let launch_cfg = KernelLaunchConfig::new(0x0000_0010_0000, Dim3::new(46, 4, 1), Dim3::linear(256), 32 * 1024);
    let k_sub = drv.cu_launch_kernel(compute_stream, &launch_cfg, &mut compute_db).unwrap();
    let k_words = drv.read_stream_pushbuf(compute_stream, k_sub.gp_entry).unwrap();
    assert!(k_words.contains(&AMPERE_COMPUTE_B));

    // 2. While compute is STILL in flight, enqueue H2D, D2D, and D2H async copies on copy_stream!
    let htod = drv
        .cu_memcpy_htod_async(copy_stream, dev_a, host_src_va, 2 << 20, &mut copy_db)
        .unwrap();
    assert_eq!(htod.descriptor.kind, CopyKind::HostToDevice);
    assert_eq!(htod.descriptor.bytes, 2 << 20);
    let htod_words = drv.read_stream_pushbuf(copy_stream, htod.gp_entry).unwrap();
    assert!(htod_words.contains(&AMPERE_DMA_COPY_B));

    let dtod = drv
        .cu_memcpy_dtod_async(copy_stream, dev_b, dev_a, 2 << 20, &mut copy_db)
        .unwrap();
    assert_eq!(dtod.descriptor.kind, CopyKind::DeviceToDevice);

    let dtoh = drv
        .cu_memcpy_dtoh_async(copy_stream, host_dst_va, dev_b, 2 << 20, &mut copy_db)
        .unwrap();
    assert_eq!(dtoh.descriptor.kind, CopyKind::DeviceToHost);

    // Both streams simultaneously have work in flight with zero serialization and 0 syscalls!
    let sync_comp_mid = drv.cu_stream_synchronize(compute_stream, &mut compute_db).unwrap();
    let sync_copy_mid = drv.cu_stream_synchronize(copy_stream, &mut copy_db).unwrap();
    assert!(!sync_comp_mid.synchronized);
    assert_eq!(sync_comp_mid.in_flight, 1);
    assert_eq!(sync_comp_mid.syscalls_issued, 0);
    assert!(!sync_copy_mid.synchronized);
    assert_eq!(sync_copy_mid.in_flight, 3);
    assert_eq!(sync_copy_mid.syscalls_issued, 0);

    // Copy engine finishes first while compute is still running.
    copy_db.drain_all();
    let sync_copy_done = drv.cu_stream_synchronize(copy_stream, &mut copy_db).unwrap();
    assert!(sync_copy_done.synchronized);
    assert_eq!(sync_copy_done.in_flight, 0);
    assert!(!drv.cu_stream_synchronize(compute_stream, &mut compute_db).unwrap().synchronized);

    // Now compute finishes.
    compute_db.drain_all();
    let sync_comp_done = drv.cu_stream_synchronize(compute_stream, &mut compute_db).unwrap();
    assert!(sync_comp_done.synchronized);
    assert_eq!(sync_comp_done.in_flight, 0);

    // Reject overlapping D2D range.
    assert!(matches!(
        drv.cu_memcpy_dtod_async(copy_stream, dev_a, dev_a, 64 * 1024, &mut copy_db),
        Err(CuError::InvalidValue(_))
    ));
}

#[test]
fn zero_syscall_userd_ring_batches_1000_micro_dispatches() {
    let mut drv = make_rtx3070_driver();
    drv.cu_init(0).unwrap();
    let dev = drv.cu_device_get(0).unwrap();
    let ctx = drv.cu_ctx_create(dev, 4001, 1_000).unwrap();

    // 256-entry ring forces multiple wrap-arounds across 1,000 micro-dispatches!
    let stream = drv
        .cu_stream_create_with_capacity(ctx, CuStreamFlags::NonBlocking, 256)
        .unwrap();
    let mut db = SimulatedDoorbell::new(false);

    // Submit 1,000 micro-dispatches in 10 batches of 100 (each batch = 1 doorbell ring, 0 syscalls).
    let mut total_dispatched = 0u64;
    for batch_idx in 0u64..10 {
        let mut batch = Vec::with_capacity(100);
        for i in 0u64..100 {
            let qmd_va = 0x0010_0000 + ((batch_idx * 100 + i) * 256);
            batch.push(KernelLaunchConfig::new(
                qmd_va,
                Dim3::linear(46),
                Dim3::linear(128),
                16 * 1024,
            ));
        }

        let (commit, entries) = drv.cu_launch_kernel_batch(stream, &batch, &mut db).unwrap();
        assert_eq!(commit.count, 100);
        assert_eq!(entries.len(), 100);
        total_dispatched += entries.len() as u64;

        // Simulate hardware PBDMA draining each batch as it runs so subsequent batches wrap cleanly.
        db.drain_all();
    }

    let sync = drv.cu_stream_synchronize(stream, &mut db).unwrap();
    assert!(sync.synchronized);
    assert_eq!(sync.in_flight, 0);
    assert_eq!(sync.syscalls_issued, 0);

    let stats = drv.stream_stats(stream).unwrap();
    assert_eq!(total_dispatched, 1_000);
    assert_eq!(stats.submitted_dispatches, 1_000);
    assert_eq!(stats.doorbell_rings, 10);
    assert_eq!(db.doorbell_rings(), 10);
    assert_eq!(stats.syscalls_issued, 0);
}

#[test]
fn kv_cache_and_llm_weights_tensor_slab_pool_with_gpudirect_dma_lend() {
    let mut drv = make_rtx3070_driver();
    drv.cu_init(0).unwrap();
    let dev = drv.cu_device_get(0).unwrap();
    let ctx = drv.cu_ctx_create(dev, 5001, 2_000).unwrap();

    let mut pool = TensorSlabPool::new();

    // 1. Allocate 8 KV-cache blocks (FP16, 128 KiB each = 1 MiB total) -> all pack into ONE 2 MiB slab.
    let mut kv_handles = Vec::new();
    for _ in 0..8 {
        let kv = pool
            .alloc_tensor(&mut drv, ctx, 64 * 1024, TensorDType::Fp16, TensorRole::KvCache)
            .unwrap();
        assert_eq!(kv.gpu_ptr.as_u64() % TENSOR_CORE_ALIGN, 0);
        assert_eq!(kv.allocated_bytes, 128 * 1024);
        kv_handles.push(kv);
    }
    let st1 = pool.stats();
    assert_eq!(st1.slab_count, 1);
    assert_eq!(st1.total_slab_bytes, SLAB_SIZE_BYTES);
    assert_eq!(st1.allocated_bytes, 1 << 20);
    assert_eq!(st1.active_tensors, 8);

    // 2. Free alternating KV-cache blocks (0, 2, 4, 6) and then free 1 & 3 to force neighbor coalescing,
    //    then allocate a 512 KiB BF16 KV-cache block into the coalesced hole -> still ONE 2 MiB slab!
    pool.free_tensor(kv_handles[0].handle).unwrap();
    pool.free_tensor(kv_handles[2].handle).unwrap();
    pool.free_tensor(kv_handles[1].handle).unwrap(); // coalesces 0+1+2 into 384 KiB
    pool.free_tensor(kv_handles[3].handle).unwrap(); // coalesces 0+1+2+3 into 512 KiB
    let merged_kv = pool
        .alloc_tensor(&mut drv, ctx, 256 * 1024, TensorDType::Bf16, TensorRole::KvCache)
        .unwrap();
    assert_eq!(merged_kv.gpu_ptr, kv_handles[0].gpu_ptr); // Reused exact coalesced base with 0 fragmentation!
    assert_eq!(pool.stats().slab_count, 1);

    // 3. Allocate a large 300 MiB Q4_K LLM weight tensor -> dedicated 2 MiB-aligned GDDR6 slab
    //    and generate a GPUDirect Storage `dma_lend` streaming plan (128 MiB + 128 MiB + 44 MiB, 0 CPU copies).
    let q4k_bytes = 300 * 1024 * 1024;
    let weights = pool
        .alloc_bytes(&mut drv, ctx, q4k_bytes, TensorDType::Q4K, TensorRole::ModelWeights)
        .unwrap();
    assert_eq!(weights.gpu_ptr.as_u64() % TENSOR_CORE_ALIGN, 0);
    assert_eq!(weights.gpu_ptr.as_u64() % PAGE_2M, 0);

    // Single descriptor rejects > 128 MiB; streaming plan partitions cleanly into 3 IOMMU windows.
    assert!(pool
        .build_gpudirect_load_descriptor(weights.handle, 0x1000, 4096, 0)
        .is_err());

    let plan = pool
        .build_gpudirect_load_plan(weights.handle, 0x1000, 4096, 0)
        .unwrap();
    assert_eq!(plan.len(), 3);
    assert_eq!(plan[0].transfer_bytes, DMA_LEND_MAX_WINDOW_BYTES);
    assert_eq!(plan[1].transfer_bytes, DMA_LEND_MAX_WINDOW_BYTES);
    assert_eq!(plan[2].transfer_bytes, 44 * 1024 * 1024);

    let mut total_planned = 0u64;
    for (idx, desc) in plan.iter().enumerate() {
        assert_eq!(desc.cpu_copies, 0);
        assert_eq!(desc.dma_lend_access, DmaLendAccess::DeviceWrite);
        assert_eq!(desc.vram_dst_addr, weights.gpu_ptr.as_u64() + total_planned);
        assert_eq!(desc.file_byte_offset, total_planned);
        if idx > 0 {
            assert_eq!(
                desc.nvme_lba,
                plan[idx - 1].nvme_lba + plan[idx - 1].nvme_block_count as u64
            );
        }
        total_planned += desc.transfer_bytes;
    }
    assert_eq!(total_planned, q4k_bytes);

    // Sub-allocated tensor pointers also work directly with async CUDA copy!
    let copy_stream = drv.cu_stream_create(ctx, CuStreamFlags::NonBlocking).unwrap();
    let mut db = SimulatedDoorbell::new(true);
    let copy_sub = drv
        .cu_memcpy_htod_async(copy_stream, merged_kv.gpu_ptr, 0x0000_0030_0000_0000, 512 * 1024, &mut db)
        .unwrap();
    assert_eq!(copy_sub.descriptor.dst_va, merged_kv.gpu_ptr.as_u64());

    // Free weights and reclaim its empty 300 MiB slab back to VramAllocator.
    pool.free_tensor(weights.handle).unwrap();
    let reclaimed = pool.reclaim_empty_slabs(&mut drv, ctx).unwrap();
    assert_eq!(reclaimed, 1);
    assert_eq!(pool.stats().slab_count, 1);
}

#[test]
fn context_teardown_reclaims_all_vram_and_streams_without_touching_peer_context() {
    let mut drv = make_rtx3070_driver();
    drv.cu_init(0).unwrap();
    let dev = drv.cu_device_get(0).unwrap();

    let ctx_a = drv.cu_ctx_create(dev, 6001, 100).unwrap();
    let ctx_b = drv.cu_ctx_create(dev, 6002, 200).unwrap();

    // Context A allocates 1.5 GiB across raw allocations + tensor slabs + 3 streams, and never manually frees them.
    let _a1 = drv.cu_mem_alloc(ctx_a, 1 << 30).unwrap();
    let _a2 = drv.cu_mem_alloc(ctx_a, 512 << 20).unwrap();
    let s_a1 = drv.cu_stream_create(ctx_a, CuStreamFlags::Default).unwrap();
    let _s_a2 = drv.cu_stream_create(ctx_a, CuStreamFlags::NonBlocking).unwrap();
    let _s_a3 = drv.cu_stream_create(ctx_a, CuStreamFlags::NonBlocking).unwrap();

    // Context B allocates 256 MiB and 1 stream.
    let b1 = drv.cu_mem_alloc(ctx_b, 256 << 20).unwrap();
    let s_b1 = drv.cu_stream_create(ctx_b, CuStreamFlags::NonBlocking).unwrap();

    // Destroy Context A -> must reclaim 100% of Context A's 1.5 GiB VRAM and all 3 streams.
    let destroy_a = drv.cu_ctx_destroy(ctx_a, 300).unwrap();
    assert_eq!(destroy_a.destroyed_streams, 3);
    assert_eq!(destroy_a.close.reclaimed_vram.freed_bytes, (1 << 30) + (512 << 20));
    assert_eq!(drv.stack().vram().owner_allocated_bytes(6001), 0);

    // Context A's stream handle is now invalid.
    assert_eq!(drv.stream_stats(s_a1), Err(CuError::InvalidStream(s_a1)));

    // Context B's 256 MiB VRAM and stream remain completely intact!
    let info_b = drv.cu_mem_get_info(ctx_b).unwrap();
    assert_eq!(info_b.context_allocated_bytes, 256 << 20);
    assert!(drv.stream_stats(s_b1).is_ok());

    // Destroy Context B -> 100% of device VRAM is free and coalesced into a single extent!
    let destroy_b = drv.cu_ctx_destroy(ctx_b, 400).unwrap();
    assert_eq!(destroy_b.destroyed_streams, 1);
    assert_eq!(destroy_b.close.reclaimed_vram.freed_bytes, 256 << 20);
    assert_eq!(drv.stack().vram_stats().allocated_bytes, 0);
    assert_eq!(drv.stack().vram().free_extent_count(), 1);
    let _ = b1;
}
