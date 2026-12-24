// SPDX-License-Identifier: GPL-3.0-only
//! Host unit tests for `bind_cache` and `smp_sched`.
//!
//! Run on host with:
//! `rustc --edition=2021 --test apps/crossdress-vk/tests/bind_cache_smp_tests.rs -o /tmp/mw8-c/bind_cache_smp_tests && /tmp/mw8-c/bind_cache_smp_tests`

#[path = "../src/bind_cache.rs"]
mod bind_cache;
#[path = "../src/smp_sched.rs"]
mod smp_sched;

use bind_cache::{
    BindCache, BindPoint, Decision, DirtyBindOp, IndexBind, PendingCommit, ResourceKind,
    VertexSlot, MAX_CMD_BUFFERS, MAX_MEM_BINDINGS,
};
use smp_sched::{
    PinKind, SchedError, SmpConfig, SmpScheduler, ThreadExecState, VcpuRunState, MAX_THREADS,
    MAX_VCPUS,
};
use std::collections::HashMap;
use std::sync::{Arc, Barrier};
use std::thread;

/// Flat fake guest memory for testing `BindCache::inspect_call`.
struct FakeGuestMem {
    base: u64,
    bytes: Vec<u8>,
}

impl FakeGuestMem {
    fn new(size: usize) -> Self {
        Self {
            base: 0x1000_0000,
            bytes: vec![0u8; size],
        }
    }

    fn write_u64s(&mut self, offset: usize, words: &[u64]) -> u64 {
        for (i, w) in words.iter().enumerate() {
            let at = offset + i * 8;
            self.bytes[at..at + 8].copy_from_slice(&w.to_le_bytes());
        }
        self.base + offset as u64
    }

    fn write_u32s(&mut self, offset: usize, words: &[u32]) -> u64 {
        for (i, w) in words.iter().enumerate() {
            let at = offset + i * 4;
            self.bytes[at..at + 4].copy_from_slice(&w.to_le_bytes());
        }
        self.base + offset as u64
    }

    fn read(&self, va: u64, out: &mut [u8]) -> bool {
        let Some(off) = va.checked_sub(self.base) else {
            return false;
        };
        let off = off as usize;
        let Some(end) = off.checked_add(out.len()) else {
            return false;
        };
        if end > self.bytes.len() {
            return false;
        }
        out.copy_from_slice(&self.bytes[off..end]);
        true
    }
}

fn call_with_outcome(
    cache: &mut BindCache,
    mem: &FakeGuestMem,
    name: &str,
    slots_va: u64,
    is_batched: bool,
    vk_result: u64,
    refused: bool,
) -> (bool, u64) {
    let mut reader = |va: u64, out: &mut [u8]| mem.read(va, out);
    match cache.inspect_call(name, slots_va, is_batched, &mut reader) {
        Decision::HitReturnZero => (true, 0),
        Decision::Dispatch(pending) => {
            cache.commit(pending, vk_result, refused);
            (false, vk_result)
        }
    }
}

fn call_with_result(
    cache: &mut BindCache,
    mem: &FakeGuestMem,
    name: &str,
    slots_va: u64,
    is_batched: bool,
    vk_result: u64,
) -> (bool, u64) {
    call_with_outcome(cache, mem, name, slots_va, is_batched, vk_result, false)
}

#[test]
fn bind_cache_env_and_stageable_parsing() {
    assert!(BindCache::from_env_val(None).is_enabled());
    assert!(BindCache::from_env_val(Some("1")).is_enabled());
    assert!(BindCache::from_env_val(Some("true")).is_enabled());
    assert!(!BindCache::from_env_val(Some("0")).is_enabled());
    assert!(!BindCache::from_env_val(Some("false")).is_enabled());
    assert!(!BindCache::from_env_val(Some("OFF")).is_enabled());
    assert!(!BindCache::from_env_val(Some(" no ")).is_enabled());
    let _ = BindCache::from_env().is_enabled();
    assert!(BindCache::is_stageable_cmd("vkCmdBindPipeline\0"));
    assert!(BindCache::is_stageable_cmd("vkCmdBindIndexBuffer\0"));
    assert!(!BindCache::is_stageable_cmd("vkCmdDraw\0"));
    assert!(!BindCache::is_stageable_cmd("vkCmdExecuteCommands\0"));
    assert_ne!(ResourceKind::Buffer, ResourceKind::Image);
}

#[test]
fn mem_bind_hit_miss_and_error_not_cached() {
    let mut cache = BindCache::new(true);
    let mut mem = FakeGuestMem::new(4096);

    let s1 = mem.write_u64s(0, &[0xD1, 0xB1, 0x5000, 256]);

    // Driver failure (-2 = VK_ERROR_OUT_OF_DEVICE_MEMORY) MUST NOT be cached.
    let (hit, r) = call_with_result(&mut cache, &mem, "vkBindBufferMemory\0", s1, false, (-2i32) as u32 as u64);
    assert!(!hit);
    assert_eq!(r as u32 as i32, -2);

    // Retry succeeds -> miss then cached.
    let (hit, r) = call_with_result(&mut cache, &mem, "vkBindBufferMemory\0", s1, false, 0);
    assert!(!hit);
    assert_eq!(r, 0);

    // Identical re-bind -> HIT (0 PDX sync-waits!).
    let (hit, r) = call_with_result(&mut cache, &mem, "vkBindBufferMemory\0", s1, false, 999);
    assert!(hit);
    assert_eq!(r, 0);

    // Different offset -> MISS.
    let s2 = mem.write_u64s(64, &[0xD1, 0xB1, 0x5000, 512]);
    let (hit, _) = call_with_result(&mut cache, &mem, "vkBindBufferMemory\0", s2, false, 0);
    assert!(!hit);

    // Image bind with same numeric handle as buffer is distinct by ResourceKind.
    let s_img = mem.write_u64s(128, &[0xD1, 0xB1, 0x5000, 512]);
    let (hit, _) = call_with_result(&mut cache, &mem, "vkBindImageMemory\0", s_img, false, 0);
    assert!(!hit);
    let (hit, _) = call_with_result(&mut cache, &mem, "vkBindImageMemory\0", s_img, false, 0);
    assert!(hit);
}

#[test]
fn mem_bind_invalidation_on_destroy_free_and_v2() {
    let mut cache = BindCache::new(true);
    let mut mem = FakeGuestMem::new(4096);

    let s_buf = mem.write_u64s(0, &[0xD1, 0xB1, 0x5000, 0]);
    let s_img = mem.write_u64s(64, &[0xD1, 0xA1, 0x5000, 4096]);
    assert!(!call_with_result(&mut cache, &mem, "vkBindBufferMemory\0", s_buf, false, 0).0);
    assert!(!call_with_result(&mut cache, &mem, "vkBindImageMemory\0", s_img, false, 0).0);
    assert!(call_with_result(&mut cache, &mem, "vkBindBufferMemory\0", s_buf, false, 0).0);
    assert!(call_with_result(&mut cache, &mem, "vkBindImageMemory\0", s_img, false, 0).0);

    // Destroy buffer -> buffer misses, image still hits!
    let s_destroy_buf = mem.write_u64s(128, &[0xD1, 0xB1, 0]);
    call_with_result(&mut cache, &mem, "vkDestroyBuffer\0", s_destroy_buf, false, 0);
    assert!(!call_with_result(&mut cache, &mem, "vkBindBufferMemory\0", s_buf, false, 0).0);
    assert!(call_with_result(&mut cache, &mem, "vkBindImageMemory\0", s_img, false, 0).0);

    // Free memory -> BOTH buffer and image bound to 0x5000 miss!
    let s_free = mem.write_u64s(192, &[0xD1, 0x5000, 0]);
    call_with_result(&mut cache, &mem, "vkFreeMemory\0", s_free, false, 0);
    assert!(!call_with_result(&mut cache, &mem, "vkBindBufferMemory\0", s_buf, false, 0).0);
    assert!(!call_with_result(&mut cache, &mem, "vkBindImageMemory\0", s_img, false, 0).0);

    // Re-cached, then vkBindBufferMemory2 conservatively invalidates memory generation.
    assert!(call_with_result(&mut cache, &mem, "vkBindBufferMemory\0", s_buf, false, 0).0);
    call_with_result(&mut cache, &mem, "vkBindBufferMemory2KHR\0", s_buf, false, 0);
    assert!(!call_with_result(&mut cache, &mem, "vkBindBufferMemory\0", s_buf, false, 0).0);
}

#[test]
fn pipeline_bind_points_and_destroy_invalidation() {
    let mut cache = BindCache::new(true);
    let mut mem = FakeGuestMem::new(4096);

    let s_gfx = mem.write_u64s(0, &[0xC1, 0, 0x101]);
    let s_cmp = mem.write_u64s(64, &[0xC1, 1, 0x202]);
    let s_rt = mem.write_u64s(128, &[0xC1, 1000165000, 0x303]);

    assert!(!call_with_result(&mut cache, &mem, "vkCmdBindPipeline\0", s_gfx, true, 0).0);
    assert!(!call_with_result(&mut cache, &mem, "vkCmdBindPipeline\0", s_cmp, true, 0).0);
    assert!(!call_with_result(&mut cache, &mem, "vkCmdBindPipeline\0", s_rt, true, 0).0);

    // All three bind points independently hit!
    assert!(call_with_result(&mut cache, &mem, "vkCmdBindPipeline\0", s_gfx, true, 0).0);
    assert!(call_with_result(&mut cache, &mem, "vkCmdBindPipeline\0", s_cmp, true, 0).0);
    assert!(call_with_result(&mut cache, &mem, "vkCmdBindPipeline\0", s_rt, true, 0).0);
    assert_eq!(cache.stats().elided_batched, 3);

    // Destroying compute pipeline invalidates ONLY compute slot.
    let s_dp = mem.write_u64s(192, &[0xD1, 0x202, 0]);
    call_with_result(&mut cache, &mem, "vkDestroyPipeline\0", s_dp, false, 0);
    assert!(call_with_result(&mut cache, &mem, "vkCmdBindPipeline\0", s_gfx, true, 0).0);
    assert!(!call_with_result(&mut cache, &mem, "vkCmdBindPipeline\0", s_cmp, true, 0).0);
    assert!(call_with_result(&mut cache, &mem, "vkCmdBindPipeline\0", s_rt, true, 0).0);
}

#[test]
fn vertex_and_index_buffer_bindings_and_destroy_invalidation() {
    let mut cache = BindCache::new(true);
    let mut mem = FakeGuestMem::new(4096);

    let bufs_va = mem.write_u64s(0, &[0xB1, 0xB2]);
    let offs_va = mem.write_u64s(64, &[0, 128]);
    let vb_slots = mem.write_u64s(128, &[0xC1, 0, 2, bufs_va, offs_va]);
    let ib_slots = mem.write_u64s(192, &[0xC1, 0xB2, 64, 1]);

    assert!(!call_with_result(&mut cache, &mem, "vkCmdBindVertexBuffers\0", vb_slots, true, 0).0);
    assert!(call_with_result(&mut cache, &mem, "vkCmdBindVertexBuffers\0", vb_slots, true, 0).0);

    // Sub-range binding of slot 1 with identical buffer/offset hits!
    let sub_buf = mem.write_u64s(256, &[0xB2]);
    let sub_off = mem.write_u64s(288, &[128]);
    let sub_slots = mem.write_u64s(320, &[0xC1, 1, 1, sub_buf, sub_off]);
    assert!(call_with_result(&mut cache, &mem, "vkCmdBindVertexBuffers\0", sub_slots, true, 0).0);

    // Changing offset in slot 1 misses!
    let sub_off2 = mem.write_u64s(384, &[256]);
    let sub_slots2 = mem.write_u64s(416, &[0xC1, 1, 1, sub_buf, sub_off2]);
    assert!(!call_with_result(&mut cache, &mem, "vkCmdBindVertexBuffers\0", sub_slots2, true, 0).0);
    // Original full bind now misses because slot 1 changed!
    assert!(!call_with_result(&mut cache, &mem, "vkCmdBindVertexBuffers\0", vb_slots, true, 0).0);

    // Index buffer bind + hit.
    assert!(!call_with_result(&mut cache, &mem, "vkCmdBindIndexBuffer\0", ib_slots, true, 0).0);
    assert!(call_with_result(&mut cache, &mem, "vkCmdBindIndexBuffer\0", ib_slots, true, 0).0);

    // Destroying 0xB2 invalidates BOTH index buffer and vertex slot 1!
    let s_db = mem.write_u64s(512, &[0xD1, 0xB2, 0]);
    call_with_result(&mut cache, &mem, "vkDestroyBuffer\0", s_db, false, 0);
    assert!(!call_with_result(&mut cache, &mem, "vkCmdBindIndexBuffer\0", ib_slots, true, 0).0);
    assert!(!call_with_result(&mut cache, &mem, "vkCmdBindVertexBuffers\0", vb_slots, true, 0).0);
}

#[test]
fn descriptor_sets_static_dynamic_layout_and_update_invalidation() {
    let mut cache = BindCache::new(true);
    let mut mem = FakeGuestMem::new(4096);

    let sets_va = mem.write_u64s(0, &[0x5E70, 0x5E71]);
    let dyn_va1 = mem.write_u32s(64, &[0, 256]);
    let dyn_va2 = mem.write_u32s(96, &[0, 512]);

    // Static descriptor set bind (dyn_count = 0).
    let s_static = mem.write_u64s(128, &[0xC1, 0, 0xAA01, 0, 2, sets_va, 0, 0]);
    assert!(!call_with_result(&mut cache, &mem, "vkCmdBindDescriptorSets\0", s_static, true, 0).0);
    assert!(call_with_result(&mut cache, &mem, "vkCmdBindDescriptorSets\0", s_static, true, 0).0);

    // Updating descriptors MUST invalidate cached descriptor sets!
    call_with_result(&mut cache, &mem, "vkUpdateDescriptorSets\0", s_static, false, 0);
    assert!(!call_with_result(&mut cache, &mem, "vkCmdBindDescriptorSets\0", s_static, true, 0).0);
    assert!(call_with_result(&mut cache, &mem, "vkCmdBindDescriptorSets\0", s_static, true, 0).0);

    // Different layout disturbs compatibility -> MISS.
    let s_layout2 = mem.write_u64s(256, &[0xC1, 0, 0xAA02, 0, 2, sets_va, 0, 0]);
    assert!(!call_with_result(&mut cache, &mem, "vkCmdBindDescriptorSets\0", s_layout2, true, 0).0);
    // Switching back to old layout MUST MISS (was cleared on incompatibility!).
    assert!(!call_with_result(&mut cache, &mem, "vkCmdBindDescriptorSets\0", s_static, true, 0).0);

    // Dynamic offsets: same sets, different offsets -> MUST MISS!
    let s_dyn1 = mem.write_u64s(384, &[0xC1, 0, 0xAA01, 0, 2, sets_va, 2, dyn_va1]);
    let s_dyn2 = mem.write_u64s(512, &[0xC1, 0, 0xAA01, 0, 2, sets_va, 2, dyn_va2]);
    assert!(!call_with_result(&mut cache, &mem, "vkCmdBindDescriptorSets\0", s_dyn1, true, 0).0);
    assert!(call_with_result(&mut cache, &mem, "vkCmdBindDescriptorSets\0", s_dyn1, true, 0).0);
    assert!(!call_with_result(&mut cache, &mem, "vkCmdBindDescriptorSets\0", s_dyn2, true, 0).0);
    assert!(call_with_result(&mut cache, &mem, "vkCmdBindDescriptorSets\0", s_dyn2, true, 0).0);

    // Destroying pipeline layout invalidates dynamic descriptor bind.
    let s_dpl = mem.write_u64s(640, &[0xD1, 0xAA01, 0]);
    call_with_result(&mut cache, &mem, "vkDestroyPipelineLayout\0", s_dpl, false, 0);
    assert!(!call_with_result(&mut cache, &mem, "vkCmdBindDescriptorSets\0", s_dyn2, true, 0).0);
}

#[test]
fn cmd_lifecycle_secondary_and_cross_instance_zero_leak() {
    let mut cache = BindCache::new(true);
    let mut mem = FakeGuestMem::new(4096);

    let s_pipe = mem.write_u64s(0, &[0xC1, 0, 0x101]);
    let s_cmd = mem.write_u64s(64, &[0xC1, 0]);
    let s_mem = mem.write_u64s(128, &[0xD1, 0xB1, 0x5000, 0]);

    assert!(!call_with_result(&mut cache, &mem, "vkCmdBindPipeline\0", s_pipe, false, 0).0);
    assert!(call_with_result(&mut cache, &mem, "vkCmdBindPipeline\0", s_pipe, false, 0).0);

    // vkBeginCommandBuffer, vkEndCommandBuffer, vkResetCommandBuffer, vkCmdExecuteCommands all invalidate.
    for lifecycle in [
        "vkBeginCommandBuffer\0",
        "vkEndCommandBuffer\0",
        "vkResetCommandBuffer\0",
        "vkCmdExecuteCommands\0",
        "vkCmdPushDescriptorSetKHR\0",
        "vkCmdBindShadersEXT\0",
    ] {
        call_with_result(&mut cache, &mem, lifecycle, s_cmd, false, 0);
        assert!(
            !call_with_result(&mut cache, &mem, "vkCmdBindPipeline\0", s_pipe, false, 0).0,
            "{lifecycle} must invalidate cmd"
        );
        assert!(call_with_result(&mut cache, &mem, "vkCmdBindPipeline\0", s_pipe, false, 0).0);
    }

    // Pool reset invalidates all cmd buffers.
    call_with_result(&mut cache, &mem, "vkResetCommandPool\0", s_cmd, false, 0);
    assert!(!call_with_result(&mut cache, &mem, "vkCmdBindPipeline\0", s_pipe, false, 0).0);

    // Bind memory + pipeline, then destroy instance -> epoch bumps and ZERO cross-instance leaks!
    assert!(!call_with_result(&mut cache, &mem, "vkBindBufferMemory\0", s_mem, false, 0).0);
    assert!(call_with_result(&mut cache, &mem, "vkBindBufferMemory\0", s_mem, false, 0).0);
    let epoch_before = cache.epoch();
    call_with_result(&mut cache, &mem, "vkDestroyInstance\0", s_cmd, false, 0);
    assert!(cache.epoch() > epoch_before);
    assert!(!call_with_result(&mut cache, &mem, "vkBindBufferMemory\0", s_mem, false, 0).0);
    assert!(!call_with_result(&mut cache, &mem, "vkCmdBindPipeline\0", s_pipe, false, 0).0);
}

#[test]
fn bounded_capacity_eviction_causes_only_safe_misses() {
    let mut cache = BindCache::new(true);
    let mut mem = FakeGuestMem::new(4096);

    // Exceed MAX_CMD_BUFFERS (128).
    for i in 1..=(MAX_CMD_BUFFERS as u64 + 64) {
        let s = mem.write_u64s(0, &[0xC000 + i, 0, 0x100 + i]);
        assert!(!call_with_result(&mut cache, &mem, "vkCmdBindPipeline\0", s, false, 0).0);
    }
    assert!(cache.stats().evictions >= 64);
    // Oldest evicted cmd buffer MUST miss (never false hit).
    let s_old = mem.write_u64s(0, &[0xC001, 0, 0x101]);
    assert!(!call_with_result(&mut cache, &mem, "vkCmdBindPipeline\0", s_old, false, 0).0);

    // Exceed MAX_MEM_BINDINGS (1024).
    let ev_before = cache.stats().evictions;
    for i in 1..=(MAX_MEM_BINDINGS as u64 + 128) {
        let s = mem.write_u64s(64, &[0xD1, 0xB000 + i, 0x9000 + i, 0]);
        assert!(!call_with_result(&mut cache, &mem, "vkBindBufferMemory\0", s, false, 0).0);
    }
    assert!(cache.stats().evictions >= ev_before + 128);
}

#[test]
fn dirty_batch_coalescing_and_cancel_back_to_committed() {
    let mut cache = BindCache::new(true);
    let mut mem = FakeGuestMem::new(4096);

    let s_p0 = mem.write_u64s(0, &[0xC1, 0, 0x1000]);
    let s_p1 = mem.write_u64s(64, &[0xC1, 0, 0x1001]);
    let s_p2 = mem.write_u64s(128, &[0xC1, 0, 0x1002]);
    let s_ib = mem.write_u64s(192, &[0xC1, 0xB1, 0, 0]);

    // Commit P0 first.
    assert!(!call_with_result(&mut cache, &mem, "vkCmdBindPipeline\0", s_p0, true, 0).0);

    // Stage P1, then immediately revert to P0 before any draw -> dirty P1 is cancelled!
    let mut reader = |va: u64, out: &mut [u8]| mem.read(va, out);
    let Decision::Dispatch(Some(c_p1)) = cache.inspect_call("vkCmdBindPipeline\0", s_p1, true, &mut reader) else {
        panic!("expected dispatch for P1");
    };
    assert!(cache.stage_dirty(DirtyBindOp {
        key: BindCache::dirty_key_of(c_p1).unwrap(),
        cmd_index: 10,
        slots_va: s_p1,
        commit: c_p1,
    }));
    assert_eq!(cache.pending_dirty_len(), 1);

    // Reverting to P0 cancels dirty P1 cleanly -> 0 flushed ops!
    let d_back = cache.inspect_call("vkCmdBindPipeline\0", s_p0, true, &mut reader);
    assert_eq!(d_back, Decision::HitReturnZero);
    assert_eq!(cache.pending_dirty_len(), 0);

    // Now stage P1 -> overwrite with P2 -> stage IndexBuffer -> flush yields exact [P2, IB]!
    let Decision::Dispatch(Some(c_p1)) = cache.inspect_call("vkCmdBindPipeline\0", s_p1, true, &mut reader) else {
        panic!("expected dispatch for P1");
    };
    assert!(cache.stage_dirty(DirtyBindOp {
        key: BindCache::dirty_key_of(c_p1).unwrap(),
        cmd_index: 10,
        slots_va: s_p1,
        commit: c_p1,
    }));
    let Decision::Dispatch(Some(c_p2)) = cache.inspect_call("vkCmdBindPipeline\0", s_p2, true, &mut reader) else {
        panic!("expected dispatch for P2");
    };
    assert!(cache.stage_dirty(DirtyBindOp {
        key: BindCache::dirty_key_of(c_p2).unwrap(),
        cmd_index: 10,
        slots_va: s_p2,
        commit: c_p2,
    }));
    let Decision::Dispatch(Some(c_ib)) = cache.inspect_call("vkCmdBindIndexBuffer\0", s_ib, true, &mut reader) else {
        panic!("expected dispatch for IB");
    };
    assert!(cache.stage_dirty(DirtyBindOp {
        key: BindCache::dirty_key_of(c_ib).unwrap(),
        cmd_index: 11,
        slots_va: s_ib,
        commit: c_ib,
    }));

    let mut flushed = Vec::new();
    let n = cache.flush_dirty_with(|op| {
        flushed.push(op.commit);
        (0x7f00_1234_5678, false)
    });
    assert_eq!(n, 2);
    assert_eq!(
        flushed,
        vec![
            PendingCommit::Pipeline {
                cmd: 0xC1,
                bind_point: BindPoint::Graphics,
                pipeline: 0x1002
            },
            PendingCommit::IndexBuffer {
                cmd: 0xC1,
                bind: IndexBind { buffer: 0xB1, offset: 0, index_type: 0 }
            }
        ]
    );
    // After flush, P2 and IB are committed and hit immediately!
    assert!(call_with_result(&mut cache, &mem, "vkCmdBindPipeline\0", s_p2, true, 0).0);
    assert!(call_with_result(&mut cache, &mem, "vkCmdBindIndexBuffer\0", s_ib, true, 0).0);
}

#[test]
fn woof_like_500_bind_frame_exact_semantic_parity() {
    let mut cache = BindCache::new(true);
    let mut mem = FakeGuestMem::new(8192);

    // Reference uncached GPU state and cached GPU state (updated ONLY on miss).
    let mut ref_mem: HashMap<u64, (u64, u64)> = HashMap::new();
    let mut gpu_mem: HashMap<u64, (u64, u64)> = HashMap::new();

    let mut total_binds = 0u64;
    let mut driver_calls = 0u64;

    for frame in 0..5u64 {
        let s_begin = mem.write_u64s(0, &[0xC1, 0]);
        call_with_result(&mut cache, &mem, "vkBeginCommandBuffer\0", s_begin, false, 0);
        let mut gpu_pipe: Option<u64> = None;
        let mut gpu_ib: Option<IndexBind> = None;
        let mut gpu_vb0: Option<VertexSlot> = None;

        // 500 bind ops per frame (Woof/VKD3D draw loop pattern: small working set of pipelines, VBs, IBs, memory binds).
        for step in 0..125u64 {
            let pipe = 0x100 + (step / 25);
            let ib = IndexBind { buffer: 0x200 + (step / 40), offset: 0, index_type: 0 };
            let vb = VertexSlot { buffer: 0x300 + (step / 30), offset: (step / 60) * 64 };
            let mem_res = 0x400 + (step % 8);
            let mem_obj = 0x9000 + (step % 8);

            // 1. Pipeline
            total_binds += 1;
            let ref_pipe = Some(pipe);
            let s = mem.write_u64s(64, &[0xC1, 0, pipe]);
            if !call_with_result(&mut cache, &mem, "vkCmdBindPipeline\0", s, true, 0).0 {
                driver_calls += 1;
                gpu_pipe = Some(pipe);
            }

            // 2. IndexBuffer
            total_binds += 1;
            let ref_ib = Some(ib);
            let s = mem.write_u64s(128, &[0xC1, ib.buffer, ib.offset, ib.index_type as u64]);
            if !call_with_result(&mut cache, &mem, "vkCmdBindIndexBuffer\0", s, true, 0).0 {
                driver_calls += 1;
                gpu_ib = Some(ib);
            }

            // 3. VertexBuffer
            total_binds += 1;
            let ref_vb0 = Some(vb);
            let bva = mem.write_u64s(192, &[vb.buffer]);
            let ova = mem.write_u64s(208, &[vb.offset]);
            let s = mem.write_u64s(256, &[0xC1, 0, 1, bva, ova]);
            if !call_with_result(&mut cache, &mem, "vkCmdBindVertexBuffers\0", s, true, 0).0 {
                driver_calls += 1;
                gpu_vb0 = Some(vb);
            }

            // 4. Memory bind
            total_binds += 1;
            ref_mem.insert(mem_res, (mem_obj, 0));
            let s = mem.write_u64s(320, &[0xD1, mem_res, mem_obj, 0]);
            if !call_with_result(&mut cache, &mem, "vkBindBufferMemory\0", s, false, 0).0 {
                driver_calls += 1;
                gpu_mem.insert(mem_res, (mem_obj, 0));
            }

            // At every "draw", cached GPU state MUST be 100% identical to uncached reference!
            assert_eq!(gpu_pipe, ref_pipe, "frame {frame} step {step} pipeline mismatch");
            assert_eq!(gpu_ib, ref_ib, "frame {frame} step {step} index mismatch");
            assert_eq!(gpu_vb0, ref_vb0, "frame {frame} step {step} vertex mismatch");
            assert_eq!(gpu_mem, ref_mem, "frame {frame} step {step} memory mismatch");
        }
    }
    assert_eq!(total_binds, 2500);
    // Over 90% of redundant binds eliminated!
    assert!(driver_calls < 200, "expected heavy elision, got {driver_calls} calls out of {total_binds}");
    assert_eq!(cache.stats().hits + cache.stats().misses, total_binds);
}

#[test]
fn smp_config_env_and_cli_parsing() {
    assert_eq!(SmpConfig::from_kv(None, None), SmpConfig::single());
    assert_eq!(SmpConfig::from_kv(Some("0"), Some("8")), SmpConfig::single());
    assert_eq!(SmpConfig::from_kv(Some("false"), Some("4")), SmpConfig::single());
    assert_eq!(
        SmpConfig::from_kv(Some("1"), None),
        SmpConfig { enabled: true, requested_vcpus: 4, main_vcpu: None }
    );
    assert_eq!(
        SmpConfig::from_kv(Some("1"), Some("99")),
        SmpConfig { enabled: true, requested_vcpus: MAX_VCPUS, main_vcpu: None }
    );
    assert_eq!(
        SmpConfig::from_kv(None, Some("6")),
        SmpConfig { enabled: true, requested_vcpus: 6, main_vcpu: None }
    );
    assert_eq!(
        SmpConfig::from_kv(None, Some("1")),
        SmpConfig::single()
    );
    assert_eq!(
        SmpConfig::single().with_cli(true, None),
        SmpConfig { enabled: true, requested_vcpus: 4, main_vcpu: None }
    );
    assert_eq!(
        SmpConfig::single().with_cli(false, Some(12)),
        SmpConfig { enabled: true, requested_vcpus: 12, main_vcpu: None }
    );
    let mut explicit_cfg = SmpConfig::from_kv(Some("1"), Some("4"));
    assert_eq!(explicit_cfg.main_pin(), PinKind::MainUi);
    explicit_cfg.main_vcpu = Some(2);
    assert_eq!(explicit_cfg.main_pin(), PinKind::Explicit(2));
    assert_eq!(SmpConfig::from_env().requested_vcpus.clamp(1, MAX_VCPUS), SmpConfig::from_env().requested_vcpus);
}

#[test]
fn provision_vcpus_full_partial_and_cooperative_fallback() {
    // 1. Default mode: creates ONLY 1 vCPU.
    let s1 = SmpScheduler::new(SmpConfig::single());
    let mut calls = 0u64;
    let r1 = s1.provision_vcpus(|| { let id = calls; calls += 1; Ok(id) }).unwrap();
    assert_eq!(calls, 1);
    assert_eq!(r1.active, 1);
    assert!(!r1.cooperative_fallback);
    assert_eq!(r1.vcpu_ids, vec![0]);

    // 2. Requested 12 vCPUs, kernel caps at 8 (EXHAUSTED = 5).
    let s2 = SmpScheduler::new(SmpConfig::from_kv(Some("1"), Some("12")));
    let mut next_id = 0u64;
    let r2 = s2.provision_vcpus(|| {
        if next_id >= 8 { return Err(5); }
        let id = next_id;
        next_id += 1;
        Ok(id)
    }).unwrap();
    assert_eq!(r2.requested, 12);
    assert_eq!(r2.active, 8);
    assert!(!r2.cooperative_fallback);
    assert_eq!(r2.last_error, Some(5));

    // 3. Guest VM lacks multi-vCPU cap (only vCPU 0 succeeds) -> clean cooperative fallback!
    let s3 = SmpScheduler::new(SmpConfig::from_kv(Some("1"), Some("4")));
    let mut next_id = 0u64;
    let r3 = s3.provision_vcpus(|| {
        if next_id >= 1 { return Err(5); }
        next_id += 1;
        Ok(0)
    }).unwrap();
    assert_eq!(r3.active, 1);
    assert!(r3.cooperative_fallback);
    assert!(s3.is_cooperative_fallback());

    // 4. vCPU 0 failure propagates error.
    let s4 = SmpScheduler::new(SmpConfig::single());
    assert_eq!(s4.provision_vcpus(|| Err(99)), Err(99));
}

#[test]
fn thread_placement_balance_across_4_vcpus_and_pin_safety() {
    let sched = SmpScheduler::new(SmpConfig::from_kv(Some("1"), Some("4")));
    let mut id = 0u64;
    sched.provision_vcpus(|| { let v = id; id += 1; Ok(v) }).unwrap();

    // Main UI thread pinned to vCPU 0.
    assert_eq!(sched.config().requested_vcpus, 4);
    assert_eq!(sched.register_thread(0x104, 0x7FF7_FFFE_0000, PinKind::MainUi), Ok(0));
    assert_eq!(sched.tid_for_teb(0x7FF7_FFFE_0000), Some(0x104));
    // Explicit pin on vCPU 3 stays pinned to 3.
    let exp_tid = 0x200;
    assert_eq!(sched.register_thread(exp_tid, 0x7FF6_9999_0000, PinKind::Explicit(3)), Ok(3));
    assert_eq!(sched.migrate_thread(exp_tid, 1), Err(SchedError::Pinned));
    assert!(sched.unregister_thread(exp_tid));
    // 15 worker threads -> perfectly balanced [4, 4, 4, 4] across 4 vCPUs!
    for i in 1..16u32 {
        let tid = 0x104 + i * 4;
        let _ = sched.register_thread(tid, 0x7FF6_0000_0000 + (i as u64) * 0x10000, PinKind::Free).unwrap();
    }
    let st = sched.stats();
    assert_eq!(st.per_vcpu_loads, vec![4, 4, 4, 4]);

    // Pinned MainUi cannot migrate!
    assert_eq!(sched.migrate_thread(0x104, 1), Err(SchedError::Pinned));

    // Pin a worker as TlsBound -> cannot migrate!
    let tls_tid = 0x108;
    let tls_vcpu = sched.thread_entry(tls_tid).unwrap().vcpu_idx as usize;
    assert_eq!(sched.pin_thread(tls_tid, PinKind::TlsBound), Ok(tls_vcpu));
    assert_eq!(sched.migrate_thread(tls_tid, (tls_vcpu + 1) % 4), Err(SchedError::Pinned));

    // Running Free thread cannot migrate!
    let free_tid = 0x10C;
    let free_vcpu = sched.thread_entry(free_tid).unwrap().vcpu_idx as usize;
    sched.set_thread_state(free_tid, ThreadExecState::Running).unwrap();
    assert_eq!(sched.migrate_thread(free_tid, (free_vcpu + 1) % 4), Err(SchedError::ThreadRunning));

    // Once Parked, Free thread CAN migrate cleanly!
    sched.set_thread_state(free_tid, ThreadExecState::Parked).unwrap();
    assert_eq!(sched.migrate_thread(free_tid, (free_vcpu + 1) % 4), Ok(free_vcpu));
    assert_eq!(sched.thread_entry(free_tid).unwrap().vcpu_idx as usize, (free_vcpu + 1) % 4);
}

#[test]
fn rebalance_evens_skew_without_moving_pinned_threads() {
    let sched = SmpScheduler::new(SmpConfig::from_kv(Some("1"), Some("4")));
    let mut id = 0u64;
    sched.provision_vcpus(|| { let v = id; id += 1; Ok(v) }).unwrap();

    // Put MainUi on 0 and 11 workers across 0..4 ([3, 3, 3, 3]).
    sched.register_thread(100, 0x1000, PinKind::MainUi).unwrap();
    let mut tids_by_vcpu: [Vec<u32>; 4] = Default::default();
    for i in 1..12u32 {
        let tid = 100 + i * 4;
        let v = sched.register_thread(tid, 0x2000 + i as u64 * 0x1000, PinKind::Free).unwrap();
        tids_by_vcpu[v].push(tid);
    }
    assert_eq!(sched.stats().per_vcpu_loads, vec![3, 3, 3, 3]);

    // Unregister every thread on vCPU 1 and vCPU 2 -> skew is [3, 0, 0, 3].
    for &tid in &tids_by_vcpu[1] {
        assert!(sched.unregister_thread(tid));
    }
    for &tid in &tids_by_vcpu[2] {
        assert!(sched.unregister_thread(tid));
    }
    assert_eq!(sched.stats().per_vcpu_loads, vec![3, 0, 0, 3]);

    // Rebalance restores max_load - min_load <= 1 and keeps MainUi on vCPU 0!
    let moved = sched.rebalance();
    assert!(moved >= 2);
    let loads = sched.stats().per_vcpu_loads;
    let min = *loads.iter().min().unwrap();
    let max = *loads.iter().max().unwrap();
    assert!(max - min <= 1, "expected balanced loads, got {loads:?}");
    assert_eq!(sched.thread_entry(100).unwrap().vcpu_idx, 0);
}

#[test]
fn vcpu_atomic_run_park_wake_and_multithreaded_stress() {
    let sched = Arc::new(SmpScheduler::new(SmpConfig::from_kv(Some("1"), Some("4"))));
    let mut id = 0u64;
    sched.provision_vcpus(|| { let v = id; id += 1; Ok(v) }).unwrap();

    // Exclusive run claim prevents double-entry.
    assert!(sched.try_acquire_run(0));
    assert!(!sched.try_acquire_run(0));
    assert_eq!(sched.vcpu_state(0), VcpuRunState::Running);
    assert_eq!(sched.park(0), None);
    sched.release_run(0);
    assert_eq!(sched.vcpu_state(0), VcpuRunState::Idle);

    // Park returns pre-park epoch; wake bumps epoch and transitions Parked -> Idle.
    let tok = sched.park(0).expect("idle vcpu parks");
    assert_eq!(sched.vcpu_state(0), VcpuRunState::Parked);
    assert!(sched.wake(0));
    assert_eq!(sched.vcpu_state(0), VcpuRunState::Idle);
    assert!(sched.wake_epoch(0) > tok);

    // Multi-threaded stress: 8 host threads concurrently claim/release/park/wake across 4 vCPUs.
    let barrier = Arc::new(Barrier::new(8));
    let mut handles = Vec::new();
    for worker in 0..8usize {
        let s = Arc::clone(&sched);
        let b = Arc::clone(&barrier);
        handles.push(thread::spawn(move || {
            b.wait();
            for step in 0..2000usize {
                let v = (worker + step) % 4;
                if s.try_acquire_run(v) {
                    // While running, a second acquire MUST fail.
                    assert!(!s.try_acquire_run(v));
                    s.release_run(v);
                }
                if step % 5 == 0 {
                    let _ = s.park(v);
                    let _ = s.wake(v);
                }
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    let st = sched.stats();
    assert!(st.total_slices > 0);
    assert!(st.total_wakes <= st.total_parks);
    for v in 0..4 {
        assert_ne!(sched.vcpu_state(v), VcpuRunState::Running);
    }
}

#[test]
fn thread_table_bounds_and_teb_resolution() {
    let sched = SmpScheduler::new(SmpConfig::from_kv(Some("1"), Some("4")));
    let mut id = 0u64;
    sched.provision_vcpus(|| { let v = id; id += 1; Ok(v) }).unwrap();

    // Fill to MAX_THREADS without panic; next returns TableFull.
    for i in 0..MAX_THREADS as u32 {
        sched.register_thread(i + 1, 0x10000 + (i as u64) * 0x1000, PinKind::Free).unwrap();
    }
    assert_eq!(
        sched.register_thread(9999, 0x9000_0000, PinKind::Free),
        Err(SchedError::TableFull)
    );
    // Unregistering frees a slot cleanly.
    assert!(sched.unregister_thread(1));
    assert!(sched.register_thread(9999, 0x9000_0000, PinKind::Free).is_ok());

    // Single-vCPU resolve_teb_vcpu fast-paths to 0.
    let single = SmpScheduler::new(SmpConfig::single());
    single.provision_vcpus(|| Ok(0)).unwrap();
    assert_eq!(single.resolve_teb_vcpu(0x7FF6_1234_0000, 0x7FF7_FFFE_0000), 0);
}

#[test]
fn void_cmd_bind_ignores_scratch_rax_but_rejects_refused_and_mem_error() {
    const GARBAGE_RAX: u64 = 0x7f00_1234_5678;
    let mut cache = BindCache::new(true);
    let mut mem = FakeGuestMem::new(4096);

    let s_pipe = mem.write_u64s(0, &[0xC1, 0, 0x101]);
    let s_ib = mem.write_u64s(64, &[0xC1, 0xB1, 0, 0]);
    let bva = mem.write_u64s(128, &[0xB2]);
    let ova = mem.write_u64s(144, &[16]);
    let s_vb = mem.write_u64s(160, &[0xC1, 0, 1, bva, ova]);
    let sva = mem.write_u64s(224, &[0x5E70]);
    let s_ds = mem.write_u64s(256, &[0xC1, 0, 0xAA01, 0, 1, sva, 0, 0]);
    let s_mem = mem.write_u64s(320, &[0xD1, 0xB3, 0x5000, 0]);

    // 1. Void vkCmdBind* with garbage scratch RAX and refused=false MUST cache & hit!
    for (name, va) in [
        ("vkCmdBindPipeline\0", s_pipe),
        ("vkCmdBindIndexBuffer\0", s_ib),
        ("vkCmdBindVertexBuffers\0", s_vb),
        ("vkCmdBindDescriptorSets\0", s_ds),
    ] {
        assert!(!call_with_outcome(&mut cache, &mem, name, va, true, GARBAGE_RAX, false).0);
        assert!(
            call_with_outcome(&mut cache, &mem, name, va, true, GARBAGE_RAX, false).0,
            "{name} must hit even after scratch garbage RAX"
        );
    }

    // 2. Refused vkCmdBind* MUST NOT cache!
    let s_pipe2 = mem.write_u64s(384, &[0xC2, 0, 0x202]);
    assert!(!call_with_outcome(&mut cache, &mem, "vkCmdBindPipeline\0", s_pipe2, true, 0, true).0);
    assert!(!call_with_outcome(&mut cache, &mem, "vkCmdBindPipeline\0", s_pipe2, true, GARBAGE_RAX, false).0);
    assert!(call_with_outcome(&mut cache, &mem, "vkCmdBindPipeline\0", s_pipe2, true, GARBAGE_RAX, false).0);

    // 3. Non-zero VkResult on vkBindBufferMemory MUST reject (never cache), refused MUST reject.
    assert!(!call_with_outcome(&mut cache, &mem, "vkBindBufferMemory\0", s_mem, false, GARBAGE_RAX, false).0);
    assert!(!call_with_outcome(&mut cache, &mem, "vkBindBufferMemory\0", s_mem, false, 0, true).0);
    assert!(!call_with_outcome(&mut cache, &mem, "vkBindBufferMemory\0", s_mem, false, 0, false).0);
    assert!(call_with_outcome(&mut cache, &mem, "vkBindBufferMemory\0", s_mem, false, 999, false).0);

    // 4. Dirty flush with refused=true MUST NOT commit.
    let s_pipe3 = mem.write_u64s(448, &[0xC3, 0, 0x303]);
    let mut reader = |va: u64, out: &mut [u8]| mem.read(va, out);
    let Decision::Dispatch(Some(c3)) = cache.inspect_call("vkCmdBindPipeline\0", s_pipe3, true, &mut reader) else {
        panic!("expected dispatch");
    };
    assert!(cache.stage_dirty(DirtyBindOp {
        key: BindCache::dirty_key_of(c3).unwrap(),
        cmd_index: 1,
        slots_va: s_pipe3,
        commit: c3,
    }));
    assert_eq!(cache.flush_dirty_with(|_| (0, true)), 1);
    assert!(!call_with_outcome(&mut cache, &mem, "vkCmdBindPipeline\0", s_pipe3, true, GARBAGE_RAX, false).0);
}

#[test]
fn push_constants_same_layout_hits_different_layout_and_dgc_invalidates() {
    let mut cache = BindCache::new(true);
    let mut mem = FakeGuestMem::new(4096);

    let sva = mem.write_u64s(0, &[0x5E70]);
    let s_ds = mem.write_u64s(64, &[0xC1, 0, 0xAA01, 0, 1, sva, 0, 0]);
    let s_pc_same = mem.write_u64s(128, &[0xC1, 0xAA01, 1, 0, 16, 0]);
    let s_pc_diff = mem.write_u64s(192, &[0xC1, 0xBB02, 1, 0, 16, 0]);
    let s_pipe = mem.write_u64s(256, &[0xC1, 0, 0x101]);
    let s_cmd = mem.write_u64s(320, &[0xC1, 0]);

    assert!(!call_with_result(&mut cache, &mem, "vkCmdBindDescriptorSets\0", s_ds, true, 0).0);
    assert!(!call_with_result(&mut cache, &mem, "vkCmdBindPipeline\0", s_pipe, true, 0).0);

    // Same layout vkCmdPushConstants -> zero penalty, descriptors STILL HIT!
    call_with_result(&mut cache, &mem, "vkCmdPushConstants\0", s_pc_same, true, 0);
    assert!(call_with_result(&mut cache, &mem, "vkCmdBindDescriptorSets\0", s_ds, true, 0).0);

    // Different layout vkCmdPushConstants -> descriptors MUST MISS (pipeline stays cached)!
    call_with_result(&mut cache, &mem, "vkCmdPushConstants\0", s_pc_diff, true, 0);
    assert!(!call_with_result(&mut cache, &mem, "vkCmdBindDescriptorSets\0", s_ds, true, 0).0);
    assert!(call_with_result(&mut cache, &mem, "vkCmdBindPipeline\0", s_pipe, true, 0).0);

    // Extended push / embedded sampler / shader group / DGC commands invalidate cmd.
    for cmd_name in [
        "vkCmdPushConstants2KHR\0",
        "vkCmdPushDescriptorSet2KHR\0",
        "vkCmdPushDescriptorSetWithTemplate2KHR\0",
        "vkCmdBindDescriptorBufferEmbeddedSamplersEXT\0",
        "vkCmdBindPipelineShaderGroupNV\0",
        "vkCmdExecuteGeneratedCommandsEXT\0",
    ] {
        call_with_result(&mut cache, &mem, cmd_name, s_cmd, true, 0);
        assert!(
            !call_with_result(&mut cache, &mem, "vkCmdBindPipeline\0", s_pipe, true, 0).0,
            "{cmd_name} must invalidate cmd"
        );
        assert!(call_with_result(&mut cache, &mem, "vkCmdBindPipeline\0", s_pipe, true, 0).0);
    }
}

#[test]
fn null_handle_unbind_clears_committed_and_dirty_state() {
    let mut cache = BindCache::new(true);
    let mut mem = FakeGuestMem::new(4096);

    let s_ib_a = mem.write_u64s(0, &[0xC1, 0xB1, 0, 0]);
    let s_ib_null = mem.write_u64s(64, &[0xC1, 0, 0, 0]);
    let s_pipe_a = mem.write_u64s(128, &[0xC1, 0, 0x101]);
    let s_pipe_null = mem.write_u64s(192, &[0xC1, 0, 0]);

    // Committed index buffer -> unbind (VK_NULL_HANDLE) -> re-bind bufA MUST dispatch!
    assert!(!call_with_result(&mut cache, &mem, "vkCmdBindIndexBuffer\0", s_ib_a, true, 0).0);
    assert!(call_with_result(&mut cache, &mem, "vkCmdBindIndexBuffer\0", s_ib_a, true, 0).0);
    assert!(!call_with_result(&mut cache, &mem, "vkCmdBindIndexBuffer\0", s_ib_null, true, 0).0);
    assert!(!call_with_result(&mut cache, &mem, "vkCmdBindIndexBuffer\0", s_ib_a, true, 0).0);

    // Dirty staged index buffer -> unbind (0) clears dirty entry -> re-bind MUST dispatch!
    let s_ib_b = mem.write_u64s(256, &[0xC1, 0xB2, 0, 0]);
    let mut reader = |va: u64, out: &mut [u8]| mem.read(va, out);
    let Decision::Dispatch(Some(c_ib)) = cache.inspect_call("vkCmdBindIndexBuffer\0", s_ib_b, true, &mut reader) else {
        panic!("expected dispatch");
    };
    assert!(cache.stage_dirty(DirtyBindOp {
        key: BindCache::dirty_key_of(c_ib).unwrap(),
        cmd_index: 2,
        slots_va: s_ib_b,
        commit: c_ib,
    }));
    assert_eq!(cache.pending_dirty_len(), 1);
    assert!(!call_with_result(&mut cache, &mem, "vkCmdBindIndexBuffer\0", s_ib_null, true, 0).0);
    assert_eq!(cache.pending_dirty_len(), 0);
    assert!(!call_with_result(&mut cache, &mem, "vkCmdBindIndexBuffer\0", s_ib_b, true, 0).0);

    // Same for vkCmdBindPipeline with VK_NULL_HANDLE.
    assert!(!call_with_result(&mut cache, &mem, "vkCmdBindPipeline\0", s_pipe_a, true, 0).0);
    assert!(call_with_result(&mut cache, &mem, "vkCmdBindPipeline\0", s_pipe_a, true, 0).0);
    assert!(!call_with_result(&mut cache, &mem, "vkCmdBindPipeline\0", s_pipe_null, true, 0).0);
    assert!(!call_with_result(&mut cache, &mem, "vkCmdBindPipeline\0", s_pipe_a, true, 0).0);
}

#[test]
fn u32_count_masking_device_dirty_invalidation_and_swapchain_destroy() {
    let mut cache = BindCache::new(true);
    let mut mem = FakeGuestMem::new(4096);

    // Upper 32 bits garbage on u32 counts (firstBinding, bindingCount) MUST mask cleanly!
    let bva = mem.write_u64s(0, &[0xB1]);
    let ova = mem.write_u64s(16, &[0]);
    let s_vb_hi = mem.write_u64s(32, &[0xC1, 0xDEAD_BEEF_0000_0000, 0xCAFE_BABE_0000_0001, bva, ova]);
    assert!(!call_with_result(&mut cache, &mem, "vkCmdBindVertexBuffers\0", s_vb_hi, true, 0).0);
    assert!(call_with_result(&mut cache, &mem, "vkCmdBindVertexBuffers\0", s_vb_hi, true, 0).0);

    // vkDestroyDevice removes pending dirty memory binds for that device only.
    let s_m1 = mem.write_u64s(96, &[0xD1, 0xB1, 0x5000, 0]);
    let s_m2 = mem.write_u64s(160, &[0xD2, 0xB2, 0x6000, 0]);
    {
        let mut reader = |va: u64, out: &mut [u8]| mem.read(va, out);
        let Decision::Dispatch(Some(c1)) = cache.inspect_call("vkBindBufferMemory\0", s_m1, false, &mut reader) else {
            panic!("expected dispatch");
        };
        let Decision::Dispatch(Some(c2)) = cache.inspect_call("vkBindBufferMemory\0", s_m2, false, &mut reader) else {
            panic!("expected dispatch");
        };
        assert!(cache.stage_dirty(DirtyBindOp { key: BindCache::dirty_key_of(c1).unwrap(), cmd_index: 1, slots_va: s_m1, commit: c1 }));
        assert!(cache.stage_dirty(DirtyBindOp { key: BindCache::dirty_key_of(c2).unwrap(), cmd_index: 1, slots_va: s_m2, commit: c2 }));
    }
    assert_eq!(cache.pending_dirty_len(), 2);
    let s_dd1 = mem.write_u64s(224, &[0xD1, 0]);
    call_with_result(&mut cache, &mem, "vkDestroyDevice\0", s_dd1, false, 0);
    assert_eq!(cache.pending_dirty_len(), 1);

    // Flush D2's memory bind, verify hit, then vkDestroySwapchainKHR invalidates memory generation.
    assert_eq!(cache.flush_dirty_with(|_| (0, false)), 1);
    assert!(call_with_result(&mut cache, &mem, "vkBindBufferMemory\0", s_m2, false, 0).0);
    call_with_result(&mut cache, &mem, "vkDestroySwapchainKHR\0", s_dd1, false, 0);
    assert!(!call_with_result(&mut cache, &mem, "vkBindBufferMemory\0", s_m2, false, 0).0);
}

#[test]
fn pin_thread_running_atomic_and_rebalance_scans_past_pin_only_vcpu() {
    let sched = SmpScheduler::new(SmpConfig::from_kv(Some("1"), Some("4")));
    let mut id = 0u64;
    sched.provision_vcpus(|| { let v = id; id += 1; Ok(v) }).unwrap();

    // Put 4 pinned threads on vCPU 0 -> load [4, 0, 0, 0].
    sched.register_thread(10, 0x1000, PinKind::MainUi).unwrap();
    for i in 1..4u32 {
        sched.register_thread(10 + i, 0x1000 + i as u64 * 0x100, PinKind::Explicit(0)).unwrap();
    }
    // Put 3 Free threads explicitly started on vCPU 1 (by registering then migrating).
    let mut workers = Vec::new();
    for i in 0..3u32 {
        let tid = 100 + i;
        sched.register_thread(tid, 0x2000 + i as u64 * 0x100, PinKind::Free).unwrap();
        let _ = sched.migrate_thread(tid, 1);
        workers.push(tid);
    }
    assert_eq!(sched.stats().per_vcpu_loads, vec![4, 3, 0, 0]);

    // Attempting to relocate a Running thread via pin_thread MUST return ThreadRunning
    // WITHOUT mutating entry.pin!
    let w0 = workers[0];
    sched.set_thread_state(w0, ThreadExecState::Running).unwrap();
    assert_eq!(sched.pin_thread(w0, PinKind::Explicit(2)), Err(SchedError::ThreadRunning));
    assert_eq!(sched.thread_entry(w0).unwrap().pin, PinKind::Free);
    assert_eq!(sched.thread_entry(w0).unwrap().vcpu_idx, 1);
    sched.set_thread_state(w0, ThreadExecState::Ready).unwrap();

    // Rebalance MUST scan past pin-only vCPU 0 (load 4) and shed load from vCPU 1 (load 3)
    // onto vCPUs 2 & 3 -> [4, 1, 1, 1]!
    let moved = sched.rebalance();
    assert_eq!(moved, 2);
    assert_eq!(sched.stats().per_vcpu_loads, vec![4, 1, 1, 1]);
}
