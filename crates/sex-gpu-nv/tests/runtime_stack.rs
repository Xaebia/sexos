// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! End-to-end integration tests for the unified GA104 GPU runtime stack
//! (`VramAllocator` + `TsgScheduler` + `HybridPowerGovernor` +
//! `MediaEngineInventory` + zero-syscall `UserdRing`).

use std::cell::Cell;

use sex_gpu_nv::layout::FbLayout;
use sex_gpu_nv::media_engines::{
    MediaEngineKind, VideoCodec, AMPERE_NVDEC_CLASS, AMPERE_NVENC_CLASS, AMPERE_OFA_CLASS,
    NV2080_ENGINE_TYPE_NVDEC0, NV2080_ENGINE_TYPE_NVENC0, NV2080_ENGINE_TYPE_OFA,
};
use sex_gpu_nv::runtime_stack::{
    doorbell_token_for_channel, GpuRuntimeStack, RuntimeStackError,
};
use sex_gpu_nv::tsg_preempt::{
    FaultAction, FaultKind, PowerState, PowerTransition, PreemptClass, TsgState,
    DEFAULT_IDLE_TIMEOUT_MS,
};
use sex_gpu_nv::userd_ring::{DoorbellTransport, GpEntry};
use sex_gpu_nv::vram_alloc::{PAGE_2M, PAGE_4K, PAGE_64K, RTX_3070_VRAM_BYTES};

/// Typical GA104 (RTX 3070 Laptop) RM engine inventory: GR0, COPY0..COPY4,
/// NVDEC0, NVENC0, OFA, SW, SEC2, HOST.
const GA104_RM_ENGINES: &[u32] = &[
    1,  // GR0
    9,  // COPY0
    10, // COPY1
    11, // COPY2
    12, // COPY3
    13, // COPY4
    NV2080_ENGINE_TYPE_NVDEC0,
    NV2080_ENGINE_TYPE_NVENC0,
    NV2080_ENGINE_TYPE_OFA,
    34, // SW
    38, // SEC2
    39, // HOST
];

struct MockDoorbell {
    hw_gp_get: u32,
    last_gp_put: Option<u32>,
    doorbell_tokens: Vec<u32>,
    gp_get_reads: Cell<usize>,
}

impl MockDoorbell {
    fn new() -> Self {
        Self {
            hw_gp_get: 0,
            last_gp_put: None,
            doorbell_tokens: Vec::new(),
            gp_get_reads: Cell::new(0),
        }
    }
}

impl DoorbellTransport for MockDoorbell {
    fn read_gp_get(&self) -> u32 {
        self.gp_get_reads.set(self.gp_get_reads.get() + 1);
        self.hw_gp_get
    }

    fn write_gp_put(&mut self, put: u32) {
        self.last_gp_put = Some(put);
    }

    fn ring_doorbell(&mut self, token: u32) {
        self.doorbell_tokens.push(token);
    }
}

#[test]
fn full_ga104_lifecycle_d3cold_wake_multi_client_media_fault_reclaim_and_sleep() {
    // 1. Boot on an 8 GiB RTX 3070 Laptop layout in hybrid 0 W D3cold.
    let fb_layout = FbLayout::compute(RTX_3070_VRAM_BYTES, None, 64 << 10, 32 << 20).unwrap();
    let mut stack =
        GpuRuntimeStack::from_fb_layout_d3cold(&fb_layout, 64 << 20, GA104_RM_ENGINES, 0).unwrap();

    assert_eq!(stack.power_state(), PowerState::D3Cold);
    assert!(stack.power().is_zero_watt_d3cold());
    assert!(stack.vram_stats().total_bytes > 7 * (1u64 << 30));
    assert_eq!(stack.tick_power(10_000), PowerTransition::HoldD3Cold);

    // 2. First client open (`sexdisplay`) immediately wakes dGPU from D3cold -> D0.
    let disp_pd = 10;
    let disp_open = stack.open_display_client(disp_pd, 12_000).unwrap();
    assert_eq!(disp_open.power_transition, PowerTransition::WakeToD0);
    assert_eq!(stack.power_state(), PowerState::D0);
    assert_eq!(stack.power().wake_count(), 1);
    assert!(disp_open.tsg.display_critical);
    assert_eq!(
        disp_open.userd_ring.doorbell_token(),
        doorbell_token_for_channel(disp_open.userd_ring.channel_id())
    );

    // Open a Vulkan/Compute client and a Media client while already in D0.
    let compute_pd = 20;
    let compute_open = stack
        .open_client(compute_pd, PreemptClass::Compute, 12_100)
        .unwrap();
    assert_eq!(compute_open.power_transition, PowerTransition::HoldD0);
    assert!(compute_open.tsg.class.supports_cilp());

    let media_pd = 30;
    let media_open = stack
        .open_client(media_pd, PreemptClass::Media, 12_200)
        .unwrap();
    assert_eq!(media_open.power_transition, PowerTransition::HoldD0);
    assert_eq!(stack.active_client_count(), 3);
    assert_eq!(stack.power().active_sessions(), 3);

    // 3. Multi-client VRAM allocations across 4K, 64K, and 2M alignments (>4 GiB total).
    let disp_fb = stack.alloc_vram(disp_pd, 32 << 20, PAGE_2M).unwrap();
    let compute_a = stack.alloc_vram(compute_pd, 2 << 30, PAGE_2M).unwrap();
    let compute_b = stack.alloc_vram(compute_pd, 2 << 30, PAGE_2M).unwrap();
    let media_surf = stack.alloc_vram(media_pd, 128 << 20, PAGE_64K).unwrap();
    let media_bitstream = stack.alloc_vram(media_pd, 64 << 10, PAGE_4K).unwrap();

    assert_eq!(disp_fb.addr % PAGE_2M, 0);
    assert!(compute_b.end() > (1u64 << 32));
    assert_eq!(
        stack.vram().owner_allocated_bytes(compute_pd),
        4u64 << 30
    );
    assert_eq!(
        stack.vram().owner_allocated_bytes(media_pd),
        (128 << 20) + (64 << 10)
    );

    // Zero-syscall UserdRing batch submission for `sexdisplay` and `compute_pd`.
    let mut disp_ring = disp_open.userd_ring;
    let mut disp_buf = vec![GpEntry::default(); disp_ring.entries() as usize];
    let mut disp_doorbell = MockDoorbell::new();
    let disp_batch = [
        GpEntry::encode(0x1000_0000, 32, false).unwrap(),
        GpEntry::encode(0x1000_1000, 16, true).unwrap(),
    ];
    let disp_commit = disp_ring
        .submit_batch(&mut disp_buf, &mut disp_doorbell, &disp_batch)
        .unwrap();
    assert_eq!(disp_commit.count, 2);
    assert_eq!(disp_commit.new_put, 2);
    assert_eq!(disp_doorbell.last_gp_put, Some(2));
    assert_eq!(
        disp_doorbell.doorbell_tokens,
        vec![disp_ring.doorbell_token()]
    );
    assert_eq!(disp_doorbell.gp_get_reads.get(), 0);

    // 4. Verify GA104 NVDEC (0xC7B0), NVENC (0xC7B7), and OFA (0xC6FA) capabilities & channel spec.
    assert!(stack.can_decode(VideoCodec::Av1_10Bit));
    assert!(stack.can_decode(VideoCodec::HevcMain10));
    assert!(stack.can_encode(VideoCodec::HevcMain10));
    assert!(stack.can_encode(VideoCodec::H264));
    assert!(!stack.can_encode(VideoCodec::Av1_8Bit));
    assert!(stack.supports_optical_flow());

    let nvdec_spec = stack
        .build_media_channel_spec(media_pd, MediaEngineKind::Nvdec, VideoCodec::Av1_10Bit, 0x90f1_0030)
        .unwrap();
    assert_eq!(nvdec_spec.engine.hw_class, AMPERE_NVDEC_CLASS);
    assert_eq!(nvdec_spec.tsg_handle, Some(media_open.tsg.rm_handle()));

    let nvenc_spec = stack
        .build_media_channel_spec(media_pd, MediaEngineKind::Nvenc, VideoCodec::HevcMain10, 0x90f1_0030)
        .unwrap();
    assert_eq!(nvenc_spec.engine.hw_class, AMPERE_NVENC_CLASS);

    let ofa_spec = stack
        .build_media_channel_spec(media_pd, MediaEngineKind::Ofa, VideoCodec::OpticalFlow, 0x90f1_0030)
        .unwrap();
    assert_eq!(ofa_spec.engine.hw_class, AMPERE_OFA_CLASS);

    // 5. Compute client wedges -> fault containment + instant 4 GiB VRAM reclamation
    //    without disturbing `sexdisplay` or `media_pd`!
    let fault_action = stack.handle_client_fault(compute_pd, 13_000);
    assert_eq!(fault_action, FaultAction::ContainClient);
    assert_eq!(stack.tsg().get(compute_pd).unwrap().state, TsgState::Contained);
    assert!(stack.tsg().display_clients_healthy());
    assert_eq!(stack.tsg().runnable_count(), 2);
    assert_eq!(stack.vram().owner_allocated_bytes(compute_pd), 0);
    assert!(stack.vram().lookup(compute_a.addr).is_none());
    assert!(stack.vram().lookup(compute_b.addr).is_none());
    assert!(stack.client_ring(compute_pd).is_none());

    // Healthy clients (`sexdisplay` and `media_pd`) remain 100% intact.
    assert_eq!(stack.vram().lookup(disp_fb.addr), Some(disp_fb));
    assert_eq!(stack.vram().lookup(media_surf.addr), Some(media_surf));
    assert_eq!(stack.vram().lookup(media_bitstream.addr), Some(media_bitstream));
    assert!(stack.client_ring(disp_pd).is_some());
    assert!(stack.client_ring(media_pd).is_some());

    // Healthy `sexdisplay` continues zero-syscall submission and VRAM allocation seamlessly.
    let disp_cursor = stack.alloc_vram(disp_pd, PAGE_64K, PAGE_64K).unwrap();
    assert_eq!(disp_cursor.owner_pd, disp_pd);
    let next_entry = GpEntry::encode(0x1000_2000, 8, false).unwrap();
    let disp_commit2 = disp_ring
        .submit_one(&mut disp_buf, &mut disp_doorbell, next_entry)
        .unwrap();
    assert_eq!(disp_commit2.new_put, 3);
    assert_eq!(disp_doorbell.doorbell_tokens.len(), 2);

    // 6. Cleanly close the contained compute client, media client, and `sexdisplay`.
    let close_compute = stack.close_client(compute_pd, 13_100);
    assert!(close_compute.existed);
    assert_eq!(close_compute.reclaimed_vram.freed_bytes, 0); // already reclaimed on fault
    assert_eq!(stack.power().active_sessions(), 2);

    let close_media = stack.close_client(media_pd, 13_200);
    assert!(close_media.existed);
    assert!(close_media.ring_torn_down);
    assert_eq!(
        close_media.reclaimed_vram.freed_bytes,
        (128 << 20) + (64 << 10)
    );
    assert_eq!(stack.power().active_sessions(), 1);

    let close_disp = stack.close_client(disp_pd, 14_000);
    assert!(close_disp.existed);
    assert!(close_disp.ring_torn_down);
    assert_eq!(
        close_disp.reclaimed_vram.freed_bytes,
        (32 << 20) + PAGE_64K
    );
    assert_eq!(stack.power().active_sessions(), 0);
    assert_eq!(stack.vram_stats().allocated_bytes, 0);
    assert_eq!(stack.vram().free_extent_count(), 1);

    // 7. Idle dwell timer ticks -> returns cleanly to 0 W D3cold.
    assert_eq!(
        stack.tick_power(14_000 + DEFAULT_IDLE_TIMEOUT_MS - 1),
        PowerTransition::HoldD0
    );
    assert_eq!(
        stack.tick_power(14_000 + DEFAULT_IDLE_TIMEOUT_MS),
        PowerTransition::EnterD3Cold
    );
    assert_eq!(stack.power_state(), PowerState::D3Cold);
    assert!(stack.power().is_zero_watt_d3cold());
    assert_eq!(stack.power().d3cold_count(), 1);
}

#[test]
fn external_display_head_prevents_d3cold_until_unplugged() {
    let mut stack =
        GpuRuntimeStack::for_ga104_d3cold(0, 256 << 20, GA104_RM_ENGINES, 0).unwrap();

    // Plugging in an external HDMI/DP display head wakes dGPU immediately.
    assert_eq!(
        stack.set_active_display_heads(1, 500),
        PowerTransition::WakeToD0
    );
    assert_eq!(stack.power_state(), PowerState::D0);

    // Even with 0 GPU clients and well past idle timeout, active display head holds D0.
    assert_eq!(stack.tick_power(50_000), PowerTransition::HoldD0);
    assert_eq!(stack.power_state(), PowerState::D0);

    // Unplugging the external display starts the idle timer at 50_000 ms.
    assert_eq!(
        stack.set_active_display_heads(0, 50_000),
        PowerTransition::HoldD0
    );
    assert_eq!(
        stack.tick_power(50_000 + DEFAULT_IDLE_TIMEOUT_MS - 1),
        PowerTransition::HoldD0
    );
    assert_eq!(
        stack.tick_power(50_000 + DEFAULT_IDLE_TIMEOUT_MS),
        PowerTransition::EnterD3Cold
    );
    assert_eq!(stack.power_state(), PowerState::D3Cold);
}

#[test]
fn gsp_fatal_escalates_to_full_recovery_and_complete_full_recovery_restores_stack() {
    let mut stack =
        GpuRuntimeStack::for_ga104_d3cold(0, 128 << 20, GA104_RM_ENGINES, 0).unwrap();

    let _c1 = stack.open_client(1, PreemptClass::Graphics, 100).unwrap();
    let _c2 = stack.open_client(2, PreemptClass::Compute, 200).unwrap();
    let _v1 = stack.alloc_vram(1, 4 << 20, PAGE_2M).unwrap();
    let _v2 = stack.alloc_vram(2, 8 << 20, PAGE_2M).unwrap();

    // Failed preemption escalates to FullRecovery.
    let fault = stack
        .handle_client_fault_detailed(2, FaultKind::EngineException, false, 300)
        .unwrap();
    assert_eq!(fault.report.action, FaultAction::FullRecovery);
    assert!(fault.ring_revoked);
    assert_eq!(fault.reclaimed_vram.freed_bytes, 8 << 20);
    assert!(stack.tsg().full_recovery_required());

    // New opens and VRAM allocations are blocked until GPU reset completes.
    assert_eq!(
        stack.open_client(3, PreemptClass::Copy, 400),
        Err(RuntimeStackError::FullRecoveryRequired)
    );
    assert_eq!(
        stack.alloc_vram(1, PAGE_64K, PAGE_64K),
        Err(RuntimeStackError::FullRecoveryRequired)
    );

    // Completing full recovery evicts faulted client 2 and restores normal operation.
    let rec = stack.complete_full_recovery(500);
    assert_eq!(rec.evicted_clients, 1);
    assert!(!stack.tsg().full_recovery_required());

    let c3 = stack.open_client(3, PreemptClass::Copy, 600).unwrap();
    assert_eq!(c3.owner_pd, 3);
    let v3 = stack.alloc_vram(3, 2 << 20, PAGE_2M).unwrap();
    assert_eq!(v3.owner_pd, 3);
}
