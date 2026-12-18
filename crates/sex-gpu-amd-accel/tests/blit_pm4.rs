// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Host tests for SDMA 6.1.1 2D blit/fill, GFX1151 PM4 MEC compute 2D dispatch, and SMU DPM handshake.

mod gpu_sim;
mod sim;

use sex_gpu_amd_accel::blit::{sdma_copy_rect, sdma_fill_rect, submit_compute_blit, ComputeBlitRoot, Surface2d};
use sex_gpu_amd_accel::compute;
use sex_gpu_amd_accel::gfx::wait_fence;
use sex_gpu_amd_accel::mes::Mes;
use sex_gpu_amd_accel::ring::RingMem;
use sex_gpu_amd_accel::sdma::{self, SdmaRing};
use sex_gpu_amd_accel::smu::{DpmProfile, Smu};
use sex_gpu_amd_accel::GpuMem;

const SDMA_RING: RingMem = RingMem { base: 0xA050_0000, bytes: 4096, rptr: 0xA051_0000, wptr: 0xA051_0008 };
const CQ_RING: RingMem = RingMem { base: 0xA040_0000, bytes: 8192, rptr: 0xA041_0000, wptr: 0xA041_0008 };
const CQ_MQD: u64 = 0xA042_0000;
const CQ_EOP: u64 = 0xA043_0000;
const FENCE: u64 = 0xA000_0200;
const MES_MEM: sex_gpu_amd_accel::mes::MesMem = sex_gpu_amd_accel::mes::MesMem {
    sched_ring: RingMem { base: 0xA010_0000, bytes: 4096, rptr: 0xA010_1000, wptr: 0xA010_1008 },
    kiq_ring: RingMem { base: 0xA020_0000, bytes: 4096, rptr: 0xA020_1000, wptr: 0xA020_1008 },
    sched_mqd: 0xA030_0000,
    kiq_mqd: 0xA030_1000,
    sched_eop: 0xA031_0000,
    kiq_eop: 0xA032_0000,
    sched_fence: 0xA000_0000,
    api_status: 0xA000_0010,
    sch_ctx: 0xA000_0020,
    query_status_fence: 0xA000_0030,
    resource_1: 0xA000_0040,
};

#[test]
fn sdma_2d_fill_and_pitched_copy_rect() {
    let mut gpu = gpu_sim::Gpu::new();
    let mut ring = gpu_sim::run(&mut gpu, |bar, ram, _| {
        sdma::enable(bar, gpu_sim::GC, 1, true);
        sdma::ctxempty_int_enable(bar, gpu_sim::GC, 1, true);
        SdmaRing::resume(bar, ram, gpu_sim::GC, 0, SDMA_RING, SdmaRing::default_doorbell(0)).unwrap()
    });

    let src = Surface2d { gpu_addr: 0xB000_0000, pitch_bytes: 64, width: 16, height: 8 };
    let dst = Surface2d { gpu_addr: 0xB001_0000, pitch_bytes: 64, width: 16, height: 8 };

    gpu_sim::run(&mut gpu, |_, ram, bell| {
        // Fill full surface 0x11223344
        sdma_fill_rect(&mut ring, ram, bell, &src, 0, 0, 16, 8, 0x1122_3344, FENCE, 1).unwrap();
        wait_fence(ram, &mut gpu_sim::NoDelay, FENCE, 1, 10, 1).unwrap();
        // Fill inner 4x2 sub-rect with 0xAABBCCDD (pitched)
        sdma_fill_rect(&mut ring, ram, bell, &src, 2, 3, 4, 2, 0xAABB_CCDD, FENCE, 2).unwrap();
        wait_fence(ram, &mut gpu_sim::NoDelay, FENCE, 2, 10, 1).unwrap();
        // Copy 4x2 sub-rect to dst at (6, 4)
        sdma_copy_rect(&mut ring, ram, bell, &dst, 6, 4, &src, 2, 3, 4, 2, FENCE, 3).unwrap();
        wait_fence(ram, &mut gpu_sim::NoDelay, FENCE, 3, 10, 1).unwrap();

        assert_eq!(ram.read_u32(dst.pixel_addr(6, 4).unwrap()), 0xAABB_CCDD);
        assert_eq!(ram.read_u32(dst.pixel_addr(9, 5).unwrap()), 0xAABB_CCDD);
        assert_eq!(ram.read_u32(dst.pixel_addr(5, 4).unwrap()), 0);
    });
    assert!(gpu.unknown.is_empty(), "{:?}", gpu.unknown);
}

#[test]
fn gfx1151_pm4_mec_compute_2d_blit_submits_and_fences() {
    let mut gpu = gpu_sim::Gpu::new();
    let res = sex_gpu_amd_accel::mes::MesResources::linux_gc11_5(gpu_sim::GC, gpu_sim::MMHUB, gpu_sim::OSSSYS, 1);
    let mut m = gpu_sim::run(&mut gpu, |bar, ram, bell| {
        Mes::bring_up(bar, ram, bell, &mut gpu_sim::NoDelay, gpu_sim::GC, gpu_sim::MES_START, MES_MEM, &res).unwrap()
    });
    let mut q = gpu_sim::run(&mut gpu, |bar, ram, bell| {
        compute::first_queue(&mut m, bar, ram, bell, &mut gpu_sim::NoDelay, gpu_sim::GC, CQ_RING, CQ_MQD, CQ_EOP).unwrap()
    });

    const CODE: u64 = 0xA100_0000;
    const ROOT: u64 = 0xA200_0000;
    const IB: u64 = 0xA300_0000;

    let mut ib_check = [0u32; 128];
    let root_check = ComputeBlitRoot {
        dst_addr: 0xB001_0000,
        src_addr: 0xB000_0000,
        width: 1920,
        height: 1080,
        dst_pitch_px: 1920,
        src_pitch_px: 1920,
        color: 0x00FF_AA33,
        op: ComputeBlitRoot::OP_COPY,
    };
    let n_check = sex_gpu_amd_accel::blit::build_compute_blit_ib(&mut ib_check, gpu_sim::GC, CODE, ROOT, &root_check).unwrap();
    let expected_rsrc = sex_gpu_amd_accel::compute::rsrc::gfx1151_wave32(32, 512, 2, 0b001, 0, true);
    assert_eq!(expected_rsrc[0] & 0x3f, 3, "32 VGPRs must encode 4 blocks (vgpr_blocks=3)");
    assert!(ib_check[..n_check].contains(&expected_rsrc[0]), "COMPUTE_PGM_RSRC1 missing in PM4 IB");

    gpu_sim::run(&mut gpu, |_, ram, bell| {
        ram.write_u32(CODE, 0xbfb0_0000); // s_endpgm
        let root = ComputeBlitRoot {
            dst_addr: 0xB001_0000,
            src_addr: 0xB000_0000,
            width: 1920,
            height: 1080,
            dst_pitch_px: 1920,
            src_pitch_px: 1920,
            color: 0x00FF_AA33,
            op: ComputeBlitRoot::OP_COPY,
        };
        let dwords = submit_compute_blit(&mut q, ram, bell, gpu_sim::GC, CODE, ROOT, IB, &root, FENCE, 77).unwrap();
        assert!(dwords > 0);
        wait_fence(ram, &mut gpu_sim::NoDelay, FENCE, 77, 10, 1).unwrap();
        assert_eq!(ram.read_u32(ROOT + 16), 1920);
        assert_eq!(ram.read_u32(ROOT + 20), 1080);
        assert_eq!(ram.read_u32(ROOT + 36), ComputeBlitRoot::OP_COPY);
    });

    assert_eq!(
        gpu.dispatches,
        vec![(CODE, [240, 135, 1], [8, 8, 1], [ROOT as u32, (ROOT >> 32) as u32], true)]
    );
    assert!(gpu.unknown.is_empty(), "{:?}", gpu.unknown);
}

#[test]
fn smu_dpm_handshake_configures_desktop_scanout_floors() {
    let mut chip = sim::Chip::alive();
    let mut smu = Smu::new(sim::MP1);
    let mut delay = sim::NoDelay;
    let status = sim::run(&mut chip, |bar, _| {
        smu.dpm_handshake(bar, &mut delay, &DpmProfile::DESKTOP_SCANOUT).unwrap()
    });
    assert!(chip.smu_log.iter().any(|&(m, _)| m == 0x01)); // TestMessage
    assert!(chip.smu_log.iter().any(|&(m, a)| m == 0x1A && a == 0)); // DisallowGfxOff
    assert!(chip.smu_log.iter().any(|&(m, a)| m == 0x09 && a == 400)); // SetSoftMinGfxclk
    assert!(chip.smu_log.iter().any(|&(m, a)| m == 0x13 && a == 400)); // SetHardMinSocclkByFreq
    assert!(chip.smu_log.iter().any(|&(m, a)| m == 0x23 && a == 400)); // SetHardMinFclkByFreq
    assert!(!status.gfxoff_allowed);
}
