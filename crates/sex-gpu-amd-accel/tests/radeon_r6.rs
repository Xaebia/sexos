// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! R6: Integration between Satin's Radeon PM4 compute dispatch ABI / Bobbin's
//! RDNA 3.5 (`gfx1151`) codegen and the MEC kernel compute queue (`ComputeQueue`).

mod gpu_sim;
use gpu_sim::*;
use sex_gpu_amd_accel::compute::{self, Dispatch};
use sex_gpu_amd_accel::gfx::wait_fence;
use sex_gpu_amd_accel::mes::Mes;
use sex_gpu_amd_accel::pm4::Pm4;
use sex_gpu_amd_accel::ring::RingMem;
use sex_gpu_amd_accel::GpuMem;

const CQ_RING: RingMem = RingMem { base: 0xA040_0000, bytes: 8192, rptr: 0xA041_0000, wptr: 0xA041_0008 };
const CQ_MQD: u64 = 0xA042_0000;
const CQ_EOP: u64 = 0xA043_0000;
const FENCE: u64 = 0xA000_0100;
const MEM: sex_gpu_amd_accel::mes::MesMem = sex_gpu_amd_accel::mes::MesMem {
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
fn gfx1151_rsrc_fields_match_hardware_layout() {
    let r = compute::rsrc::gfx1151_wave32(5, 1024, 2, 0b001, 0, true);
    assert_eq!(r[0], 0xe0af_0000);
    assert_eq!(r[1], 0x0001_0084);
    assert_eq!(r[2], 0);
}

#[test]
fn pm4_ib_uploads_satin_root_and_dispatches_gfx1151_kernel() {
    let mut gpu = Gpu::new();
    let res = sex_gpu_amd_accel::mes::MesResources::linux_gc11_5(GC, MMHUB, OSSSYS, 1);
    let mut m = run(&mut gpu, |bar, ram, bell| {
        Mes::bring_up(bar, ram, bell, &mut NoDelay, GC, MES_START, MEM, &res).unwrap()
    });
    let mut q = run(&mut gpu, |bar, ram, bell| {
        compute::first_queue(&mut m, bar, ram, bell, &mut NoDelay, GC, CQ_RING, CQ_MQD, CQ_EOP).unwrap()
    });

    const CODE: u64 = 0xA100_0000;
    const ROOT: u64 = 0xA200_0000;
    const IB: u64 = 0xA300_0000;

    // Minimal valid gfx1151 Wave32 kernel (`s_endpgm` + `s_code_end` padding).
    let rsrc = compute::rsrc::gfx1151_wave32(4, 512, 2, 0b001, 0, true);
    let mut root_table = [0u32; 16];
    root_table[0] = 4; // num_groups.x
    root_table[1] = 1;
    root_table[2] = 1;
    root_table[4] = 256; // push constant n

    run(&mut gpu, |_, ram, bell| {
        ram.write_u32(CODE, 0xbfb0_0000); // s_endpgm
        let mut ib = [0u32; 128];
        let n = {
            let mut p = Pm4::new(&mut ib);
            p.write_mem(ROOT, &root_table).unwrap();
            p.mem_sync().unwrap();
            let ud = [ROOT as u32, (ROOT >> 32) as u32];
            let k = Dispatch {
                code: CODE,
                rsrc,
                threads: [64, 1, 1],
                groups: [4, 1, 1],
                user_data: &ud,
                wave32: true,
            };
            compute::emit_dispatch(&mut p, GC, &k).unwrap();
            p.len()
        };
        for (i, w) in ib[..n].iter().enumerate() {
            ram.write_u32(IB + i as u64 * 4, *w);
        }
        q.run_ib(ram, bell, IB, n as u32, FENCE, 99).unwrap();
        wait_fence(ram, &mut NoDelay, FENCE, 99, 10, 1).unwrap();
        assert_eq!(ram.read_u32(ROOT), 4);
        assert_eq!(ram.read_u32(ROOT + 16), 256);
    });

    let a = |r: (usize, u32)| GC.abs(r.0, r.1);
    assert_eq!(gpu.sh.get(&a(compute::reg::COMPUTE_PGM_RSRC1)), Some(&rsrc[0]));
    assert_eq!(gpu.sh.get(&a(compute::reg::COMPUTE_PGM_RSRC2)), Some(&rsrc[1]));
    assert_eq!(gpu.sh.get(&a(compute::reg::COMPUTE_PGM_RSRC3)), Some(&rsrc[2]));
    assert_eq!(
        gpu.dispatches,
        vec![(CODE, [4, 1, 1], [64, 1, 1], [ROOT as u32, (ROOT >> 32) as u32], true)]
    );
    assert!(gpu.unknown.is_empty(), "{:?}", gpu.unknown);
}
