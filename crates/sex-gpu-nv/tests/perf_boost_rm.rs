// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Host unit tests for MW11-B R535 GSP-RM perf boost, AC power state, P-state,
//! and pointer-free `CLK_GET_INFO_V2` telemetry controls.

use sex_gpu_nv::boot::{Memory, Sizes};
use sex_gpu_nv::msgq::{
    self, ELEM_HDR, MAX_MSG, MAX_RPC_PAYLOAD, PAGE, RPC_HDR, RPC_HEADER_VERSION, RPC_SIGNATURE,
};
use sex_gpu_nv::regs::{self, falcon as F};
use sex_gpu_nv::rm::{
    self, ClockTelemetry, Session, CLIENT, CLK_DOMAIN_GPC2CLK, CLK_DOMAIN_GPCCLK, CLK_DOMAIN_MCLK,
    CLK_GET_INFO_V2_ENTRY_SIZE, CLK_GET_INFO_V2_HEADER_SIZE, CLK_GET_INFO_V2_MAX_ENTRIES,
    CLK_GET_INFO_V2_SIZE, CMD_CLK_GET_INFO_V2, CMD_INTERNAL_PERF_BOOST_SET_2X,
    CMD_PERF_GET_CURRENT_PSTATE, CMD_PERF_SET_AUX_POWER_STATE, CMD_PERF_SET_POWERSTATE,
    CONTROL_HDR, FN_GSP_RM_CONTROL, PERF_AUX_POWER_STATE_COUNT, PERF_AUX_POWER_STATE_P0,
    PERF_AUX_POWER_STATE_P4, PERF_BOOST_DURATION_INFINITE, PERF_BOOST_FLAG_BOOST_TO_MAX,
    PERF_BOOST_FLAG_CUDA, PERF_GET_CURRENT_PSTATE_SIZE, PERF_POWER_SOURCE_AC,
    PERF_POWER_SOURCE_BATTERY, PERF_PSTATES_P0, PERF_PSTATES_P8, PERF_SET_AUX_POWER_STATE_SIZE,
    PERF_SET_POWERSTATE_SIZE, SUBDEVICE,
};
use sex_gpu_nv::{Clock, Error, Mmio};

fn r32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}

fn w32(b: &mut [u8], o: usize, v: u32) {
    b[o..o + 4].copy_from_slice(&v.to_le_bytes());
}

#[test]
fn rm_command_ids_and_struct_sizes_match_r535_abi() {
    assert_eq!(CMD_INTERNAL_PERF_BOOST_SET_2X, 0x2080_0a9a);
    assert_eq!(PERF_BOOST_FLAG_BOOST_TO_MAX | PERF_BOOST_FLAG_CUDA, 0x12);

    assert_eq!(CMD_PERF_SET_AUX_POWER_STATE, 0x2080_2092);
    assert_eq!(PERF_SET_AUX_POWER_STATE_SIZE, 4);
    assert_eq!(PERF_AUX_POWER_STATE_P0, 0);

    assert_eq!(CMD_PERF_SET_POWERSTATE, 0x2080_205b);
    assert_eq!(PERF_SET_POWERSTATE_SIZE, 4);
    assert_eq!(PERF_POWER_SOURCE_AC, 0);
    assert_eq!(PERF_POWER_SOURCE_BATTERY, 1);

    assert_eq!(CMD_PERF_GET_CURRENT_PSTATE, 0x2080_2068);
    assert_eq!(PERF_GET_CURRENT_PSTATE_SIZE, 4);

    // Pointer-free flat inline array: 8-byte header + 32 * 48-byte entries = 1544 B (0x608).
    assert_eq!(CMD_CLK_GET_INFO_V2, 0x2080_9004);
    assert_eq!(CLK_GET_INFO_V2_HEADER_SIZE, 8);
    assert_eq!(CLK_GET_INFO_V2_MAX_ENTRIES, 32);
    assert_eq!(CLK_GET_INFO_V2_ENTRY_SIZE, 48);
    assert_eq!(CLK_GET_INFO_V2_SIZE, 1544);
    assert!(CONTROL_HDR + CLK_GET_INFO_V2_SIZE <= MAX_RPC_PAYLOAD);
}

#[test]
fn perf_aux_and_power_source_serialization() {
    assert_eq!(rm::perf_aux_power_state_params(PERF_AUX_POWER_STATE_P0), Ok([0, 0, 0, 0]));
    assert_eq!(rm::perf_aux_power_state_params(PERF_AUX_POWER_STATE_P4), Ok([4, 0, 0, 0]));
    assert_eq!(
        rm::perf_aux_power_state_params(PERF_AUX_POWER_STATE_COUNT),
        Err(Error::Rm { what: CMD_PERF_SET_AUX_POWER_STATE, status: 0x1f })
    );

    assert_eq!(rm::perf_power_state_params(PERF_POWER_SOURCE_AC), Ok([0, 0, 0, 0]));
    assert_eq!(rm::perf_power_state_params(PERF_POWER_SOURCE_BATTERY), Ok([1, 0, 0, 0]));
    assert_eq!(
        rm::perf_power_state_params(2),
        Err(Error::Rm { what: CMD_PERF_SET_POWERSTATE, status: 0x1f })
    );

    // BOOST_TO_MAX | CUDA (0x12) with infinite duration.
    let boost = rm::perf_boost_params(
        PERF_BOOST_FLAG_BOOST_TO_MAX | PERF_BOOST_FLAG_CUDA,
        PERF_BOOST_DURATION_INFINITE,
    )
    .unwrap();
    assert_eq!(boost, [0x12, 0x00, 0x00, 0x00, 0xff, 0xff, 0xff, 0xff]);
}

#[test]
fn pstate_bitmask_decoding() {
    assert_eq!(rm::decode_pstate_mask(PERF_PSTATES_P0), Some(0));
    assert_eq!(rm::decode_pstate_mask(1 << 2), Some(2));
    assert_eq!(rm::decode_pstate_mask(PERF_PSTATES_P8), Some(8));
    assert_eq!(rm::decode_pstate_mask(1 << 15), Some(15));
    // Zero, multi-bit, and out-of-range bits must decode as None.
    assert_eq!(rm::decode_pstate_mask(0), None);
    assert_eq!(rm::decode_pstate_mask(PERF_PSTATES_P0 | PERF_PSTATES_P8), None);
    assert_eq!(rm::decode_pstate_mask(1 << 16), None);
    assert_eq!(rm::decode_pstate_mask(0xffff_ffff), None);
}

#[test]
fn clk_get_info_v2_flat_payload_has_zero_pointers_and_round_trips() {
    let mut buf = [0xaau8; CLK_GET_INFO_V2_SIZE];
    rm::write_clk_get_info_v2_request(&mut buf, &[CLK_DOMAIN_GPCCLK, CLK_DOMAIN_GPC2CLK, CLK_DOMAIN_MCLK])
        .unwrap();

    // Header: flags=0 at +0, count=3 at +4.
    assert_eq!(r32(&buf, 0), 0);
    assert_eq!(r32(&buf, 4), 3);

    // Inline domain selectors at 8 + i*48 + 4; no host pointers anywhere in the payload.
    assert_eq!(r32(&buf, 8 + 4), CLK_DOMAIN_GPCCLK);
    assert_eq!(r32(&buf, 8 + 48 + 4), CLK_DOMAIN_GPC2CLK);
    assert_eq!(r32(&buf, 8 + 96 + 4), CLK_DOMAIN_MCLK);
    assert!(buf[8 + 3 * 48..].iter().all(|&b| b == 0));

    // Simulate GSP-RM writing actual frequencies (kHz) at entry + 8.
    w32(&mut buf, 8 + 8, 1_710_000); // GPCCLK = 1710 MHz
    w32(&mut buf, 8 + 48 + 8, 3_420_000); // GPC2CLK = 3420 MHz (2x)
    w32(&mut buf, 8 + 96 + 8, 7_001_000); // MCLK = 7001 MHz

    let parsed = rm::parse_clk_get_info_v2_reply(&buf).unwrap();
    assert_eq!(
        parsed,
        ClockTelemetry { gpc_khz: 1_710_000, gpc2_khz: 3_420_000, mclk_khz: 7_001_000 }
    );
    assert_eq!(parsed.graphics_khz(), 1_710_000);
    assert_eq!(parsed.graphics_mhz(), 1710);
    assert_eq!(parsed.mclk_mhz(), 7001);

    // Fallback to GPC2CLK / 2 when GPCCLK is 0.
    w32(&mut buf, 8 + 8, 0);
    let fallback = rm::parse_clk_get_info_v2_reply(&buf).unwrap();
    assert_eq!(fallback.graphics_khz(), 1_710_000);
    assert_eq!(fallback.graphics_mhz(), 1710);

    // Reject empty, oversized, and wrong-sized buffers.
    assert!(rm::write_clk_get_info_v2_request(&mut buf, &[]).is_err());
    assert!(rm::write_clk_get_info_v2_request(&mut buf[..16], &[CLK_DOMAIN_GPCCLK]).is_err());
    assert!(rm::parse_clk_get_info_v2_reply(&buf[..16]).is_err());
    w32(&mut buf, 4, (CLK_GET_INFO_V2_MAX_ENTRIES + 1) as u32);
    assert!(rm::parse_clk_get_info_v2_reply(&buf).is_err());
}

fn gsp_write_msg(
    shm: &mut [u8],
    l: msgq::SharedLayout,
    slot: u32,
    function: u32,
    result: u32,
    seq: u32,
    payload: &[u8],
) -> u32 {
    let rpc_len = RPC_HDR + payload.len();
    let len = (ELEM_HDR + rpc_len).div_ceil(PAGE) * PAGE;
    let pages = (len / PAGE) as u32;
    let mut elem = vec![0u8; len];
    w32(&mut elem, 40, pages);
    w32(&mut elem, ELEM_HDR, RPC_HEADER_VERSION);
    w32(&mut elem, ELEM_HDR + 4, RPC_SIGNATURE);
    w32(&mut elem, ELEM_HDR + 8, rpc_len as u32);
    w32(&mut elem, ELEM_HDR + 12, function);
    w32(&mut elem, ELEM_HDR + 16, result);
    w32(&mut elem, ELEM_HDR + 24, seq);
    elem[ELEM_HDR + RPC_HDR..ELEM_HDR + rpc_len].copy_from_slice(payload);
    let mut w = slot % msgq::ENTRIES;
    for p in 0..pages as usize {
        let at = l.msgq_off + PAGE + w as usize * PAGE;
        shm[at..at + PAGE].copy_from_slice(&elem[p * PAGE..(p + 1) * PAGE]);
        w = (w + 1) % msgq::ENTRIES;
    }
    w32(shm, l.msgq_off + 16, w);
    w
}

struct GspPerfTelemetrySim {
    shm_ptr: *mut u8,
    shm_len: usize,
    cmd_read: u32,
    msg_slot: u32,
    seen_cmds: Vec<u32>,
}

impl Mmio for GspPerfTelemetrySim {
    fn read(&mut self, _: u32) -> u32 { 0 }
    fn write(&mut self, addr: u32, _: u32) {
        if addr != regs::GSP_BASE + F::QUEUE_HEAD0 {
            return;
        }
        let shm = unsafe { core::slice::from_raw_parts_mut(self.shm_ptr, self.shm_len) };
        let l = msgq::shared_layout();
        let write = r32(shm, l.cmdq_off + 16) % msgq::ENTRIES;
        while self.cmd_read != write {
            let first_at = l.cmdq_off + PAGE + (self.cmd_read % msgq::ENTRIES) as usize * PAGE;
            let pages = r32(shm, first_at + 40).max(1);
            let mut elem = vec![0u8; pages as usize * PAGE];
            for p in 0..pages as usize {
                let slot = ((self.cmd_read + p as u32) % msgq::ENTRIES) as usize;
                let at = l.cmdq_off + PAGE + slot * PAGE;
                elem[p * PAGE..(p + 1) * PAGE].copy_from_slice(&shm[at..at + PAGE]);
            }
            self.cmd_read = (self.cmd_read + pages) % msgq::ENTRIES;
            w32(shm, l.msgq_off + 32, self.cmd_read); // RX_READ_PTR for cmdq

            let rpc_len = r32(&elem, ELEM_HDR + 8) as usize;
            let func = r32(&elem, ELEM_HDR + 12);
            let seq = r32(&elem, ELEM_HDR + 24);
            let req = &elem[ELEM_HDR + RPC_HDR..ELEM_HDR + rpc_len];
            let mut reply = req.to_vec();
            if func == FN_GSP_RM_CONTROL && reply.len() >= CONTROL_HDR {
                assert_eq!(r32(&reply, 0), CLIENT);
                assert_eq!(r32(&reply, 4), SUBDEVICE);
                let cmd = r32(&reply, 8);
                self.seen_cmds.push(cmd);
                w32(&mut reply, 12, 0); // NV_OK
                match cmd {
                    CMD_PERF_GET_CURRENT_PSTATE => {
                        w32(&mut reply, CONTROL_HDR, PERF_PSTATES_P0);
                    }
                    CMD_CLK_GET_INFO_V2 => {
                        let count = r32(&reply, CONTROL_HDR + 4) as usize;
                        for i in 0..count {
                            let entry = CONTROL_HDR
                                + CLK_GET_INFO_V2_HEADER_SIZE
                                + i * CLK_GET_INFO_V2_ENTRY_SIZE;
                            let dom = r32(&reply, entry + 4);
                            let freq = match dom {
                                CLK_DOMAIN_GPCCLK => 1_770_000,
                                CLK_DOMAIN_GPC2CLK => 3_540_000,
                                CLK_DOMAIN_MCLK => 7_001_000,
                                _ => 0,
                            };
                            w32(&mut reply, entry + 8, freq);
                        }
                    }
                    _ => {}
                }
            }
            self.msg_slot = gsp_write_msg(shm, l, self.msg_slot, func, 0, seq, &reply);
        }
    }
}

struct DummyClock;
impl Clock for DummyClock {
    fn delay_us(&mut self, _: u32) {}
}

#[test]
fn session_round_trip_aux_power_boost_pstate_and_clocks() {
    let l = msgq::shared_layout();
    let sizes = Sizes {
        booter: PAGE,
        rm_image: PAGE,
        radix3_l2: PAGE,
        signature: PAGE,
        bootloader: PAGE,
        shm: l.total,
        fwsec_max: PAGE,
    };
    let mut pool = vec![0u8; sizes.total()];
    let mut scratch = vec![0u8; 2 * MAX_MSG];
    let mut mem = Memory::carve(&mut pool, 0x1000_0000, &sizes, &mut scratch).unwrap();
    msgq::init_shared(&mut mem.shm).unwrap();

    let mut sim = GspPerfTelemetrySim {
        shm_ptr: mem.shm.cpu.as_mut_ptr(),
        shm_len: mem.shm.cpu.len(),
        cmd_read: 0,
        msg_slot: 0,
        seen_cmds: Vec::new(),
    };
    let mut clk = DummyClock;
    let mut session = Session::new(&mut mem, 0, 0);
    session.polls = 10;

    session.set_aux_power_state(&mut sim, &mut clk, PERF_AUX_POWER_STATE_P0).unwrap();
    session.set_perf_power_state(&mut sim, &mut clk, PERF_POWER_SOURCE_AC).unwrap();
    session
        .set_perf_boost(
            &mut sim,
            &mut clk,
            PERF_BOOST_FLAG_BOOST_TO_MAX | PERF_BOOST_FLAG_CUDA,
            PERF_BOOST_DURATION_INFINITE,
        )
        .unwrap();
    let (mask, pstate) = session.current_pstate(&mut sim, &mut clk).unwrap();
    assert_eq!(mask, PERF_PSTATES_P0);
    assert_eq!(pstate, Some(0));

    let clocks = session.query_clocks(&mut sim, &mut clk).unwrap();
    assert_eq!(clocks.graphics_mhz(), 1770);
    assert_eq!(clocks.mclk_mhz(), 7001);

    assert_eq!(
        sim.seen_cmds,
        vec![
            CMD_PERF_SET_AUX_POWER_STATE,
            CMD_PERF_SET_POWERSTATE,
            CMD_INTERNAL_PERF_BOOST_SET_2X,
            CMD_PERF_GET_CURRENT_PSTATE,
            CMD_CLK_GET_INFO_V2,
        ]
    );
}
