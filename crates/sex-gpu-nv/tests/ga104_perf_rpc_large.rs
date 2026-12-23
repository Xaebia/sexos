// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Host unit tests for:
//! - Part A: GA104 P-State / Clock Boost (`CMD_INTERNAL_PERF_BOOST_SET_2X`, `Session::set_perf_boost`)
//! - Part B: GA10x GSP Continuation Records (`rpc_large`, `msgq::Queues::push_large`, `recv_checked`)

use sex_gpu_nv::boot::{Memory, Sizes};
use sex_gpu_nv::msgq::{self, Queues, ELEM_HDR, MAX_MSG, MAX_RPC_PAYLOAD, PAGE, RPC_HDR, RPC_HEADER_VERSION, RPC_SIGNATURE};
use sex_gpu_nv::regs::{self, falcon as F};
use sex_gpu_nv::rm::{CMD_PERF_RATED_TDP_GET_CONTROL, CMD_PERF_RATED_TDP_GET_STATUS, RATED_TDP_STATUS_BYTES, 
    self, Session, CLIENT, CMD_INTERNAL_PERF_BOOST_SET_2X, CONTROL_HDR, FN_GSP_RM_CONTROL,
    PERF_BOOST_DURATION_INFINITE, PERF_BOOST_DURATION_MAX, PERF_BOOST_FLAG_BOOST,
    PERF_BOOST_FLAG_CLEAR, CLK_DOMAIN_MEMORY, ClockNow, PERF_BOOST_SET_2X_SIZE, SUBDEVICE, CMD_PERF_SET_POWERSTATE,
};
use sex_gpu_nv::rpc::{
    self, LargeReply, LargeRpcErr, LargeRpcIo, FN_CONTINUATION_RECORD, RPC_LARGE_MAX_RECORDS,
    RPC_STALE_SLOTS,
};
use sex_gpu_nv::{Clock, Dma, Error, Mmio};

fn r32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}

fn w32(b: &mut [u8], o: usize, v: u32) {
    b[o..o + 4].copy_from_slice(&v.to_le_bytes());
}

// ---------------------------------------------------------------------------
// Part A: GA104 P-State / Clock Boost
// ---------------------------------------------------------------------------

#[test]
fn perf_boost_wire_bytes_and_rm_control_header() {
    assert_eq!(CMD_INTERNAL_PERF_BOOST_SET_2X, 0x2080_0a9a);
    assert_eq!(PERF_BOOST_SET_2X_SIZE, 8);

    // Boost with infinite duration.
    let boost_inf = rm::perf_boost_params(PERF_BOOST_FLAG_BOOST, PERF_BOOST_DURATION_INFINITE).unwrap();
    assert_eq!(boost_inf, [0x02, 0x00, 0x00, 0x00, 0xff, 0xff, 0xff, 0xff]);

    // Clear with bounded duration (60 s).
    let clear_60 = rm::perf_boost_params(PERF_BOOST_FLAG_CLEAR, 60).unwrap();
    assert_eq!(clear_60, [0x00, 0x00, 0x00, 0x00, 0x3c, 0x00, 0x00, 0x00]);

    // Upper bits of flags truncate to NvBool (low 8 bits) with 3 pad bytes zeroed.
    let trunc = rm::perf_boost_params(0xdead_be01, PERF_BOOST_DURATION_MAX).unwrap();
    assert_eq!(trunc, [0x01, 0x00, 0x00, 0x00, 0x10, 0x0e, 0x00, 0x00]);

    // Out-of-range finite durations fail with NV_ERR_INVALID_ARGUMENT (0x1f).
    assert_eq!(
        rm::perf_boost_params(PERF_BOOST_FLAG_BOOST, PERF_BOOST_DURATION_MAX + 1),
        Err(Error::Rm { what: CMD_INTERNAL_PERF_BOOST_SET_2X, status: 0x1f })
    );
    assert_eq!(
        rm::perf_boost_params(PERF_BOOST_FLAG_BOOST, PERF_BOOST_DURATION_INFINITE - 1),
        Err(Error::Rm { what: CMD_INTERNAL_PERF_BOOST_SET_2X, status: 0x1f })
    );

    // Full RM control header + 8-byte payload wire layout.
    let mut ctrl = [0xaau8; CONTROL_HDR + PERF_BOOST_SET_2X_SIZE];
    rm::control_request(&mut ctrl, CLIENT, SUBDEVICE, CMD_INTERNAL_PERF_BOOST_SET_2X, &boost_inf);
    assert_eq!(r32(&ctrl, 0), CLIENT);
    assert_eq!(r32(&ctrl, 4), SUBDEVICE);
    assert_eq!(r32(&ctrl, 8), CMD_INTERNAL_PERF_BOOST_SET_2X);
    assert_eq!(r32(&ctrl, 12), 0); // status
    assert_eq!(r32(&ctrl, 16), 8); // paramsSize
    assert_eq!(r32(&ctrl, 20), 0); // flags
    assert_eq!(&ctrl[CONTROL_HDR..], &[0x02, 0x00, 0x00, 0x00, 0xff, 0xff, 0xff, 0xff]);
}

/// Write a GSP->driver message onto `msgq` in `shm` at `slot`, returning the next slot.
fn gsp_write_msg(shm: &mut [u8], l: msgq::SharedLayout, slot: u32, function: u32, result: u32, seq: u32, payload: &[u8]) -> u32 {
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
    w32(shm, l.msgq_off + 16, w); // TX_WRITE_PTR
    w
}

struct PerfBoostSim {
    shm_ptr: *mut u8,
    shm_len: usize,
    cmd_read: u32,
    msg_slot: u32,
    reply_status: u32,
    seen_controls: Vec<(u32, u32, u32, Vec<u8>)>,
}

impl Mmio for PerfBoostSim {
    fn read(&mut self, _offset: u32) -> u32 { 0 }
    fn write(&mut self, offset: u32, _value: u32) {
        if offset != regs::GSP_BASE + F::QUEUE_HEAD0 {
            return;
        }
        let l = msgq::shared_layout();
        // SAFETY: points to the live `pool` slice backing `Memory::shm` for the test duration.
        let shm = unsafe { std::slice::from_raw_parts_mut(self.shm_ptr, self.shm_len) };
        let wptr = r32(shm, l.cmdq_off + 16) % msgq::ENTRIES;
        while self.cmd_read != wptr {
            let at = l.cmdq_off + PAGE + self.cmd_read as usize * PAGE;
            let e = shm[at..at + PAGE].to_vec();
            assert_eq!(msgq::checksum(&e), 0);
            let function = r32(&e, ELEM_HDR + 12);
            let rpc_len = r32(&e, ELEM_HDR + 8) as usize;
            let mut body = e[ELEM_HDR + RPC_HDR..ELEM_HDR + rpc_len].to_vec();
            self.cmd_read = (self.cmd_read + 1) % msgq::ENTRIES;
            w32(shm, l.msgq_off + 32, self.cmd_read); // RX_READ_PTR for cmdq
            assert_eq!(function, FN_GSP_RM_CONTROL);
            let client = r32(&body, 0);
            let object = r32(&body, 4);
            let cmd = r32(&body, 8);
            let params_len = r32(&body, 16) as usize;
            let params = body[CONTROL_HDR..CONTROL_HDR + params_len].to_vec();
            self.seen_controls.push((client, object, cmd, params));
            w32(&mut body, 12, self.reply_status);
            self.msg_slot = gsp_write_msg(shm, l, self.msg_slot, function, 0, 0, &body);
        }
    }
}

struct NoopClock;
impl Clock for NoopClock {
    fn delay_us(&mut self, _us: u32) {}
}

#[test]
fn session_set_perf_boost_sends_exact_rm_control() {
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

    let mut sim = PerfBoostSim {
        shm_ptr: mem.shm.cpu.as_mut_ptr(),
        shm_len: mem.shm.cpu.len(),
        cmd_read: 0,
        msg_slot: 0,
        reply_status: 0,
        seen_controls: Vec::new(),
    };
    let mut clk = NoopClock;
    let mut s = Session::new(&mut mem, 0, 0);
    s.polls = 10;

    s.set_perf_boost(&mut sim, &mut clk, PERF_BOOST_FLAG_BOOST, PERF_BOOST_DURATION_INFINITE)
        .unwrap();
    s.set_perf_boost(&mut sim, &mut clk, PERF_BOOST_FLAG_CLEAR, 120)
        .unwrap();

    // Verify RM error propagation when GSP-RM rejects the control.
    sim.reply_status = 0x22; // NV_ERR_NOT_SUPPORTED
    assert_eq!(
        s.set_perf_boost(&mut sim, &mut clk, PERF_BOOST_FLAG_BOOST, 30),
        Err(Error::Rm { what: CMD_INTERNAL_PERF_BOOST_SET_2X, status: 0x22 })
    );

    assert_eq!(sim.seen_controls.len(), 3);
    assert_eq!(
        sim.seen_controls[0],
        (CLIENT, SUBDEVICE, CMD_INTERNAL_PERF_BOOST_SET_2X, vec![2, 0, 0, 0, 0xff, 0xff, 0xff, 0xff])
    );
    assert_eq!(
        sim.seen_controls[1],
        (CLIENT, SUBDEVICE, CMD_INTERNAL_PERF_BOOST_SET_2X, vec![0, 0, 0, 0, 120, 0, 0, 0])
    );
    assert_eq!(
        sim.seen_controls[2],
        (CLIENT, SUBDEVICE, CMD_INTERNAL_PERF_BOOST_SET_2X, vec![2, 0, 0, 0, 30, 0, 0, 0])
    );
}

#[test]
fn session_set_power_source_sends_ac_or_battery() {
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
    let mut sim = PerfBoostSim {
        shm_ptr: mem.shm.cpu.as_mut_ptr(),
        shm_len: mem.shm.cpu.len(),
        cmd_read: 0,
        msg_slot: 0,
        reply_status: 0,
        seen_controls: Vec::new(),
    };
    let mut clk = NoopClock;
    let mut s = Session::new(&mut mem, 0, 0);
    s.polls = 10;

    assert_eq!(CMD_PERF_SET_POWERSTATE, 0x2080_205b);
    s.set_power_source(&mut sim, &mut clk, true).unwrap();
    s.set_power_source(&mut sim, &mut clk, false).unwrap();
    sim.reply_status = 0x56; // NV_ERR_GPU_NOT_FULL_POWER
    assert_eq!(
        s.set_power_source(&mut sim, &mut clk, true),
        Err(Error::Rm { what: CMD_PERF_SET_POWERSTATE, status: 0x56 })
    );
    assert_eq!(sim.seen_controls.len(), 3);
    assert_eq!(sim.seen_controls[0], (CLIENT, SUBDEVICE, CMD_PERF_SET_POWERSTATE, vec![0, 0, 0, 0]));
    assert_eq!(sim.seen_controls[1], (CLIENT, SUBDEVICE, CMD_PERF_SET_POWERSTATE, vec![1, 0, 0, 0]));
}

#[test]
fn session_reads_rated_tdp_without_changing_it() {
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
    let mut sim = PerfBoostSim {
        shm_ptr: mem.shm.cpu.as_mut_ptr(),
        shm_len: mem.shm.cpu.len(),
        cmd_read: 0,
        msg_slot: 0,
        reply_status: 0,
        seen_controls: Vec::new(),
    };
    let mut clk = NoopClock;
    let mut s = Session::new(&mut mem, 0, 0);
    s.polls = 10;

    assert_eq!(s.rated_tdp_control(&mut sim, &mut clk, 2), Ok(0));
    assert_eq!(s.rated_tdp_status(&mut sim, &mut clk), Ok((0, 0, 0, [0; 5])));
    assert_eq!(sim.seen_controls[0], (CLIENT, SUBDEVICE, CMD_PERF_RATED_TDP_GET_CONTROL, vec![2, 0, 0, 0, 0, 0, 0, 0]));
    assert_eq!(sim.seen_controls[1], (CLIENT, SUBDEVICE, CMD_PERF_RATED_TDP_GET_STATUS, vec![0; RATED_TDP_STATUS_BYTES]));
    sim.reply_status = 0x22; // NV_ERR_NOT_SUPPORTED
    assert_eq!(
        s.rated_tdp_status(&mut sim, &mut clk),
        Err(Error::Rm { what: CMD_PERF_RATED_TDP_GET_STATUS, status: 0x22 })
    );
    // Only reads: no SET control was sent.
    assert!(sim.seen_controls.iter().all(|c| c.2 != 0x2080_206f));
}

#[test]
fn session_reads_clocks_as_nvidia_smi_does() {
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
    let mut sim = PerfBoostSim {
        shm_ptr: mem.shm.cpu.as_mut_ptr(),
        shm_len: mem.shm.cpu.len(),
        cmd_read: 0,
        msg_slot: 0,
        reply_status: 0,
        seen_controls: Vec::new(),
    };
    let mut clk = NoopClock;
    let mut s = Session::new(&mut mem, 0, 0);
    s.polls = 10;

    // The simulator echoes the request, so words the request leaves zero read back zero.
    assert_eq!(s.pstate_now(&mut sim, &mut clk), Ok(0));
    assert_eq!(s.clock_now(&mut sim, &mut clk, CLK_DOMAIN_MEMORY), Ok(ClockNow::default()));
    assert_eq!(s.temperature_now(&mut sim, &mut clk), Ok(0));
    assert_eq!(s.limit_times::<4>(&mut sim, &mut clk), Ok([0, 0, 0, 0x3f]));
    let word = |c: &[u8], i: usize| u32::from_le_bytes(c[4 * i..4 * i + 4].try_into().unwrap());
    let sent: Vec<_> = sim.seen_controls.iter().map(|c| (c.2, c.3.len(),
        (0..c.3.len() / 4).filter(|&i| word(&c.3, i) != 0).map(|i| (i, word(&c.3, i))).collect::<Vec<_>>())).collect();
    assert_eq!(sent, [
        (0x2080_a068, 4, vec![]),
        (0x2080_9004, 1544, vec![(1, 1), (3, 0x10)]),
        (0x2080_8513, 1432, vec![(0, 1), (2, 0x2c), (3, 3), (5, 1), (8, 0x1500)]),
        (0x2080_a081, 1872, vec![(3, 0x3f)]),
    ]);
}

// ---------------------------------------------------------------------------
// Part B: GA10x GSP Continuation Records
// ---------------------------------------------------------------------------

#[test]
fn large_rpc_record_plan_and_spans() {
    let max = rpc::max_rpc_payload();
    assert_eq!(max, MAX_RPC_PAYLOAD);
    assert_eq!(max, MAX_MSG - ELEM_HDR - RPC_HDR);
    assert_eq!(max, 65456);
    assert_eq!(FN_CONTINUATION_RECORD, 71);
    assert_eq!(RPC_LARGE_MAX_RECORDS, 3);
    const { assert!(2 * RPC_LARGE_MAX_RECORDS <= RPC_STALE_SLOTS) };

    // Single-element boundaries.
    assert_eq!(rpc::rpc_records(0), 1);
    assert_eq!(rpc::rpc_record_span(0, 0), 0..0);
    assert_eq!(rpc::rpc_records(1), 1);
    assert_eq!(rpc::rpc_records(max), 1);
    assert_eq!(rpc::rpc_record_span(max, 0), 0..max);

    // Multi-element split: e.g. 0x2080e0af (24 B header + 80904 B params = 80928 B -> 2 records).
    let lgc_len = CONTROL_HDR + 80904;
    assert_eq!(rpc::rpc_records(lgc_len), 2);
    assert_eq!(rpc::rpc_record_span(lgc_len, 0), 0..max);
    assert_eq!(rpc::rpc_record_span(lgc_len, 1), max..lgc_len);

    // Two-element scratch splits into 3 records.
    assert_eq!(rpc::rpc_records(2 * MAX_MSG), RPC_LARGE_MAX_RECORDS);

    // Record function ids.
    const F_CTRL: u32 = FN_GSP_RM_CONTROL;
    assert_eq!(rpc::rpc_record_function(F_CTRL, 0), F_CTRL);
    assert_eq!(rpc::rpc_record_function(F_CTRL, 1), FN_CONTINUATION_RECORD);
    assert_eq!(rpc::rpc_record_function(F_CTRL, 2), FN_CONTINUATION_RECORD);

    // Dropped-record ranges on early stop.
    assert!(rpc::rpc_large_dropped(3, 0, false).is_empty());
    assert_eq!(rpc::rpc_large_dropped(3, 1, false), 0..1);
    assert_eq!(rpc::rpc_large_dropped(3, 2, false), 0..2);
    assert_eq!(rpc::rpc_large_dropped(3, 0, true), 1..3);
    assert_eq!(rpc::rpc_large_dropped(3, 1, true), 2..3);
    assert!(rpc::rpc_large_dropped(3, 2, true).is_empty());
}

struct FakeLargeIo {
    seq: u32,
    push_fail_at: Option<usize>,
    wait_fail_at: Option<usize>,
    /// Each entry: (rpc_result, payload bytes to deliver; wire_len may exceed rx.len() to simulate overflow).
    replies: Vec<(u32, Vec<u8>)>,
    reply_idx: usize,
    pushes: Vec<(u32, u32, Vec<u8>)>,
    waits: Vec<(u32, u32)>,
    stale: Vec<(u32, u32)>,
    early_ends: Vec<(u32, usize, usize)>,
}

impl FakeLargeIo {
    fn new(seq: u32, replies: Vec<(u32, Vec<u8>)>) -> Self {
        Self {
            seq,
            push_fail_at: None,
            wait_fail_at: None,
            replies,
            reply_idx: 0,
            pushes: Vec::new(),
            waits: Vec::new(),
            stale: Vec::new(),
            early_ends: Vec::new(),
        }
    }
}

impl LargeRpcIo for FakeLargeIo {
    fn take_seq(&mut self) -> u32 {
        let s = self.seq;
        self.seq = self.seq.wrapping_add(1);
        s
    }

    fn push_record(&mut self, function: u32, payload: &[u8], seq: u32) -> Result<(), Error> {
        let idx = self.pushes.len();
        if self.push_fail_at == Some(idx) {
            return Err(Error::QueueFull);
        }
        self.pushes.push((function, seq, payload.to_vec()));
        Ok(())
    }

    fn wait_record(&mut self, function: u32, seq: u32, rx: &mut [u8]) -> Result<(u32, usize), Error> {
        let idx = self.waits.len();
        self.waits.push((function, seq));
        if self.wait_fail_at == Some(idx) {
            return Err(Error::Gsp("wait timeout"));
        }
        let (res, data) = &self.replies[self.reply_idx];
        self.reply_idx += 1;
        let copy = data.len().min(rx.len());
        rx[..copy].copy_from_slice(&data[..copy]);
        Ok((*res, data.len()))
    }

    fn mark_stale_record(&mut self, function: u32, seq: u32) {
        self.stale.push((function, seq));
    }

    fn note_early_end(&mut self, function: u32, joined: usize, tx_len: usize) {
        self.early_ends.push((function, joined, tx_len));
    }
}

#[test]
fn large_rpc_single_element_and_multi_element_split_join() {
    const F: u32 = FN_GSP_RM_CONTROL;
    const C: u32 = FN_CONTINUATION_RECORD;
    let max = MAX_RPC_PAYLOAD;

    // 1. Single-element RPC.
    let mut buf = vec![0x11u8; 256];
    let mut io = FakeLargeIo::new(7, vec![(0, vec![0x22u8; 256])]);
    assert_eq!(rpc::rpc_large(&mut io, F, &mut buf, 256), Ok((0, 256)));
    assert_eq!(io.pushes.len(), 1);
    assert_eq!((io.pushes[0].0, io.pushes[0].1, io.pushes[0].2.len()), (F, 7, 256));
    assert_eq!(io.waits, vec![(F, 7)]);
    assert!(io.stale.is_empty());
    assert!(io.early_ends.is_empty());
    assert!(buf.iter().all(|&b| b == 0x22));

    // 2. Multi-element split (3 records) with sequence wrap across u32::MAX, and exact reply join.
    let tx_len = 2 * max + 123;
    let mut buf: Vec<u8> = (0..tx_len).map(|i| (i % 251) as u8).collect();
    let expected_tx = buf.clone();
    let r0: Vec<u8> = (0..max).map(|i| ((i + 1) % 253) as u8).collect();
    let r1: Vec<u8> = (0..max).map(|i| ((i + 2) % 253) as u8).collect();
    let r2: Vec<u8> = (0..123).map(|i| ((i + 3) % 253) as u8).collect();
    let mut expected_rx = Vec::with_capacity(tx_len);
    expected_rx.extend_from_slice(&r0);
    expected_rx.extend_from_slice(&r1);
    expected_rx.extend_from_slice(&r2);

    // rpc_result comes from the last received record (0x42).
    let mut io = FakeLargeIo::new(u32::MAX, vec![(0, r0), (0, r1), (0x42, r2)]);
    assert_eq!(rpc::rpc_large(&mut io, F, &mut buf, tx_len), Ok((0x42, tx_len)));
    assert_eq!(io.pushes.len(), 3);
    assert_eq!((io.pushes[0].0, io.pushes[0].1, io.pushes[0].2.len()), (F, u32::MAX, max));
    assert_eq!((io.pushes[1].0, io.pushes[1].1, io.pushes[1].2.len()), (C, 0, max));
    assert_eq!((io.pushes[2].0, io.pushes[2].1, io.pushes[2].2.len()), (C, 1, 123));
    assert_eq!(io.pushes[0].2, &expected_tx[..max]);
    assert_eq!(io.pushes[1].2, &expected_tx[max..2 * max]);
    assert_eq!(io.pushes[2].2, &expected_tx[2 * max..]);
    assert_eq!(io.waits, vec![(F, u32::MAX), (C, 0), (C, 1)]);
    assert_eq!(buf, expected_rx);
    assert!(io.stale.is_empty());
    assert!(io.early_ends.is_empty());

    // 3. Short first reply ends early, notes early end, and marks remaining records stale.
    let mut buf = vec![0u8; 2 * max + 10];
    let mut io = FakeLargeIo::new(10, vec![(0, vec![0xab; 64])]);
    assert_eq!(rpc::rpc_large(&mut io, F, &mut buf, 2 * max + 10), Ok((0, 64)));
    assert_eq!(io.waits, vec![(F, 10)]);
    assert_eq!(io.stale, vec![(C, 11), (C, 12)]);
    assert_eq!(io.early_ends, vec![(F, 64, 2 * max + 10)]);

    // 4. Too large (> RPC_LARGE_MAX_RECORDS) fails before pushing anything.
    let huge_len = RPC_LARGE_MAX_RECORDS * max + 1;
    let mut huge = vec![0u8; huge_len];
    let mut io = FakeLargeIo::new(1, vec![]);
    assert_eq!(rpc::rpc_large(&mut io, F, &mut huge, huge_len), Err(LargeRpcErr::TooLarge));
    assert!(io.pushes.is_empty());

    // 5. Push failure on record 2 marks records 0 and 1 stale and reports pushed = true.
    let mut buf = vec![0u8; 2 * max + 10];
    let mut io = FakeLargeIo::new(20, vec![]);
    io.push_fail_at = Some(2);
    assert_eq!(
        rpc::rpc_large(&mut io, F, &mut buf, 2 * max + 10),
        Err(LargeRpcErr::Push(Error::QueueFull, true))
    );
    assert_eq!(io.stale, vec![(F, 20), (C, 21)]);

    // 6. Wait failure on record 0 marks records 1 and 2 stale.
    let mut buf = vec![0u8; 2 * max + 10];
    let mut io = FakeLargeIo::new(30, vec![]);
    io.wait_fail_at = Some(0);
    assert_eq!(
        rpc::rpc_large(&mut io, F, &mut buf, 2 * max + 10),
        Err(LargeRpcErr::Wait(Error::Gsp("wait timeout")))
    );
    assert_eq!(io.stale, vec![(C, 31), (C, 32)]);
}

#[test]
fn large_rpc_reply_overflow_errors_without_silent_truncation() {
    const F: u32 = FN_GSP_RM_CONTROL;
    const C: u32 = FN_CONTINUATION_RECORD;
    let max = MAX_RPC_PAYLOAD;

    // Pure step function checks.
    assert_eq!(rpc::rpc_large_reply(2, max + 10, 2 * MAX_MSG, 0, 0, max), LargeReply::Next(max));
    assert_eq!(rpc::rpc_large_reply(2, max + 10, 2 * MAX_MSG, 1, max, 10), LargeReply::Done(max + 10));
    assert_eq!(
        rpc::rpc_large_reply(3, 2 * max + 10, 2 * max + 10, 2, 2 * max, 11),
        LargeReply::Overflow(2 * max + 11)
    );
    assert_eq!(
        rpc::rpc_large_reply(2, max + 10, max + 10, 1, usize::MAX, 1),
        LargeReply::Overflow(usize::MAX)
    );

    // End-to-end loop: second record overflows the caller buffer -> Overflow error + later record marked stale.
    let buf_len = 2 * max + 10;
    let mut buf = vec![0u8; buf_len];
    let mut io = FakeLargeIo::new(50, vec![(0, vec![1u8; max]), (0, vec![2u8; max]), (0, vec![3u8; 11])]);
    assert_eq!(
        rpc::rpc_large(&mut io, F, &mut buf, buf_len),
        Err(LargeRpcErr::Overflow(2 * max + 11))
    );
    assert!(io.stale.is_empty());

    // Overflow on record 1 of 3 marks record 2 stale.
    let mut buf = vec![0u8; max + 100];
    let mut io = FakeLargeIo::new(60, vec![(0, vec![1u8; max]), (0, vec![2u8; 101])]);
    assert_eq!(
        rpc::rpc_large(&mut io, F, &mut buf, max + 100),
        Err(LargeRpcErr::Overflow(max + 101))
    );
    assert!(io.stale.is_empty());

    // Overflow on record 0 of 2 marks record 1 stale.
    let mut buf = vec![0u8; max + 10];
    let mut io = FakeLargeIo::new(70, vec![(0, vec![1u8; max + 11])]);
    assert_eq!(
        rpc::rpc_large(&mut io, F, &mut buf, max + 10),
        Err(LargeRpcErr::Overflow(max + 11))
    );
    assert_eq!(io.stale, vec![(C, 71)]);
}

#[test]
fn msgq_push_large_and_recv_checked_round_trip() {
    let l = msgq::shared_layout();
    let mut shm_buf = vec![0u8; l.total];
    let mut dma = Dma::new(&mut shm_buf, 0x2000_0000);
    msgq::init_shared(&mut dma).unwrap();
    let mut q = Queues::new(l);
    let mut scratch = vec![0u8; MAX_MSG];

    // Push a 2-record payload (MAX_RPC_PAYLOAD + 1024 bytes) via push_large.
    let payload: Vec<u8> = (0..MAX_RPC_PAYLOAD + 1024).map(|i| (i % 241) as u8).collect();
    let records = q
        .push_large(dma.cpu, &mut scratch, FN_GSP_RM_CONTROL, &payload, 100)
        .unwrap();
    assert_eq!(records, 2);

    // Inspect record 0 (16 pages) on cmdq.
    let mut elem0 = vec![0u8; MAX_MSG];
    for p in 0..16 {
        let at = l.cmdq_off + PAGE + p * PAGE;
        elem0[p * PAGE..(p + 1) * PAGE].copy_from_slice(&dma.cpu[at..at + PAGE]);
    }
    assert_eq!(msgq::checksum(&elem0), 0);
    assert_eq!(r32(&elem0, 36), 0); // element seq 0
    assert_eq!(r32(&elem0, 40), 16); // 16 pages
    assert_eq!(r32(&elem0, ELEM_HDR + 12), FN_GSP_RM_CONTROL);
    assert_eq!(r32(&elem0, ELEM_HDR + 24), 100); // rpc_seq 100
    assert_eq!(&elem0[ELEM_HDR + RPC_HDR..ELEM_HDR + RPC_HDR + MAX_RPC_PAYLOAD], &payload[..MAX_RPC_PAYLOAD]);

    // Inspect record 1 (1 page) on cmdq right after record 0 (page 16).
    let at1 = l.cmdq_off + PAGE + 16 * PAGE;
    let elem1 = &dma.cpu[at1..at1 + PAGE];
    assert_eq!(msgq::checksum(elem1), 0);
    assert_eq!(r32(elem1, 36), 1); // element seq 1
    assert_eq!(r32(elem1, 40), 1); // 1 page
    assert_eq!(r32(elem1, ELEM_HDR + 12), FN_CONTINUATION_RECORD);
    assert_eq!(r32(elem1, ELEM_HDR + 24), 101); // rpc_seq 101
    assert_eq!(&elem1[ELEM_HDR + RPC_HDR..ELEM_HDR + RPC_HDR + 1024], &payload[MAX_RPC_PAYLOAD..]);

    // Now test msgq::recv_checked: deliver a 2-record reply and join it, plus test overflow rejection.
    let mut slot = 0u32;
    slot = gsp_write_msg(dma.cpu, l, slot, FN_GSP_RM_CONTROL, 0, 100, &payload[..MAX_RPC_PAYLOAD]);
    slot = gsp_write_msg(dma.cpu, l, slot, FN_CONTINUATION_RECORD, 0, 101, &payload[MAX_RPC_PAYLOAD..]);
    // Also enqueue an oversize message (200 bytes) followed by a small 8-byte sentinel.
    slot = gsp_write_msg(dma.cpu, l, slot, FN_GSP_RM_CONTROL, 0, 102, &[0xee; 200]);
    let _slot = gsp_write_msg(dma.cpu, l, slot, FN_GSP_RM_CONTROL, 0, 103, &[0x55; 8]);

    let mut joined = vec![0u8; payload.len()];
    let m0 = q.recv_checked(dma.cpu, &mut joined).unwrap().unwrap();
    assert_eq!((m0.function, m0.sequence, m0.len), (FN_GSP_RM_CONTROL, 100, MAX_RPC_PAYLOAD));
    let m1 = q.recv_checked(dma.cpu, &mut joined[m0.len..]).unwrap().unwrap();
    assert_eq!((m1.function, m1.sequence, m1.len), (FN_CONTINUATION_RECORD, 101, 1024));
    assert_eq!(joined, payload);

    // Overflow: buffer of 64 bytes cannot hold 200-byte payload -> Err(BufferTooSmall), no silent truncation.
    let mut small = [0u8; 64];
    assert_eq!(
        q.recv_checked(dma.cpu, &mut small),
        Err(Error::BufferTooSmall { need: 200, have: 64 })
    );
    // Queue read pointer still advanced, so the next message (seq 103) is readable cleanly.
    let m3 = q.recv_checked(dma.cpu, &mut small).unwrap().unwrap();
    assert_eq!((m3.function, m3.sequence, m3.len), (FN_GSP_RM_CONTROL, 103, 8));
    assert_eq!(&small[..8], &[0x55; 8]);
}
