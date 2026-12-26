// SPDX-License-Identifier: GPL-3.0-only
//! Hardware replay for AMD DCN DP-MST capability probing and VCPI allocation/teardown.
use std::cell::RefCell;
use std::collections::HashMap;
use harness::replay::{Mode, Player, ReplayRegs, Trace};
use harness::trace::{Recorder, Tap};
use harness::Regs;
use sex_gpu_amd::{aux, mst, regs, Mmio};

struct Bar(ReplayRegs);
impl Mmio for Bar {
    fn read(&mut self, offset: u32) -> u32 { self.0.read32(offset) }
    fn write(&mut self, offset: u32, value: u32) { self.0.write32(offset, value) }
}

struct AmdAuxMock {
    regs: HashMap<u32, u32>,
    dpcd: [u8; 0x300],
    tx: (Vec<u8>, Vec<u8>, usize),
}
impl AmdAuxMock {
    fn new() -> Self {
        let mut dpcd = [0u8; 0x300];
        dpcd[mst::dpcd::MSTM_CAP as usize] = mst::dpcd::MST_CAP_BIT;
        dpcd[mst::dpcd::PAYLOAD_TABLE_UPDATE_STATUS as usize] = mst::dpcd::PAYLOAD_TABLE_UPDATED;
        Self { regs: HashMap::new(), dpcd, tx: (Vec::new(), Vec::new(), 0) }
    }
}
fn channel_of(off: u32) -> Option<(u32, u32)> {
    let base = regs::at(regs::AUX_CONTROL);
    if off < base || off >= base + 6 * regs::AUX_STRIDE * 4 { return None; }
    let rel = (off - base) / 4;
    Some((rel / regs::AUX_STRIDE, regs::AUX_CONTROL + rel % regs::AUX_STRIDE))
}
impl Regs for AmdAuxMock {
    fn read32(&mut self, off: u32) -> u32 {
        if let Some((_ch, reg)) = channel_of(off) {
            match reg {
                regs::AUX_ARB_CONTROL => {
                    let v = *self.regs.get(&off).unwrap_or(&0) & !regs::AUX_REG_RW_CNTL_STATUS_MASK;
                    let s = if v & regs::AUX_SW_USE_AUX_REG_REQ != 0 { regs::ARB_SW } else { 0 };
                    return v | (s << regs::AUX_REG_RW_CNTL_STATUS_SHIFT);
                }
                regs::AUX_SW_DATA => {
                    let b = *self.tx.1.get(self.tx.2).unwrap_or(&0);
                    self.tx.2 += 1;
                    return (b as u32) << regs::AUX_SW_DATA_SHIFT;
                }
                _ => {}
            }
        }
        *self.regs.get(&off).unwrap_or(&0)
    }
    fn write32(&mut self, off: u32, v: u32) {
        if let Some((ch, reg)) = channel_of(off) {
            match reg {
                regs::AUX_CONTROL => {
                    let done = if v & regs::AUX_RESET != 0 { regs::AUX_RESET_DONE } else { 0 };
                    self.regs.insert(off, (v & !regs::AUX_RESET_DONE) | done);
                    return;
                }
                regs::AUX_INTERRUPT_CONTROL if v & regs::AUX_SW_DONE_ACK != 0 => {
                    self.regs.insert(regs::aux(ch, regs::AUX_SW_STATUS), 0);
                    return;
                }
                regs::AUX_SW_DATA => {
                    if v & regs::AUX_SW_AUTOINCREMENT_DISABLE != 0 {
                        if v & regs::AUX_SW_DATA_RW != 0 { self.tx.2 = 0; }
                        else { self.tx.0.clear(); self.tx.0.push(((v & regs::AUX_SW_DATA_MASK) >> regs::AUX_SW_DATA_SHIFT) as u8); }
                    } else {
                        self.tx.0.push(((v & regs::AUX_SW_DATA_MASK) >> regs::AUX_SW_DATA_SHIFT) as u8);
                    }
                    return;
                }
                regs::AUX_SW_CONTROL => {
                    self.regs.insert(off, v);
                    if v & regs::AUX_SW_GO != 0 {
                        let req = &self.tx.0;
                        let cmd = req[0] >> 4;
                        let addr = ((req[0] as usize & 0xF) << 16) | ((req[1] as usize) << 8) | (req[2] as usize);
                        let len = if req.len() > 3 { req[3] as usize + 1 } else { 0 };
                        let mut reply = vec![0u8];
                        if cmd == aux::NATIVE_READ {
                            reply.extend_from_slice(&self.dpcd[addr..addr + len]);
                        } else {
                            self.dpcd[addr..addr + len].copy_from_slice(&req[4..4 + len]);
                            if addr == mst::dpcd::PAYLOAD_ALLOCATE_SET as usize {
                                self.dpcd[mst::dpcd::PAYLOAD_TABLE_UPDATE_STATUS as usize] = mst::dpcd::PAYLOAD_TABLE_UPDATED;
                            }
                        }
                        self.regs.insert(regs::aux(ch, regs::AUX_SW_STATUS), regs::AUX_SW_DONE | (reply.len() as u32) << regs::AUX_SW_REPLY_BYTE_COUNT_SHIFT);
                        self.tx.1 = reply;
                    }
                    return;
                }
                _ => {}
            }
        }
        self.regs.insert(off, v);
    }
}

/// Replays any physical AMD DP-MST dock traces once filed under
/// `hw-reports/traces/<machine>/amd-mst-*.trace`.
#[test]
fn recorded_amd_mst_traces_replay() {
    let root = harness::replay::traces_root(env!("CARGO_MANIFEST_DIR"));
    for machine in std::fs::read_dir(&root).into_iter().flatten().flatten() {
        for path in harness::replay::traces_in(machine.path(), "amd-mst-") {
            let trace = Trace::load(&path).unwrap();
            let player = Player::new(&trace, Mode::Loose);
            let mut bar = Bar(player.regs());
            let ch = trace.meta_hex("aux").unwrap_or(1) as u32;
            let _ = mst::read_mst_cap(&mut bar, ch);
            let rep = player.report();
            println!("[hw_replay.amd_mst] trace={} status={}", path.display(), rep.line("amd-mst"));
            assert!(rep.faithful(), "{}: {rep}", path.display());
        }
    }
}

/// SYNTHETIC host-recorded AMD DCN DP-MST AUX mock replay (`trace_id = synthetic:in-memory-AmdAuxMock`).
/// This exercises `read_mst_cap`, `set_mst_ctrl`, and `VcpiTable` against an in-memory DPCD double;
/// it is NOT a physical AMD dock capture (no `hw-reports/traces/*/amd-mst-*.trace` filed yet).
#[test]
fn synthetic_amd_mst_mock_capability_and_vcpi_replay() {
    struct R<'a>(Recorder<'a, AmdAuxMock, Trace>);
    impl Mmio for R<'_> {
        fn read(&mut self, o: u32) -> u32 { self.0.read32(o) }
        fn write(&mut self, o: u32, v: u32) { self.0.write32(o, v) }
    }
    let cell = RefCell::new(Trace::default());
    {
        let mut bar = R(Recorder::new(AmdAuxMock::new(), Tap::new(&cell)));
        let cap = mst::read_mst_cap(&mut bar, 1).unwrap();
        assert!(cap.mst_capable);
        mst::set_mst_ctrl(&mut bar, 1, true).unwrap();
        let mut vcpi = mst::VcpiTable::new();
        let _ = vcpi.allocate(&mut bar, 1, mst::MstRad::ROOT, 1, 528, 13, Some(1)).unwrap();
        vcpi.clear_all(&mut bar, 1).unwrap();
        mst::set_mst_ctrl(&mut bar, 1, false).unwrap();
    }
    let trace = cell.into_inner();
    let player = Player::new(&trace, Mode::Strict);
    let mut bar = Bar(player.regs());
    let cap = mst::read_mst_cap(&mut bar, 1).unwrap();
    assert!(cap.mst_capable);
    mst::set_mst_ctrl(&mut bar, 1, true).unwrap();
    let mut vcpi = mst::VcpiTable::new();
    let _ = vcpi.allocate(&mut bar, 1, mst::MstRad::ROOT, 1, 528, 13, Some(1)).unwrap();
    vcpi.clear_all(&mut bar, 1).unwrap();
    mst::set_mst_ctrl(&mut bar, 1, false).unwrap();
    let rep = player.report();
    println!("{} trace=synthetic:in-memory-AmdAuxMock (not physical dock capture)", rep.line("synthetic:in-memory-AmdAuxMock"));
    assert!(rep.exact(), "{rep}");
}
