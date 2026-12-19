// SPDX-License-Identifier: GPL-3.0-only
//! Hardware replay: the display readout Display does at boot, played back from
//! every recording filed under `hw-reports/traces/<machine>/intel-display-*.trace`
//! (docs/sdk/HARDWARE_REPLAY.md). A change to the readout, the link and
//! watermark readers, hot-plug, backlight or AUX must still run only on
//! registers the GPU really answered, and must write nothing new to it.
//!
//! What the service records (servers/sexdisplay, `display trace`): the register
//! accesses from the first pipe readout to the panel's EDID (the refresh
//! measurement is left out), `@ lit N` pipes lit, and `@ edp PORT` when an eDP
//! panel was found (hex port index).
use harness::replay::{traces_in, traces_root, Mode, Player, ReplayRegs, Trace};
use harness::Regs;
use sex_gpu_intel::{aux, backlight, hotplug, readout, refresh, regs, watermarks, Mmio};

struct Bar(ReplayRegs);
impl Mmio for Bar {
    fn read(&mut self, offset: u32) -> u32 { self.0.read32(offset) }
    fn write(&mut self, offset: u32, value: u32) { self.0.write32(offset, value) }
}

/// The boot readout, in the order Display does it (servers/sexdisplay/src/intel.rs).
fn boot_readout(bar: &mut Bar, edp: Option<u32>) -> (u32, u32) {
    let mut lit = 0;
    for p in 0..regs::PIPES {
        let r = readout::read_pipe(bar, p);
        if !r.enabled { continue; }
        lit += 1;
        let _ = bar.read(regs::pipe(p, regs::FRMCOUNT));
        let _ = refresh::read(bar, p);
        let _ = watermarks::read(bar, p, watermarks::Which::Plane(1));
        let _ = watermarks::read(bar, p, watermarks::Which::Cursor);
        let _ = refresh::cdclk_khz(bar);
    }
    let live = hotplug::scan(bar);
    let _ = backlight::read(bar);
    if let Some(port) = edp {
        let _ = aux::caps(bar, port, true);
        let mut edid = [0u8; 256];
        let _ = aux::read_edid(bar, port, &mut edid);
    }
    (lit, live)
}

#[test]
fn recorded_readouts_replay() {
    let root = traces_root(env!("CARGO_MANIFEST_DIR"));
    for machine in std::fs::read_dir(&root).into_iter().flatten().flatten() {
        for path in traces_in(machine.path(), "intel-display-") {
            let trace = Trace::load(&path).unwrap();
            let player = Player::new(&trace, Mode::Loose);
            let (lit, live) = boot_readout(&mut Bar(player.regs()), trace.meta_hex("edp").map(|p| p as u32));
            let rep = player.report();
            println!("{} lit={lit} live={live:#x}", rep.line(&path.display().to_string()));
            assert!(rep.faithful(), "{}: {rep}", path.display());
            if let Some(want) = trace.meta_hex("lit") { assert_eq!(lit as u64, want, "{}", path.display()); }
        }
    }
}

/// The same readout against a recording made on the host from a pipe the
/// test lights itself, so this file is exercised before any machine trace is
/// filed.
#[test]
fn a_dark_gpu_replays_faithfully() {
    use std::cell::RefCell;
    use harness::trace::{Recorder, Tap};
    struct Dark;
    impl Regs for Dark { fn read32(&mut self, _: u32) -> u32 { 0 } fn write32(&mut self, _: u32, _: u32) {} }
    struct R<'a>(Recorder<'a, Dark, Trace>);
    impl Mmio for R<'_> {
        fn read(&mut self, o: u32) -> u32 { self.0.read32(o) }
        fn write(&mut self, o: u32, v: u32) { self.0.write32(o, v) }
    }
    let cell = RefCell::new(Trace::default());
    {
        let mut bar = R(Recorder::new(Dark, Tap::new(&cell)));
        let mut lit = 0;
        for p in 0..regs::PIPES { if readout::read_pipe(&mut bar, p).enabled { lit += 1 } }
        let _ = hotplug::scan(&mut bar);
        let _ = backlight::read(&mut bar);
        assert_eq!(lit, 0);
    }
    let trace = cell.into_inner();
    let player = Player::new(&trace, Mode::Strict);
    assert_eq!(boot_readout(&mut Bar(player.regs()), None), (0, 0));
    let rep = player.report();
    assert!(rep.exact(), "{rep}");
}

#[test]
fn vdbox_probe_dark_gpu_replays_faithfully() {
    use std::cell::RefCell;
    use harness::trace::{Recorder, Tap};
    use sex_gpu_intel::vdbox::{HwDecodeProbe, ProbeUnavailableReason, VdboxProbeResult};
    struct Dark;
    impl Regs for Dark { fn read32(&mut self, _: u32) -> u32 { u32::MAX } fn write32(&mut self, _: u32, _: u32) {} }
    struct R<'a>(Recorder<'a, Dark, Trace>);
    impl Mmio for R<'_> {
        fn read(&mut self, o: u32) -> u32 { self.0.read32(o) }
        fn write(&mut self, o: u32, v: u32) { self.0.write32(o, v) }
    }
    let cell = RefCell::new(Trace::default());
    {
        let mut bar = R(Recorder::new(Dark, Tap::new(&cell)));
        assert_eq!(
            HwDecodeProbe::probe(&mut bar, 0x8086, 0x9a49),
            VdboxProbeResult::Unavailable(ProbeUnavailableReason::UnclaimedMmio)
        );
    }
    let trace = cell.into_inner();
    let player = Player::new(&trace, Mode::Strict);
    assert_eq!(
        HwDecodeProbe::probe(&mut Bar(player.regs()), 0x8086, 0x9a49),
        VdboxProbeResult::Unavailable(ProbeUnavailableReason::UnclaimedMmio)
    );
    let rep = player.report();
    assert!(rep.exact(), "{rep}");
}

/// Records and strictly replays (`Mode::Strict`) a full Gen12 Tiger Lake `VCS0` H.264 MFX
/// frame decode session (GT/VDBox forcewake, fuse probe, execlist context start,
/// MFX command stream submission, fence wait, status readout, and forcewake release).
/// When an x17 `intel-vdbox-*.trace` file is added under `hw-reports/traces/<machine>/`,
/// also replays every recorded trace cleanly.
#[test]
fn vdbox_h264_frame_decode_replays_strictly_and_faithfully() {
    use std::cell::RefCell;
    use std::collections::HashMap;
    use std::rc::Rc;
    use harness::trace::{Recorder, Tap};
    use sex_gpu_intel::blit::{Area, Memory, FORCEWAKE_ACK_GT, FORCEWAKE_GT, RING_BYTES};
    use sex_gpu_intel::vdbox::*;

    const PAGE: u64 = 4096;
    const GPU: u64 = 0x1000_0000;
    const DMA: u64 = 0x4800_0000;
    const SPAN: u64 = 1920 * 1080 * 4;
    const ENGINE: u64 = SPAN;
    const ENGINE_BYTES: u64 = (16 + 3 + 9 + 1) * PAGE;
    const TOTAL: u64 = ENGINE + ENGINE_BYTES;

    #[derive(Clone)]
    struct Mem(Rc<RefCell<Vec<u32>>>);
    impl Memory for Mem {
        fn write(&mut self, o: u64, v: u32) { self.0.borrow_mut()[(o / 4) as usize] = v; }
        fn read(&mut self, o: u64) -> u32 { self.0.borrow()[(o / 4) as usize] }
        fn flush(&mut self, _: u64, _: u64) {}
        fn invalidate(&mut self, _: u64, _: u64) {}
    }

    struct Vcs0Regs {
        regs: HashMap<u32, u32>,
        mem: Mem,
        head: u64,
        cmds: Vec<u32>,
    }

    impl Regs for Vcs0Regs {
        fn read32(&mut self, r: u32) -> u32 {
            *self.regs.get(&r).unwrap_or(&0)
        }
        fn write32(&mut self, r: u32, v: u32) {
            for (req, ack) in [
                (FORCEWAKE_GT, FORCEWAKE_ACK_GT),
                (FORCEWAKE_MEDIA_VDBOX0, FORCEWAKE_ACK_MEDIA_VDBOX0),
            ] {
                if r == req {
                    let prev = *self.regs.get(&ack).unwrap_or(&0);
                    let mask = v >> 16;
                    self.regs.insert(ack, (prev & !mask) | (v & mask));
                }
            }
            if r == VCS0 + 0x550 && v == 1 {
                let lo = *self.regs.get(&(VCS0 + 0x510)).unwrap_or(&0);
                let lin = |gpu: u64| gpu - GPU;
                let mut words = self.mem.0.borrow_mut();
                let ctx = lin((lo & !0xfff) as u64);
                let regs_base = (ctx + PAGE) / 4;
                if lo & 4 != 0 {
                    self.head = words[regs_base as usize + 5] as u64;
                }
                let ring = lin(words[regs_base as usize + 9] as u64);
                let size = (words[regs_base as usize + 11] & 0x1ff000) as u64 + PAGE;
                let tail = words[regs_base as usize + 7] as u64;
                let mut guard = 0;
                while self.head != tail {
                    guard += 1;
                    assert!(guard < 10_000);
                    let at = |words: &[u32], o: u64| words[((ring + o % size) / 4) as usize];
                    let w = at(&words, self.head);
                    let len = match w >> 29 {
                        0 => match (w >> 23) & 0x3f {
                            0 | 2 | 5 | 8 => 1,
                            0x26 => {
                                let (addr, data) = (at(&words, self.head + 4), at(&words, self.head + 12));
                                if w & (1 << 14) != 0 {
                                    if w & (1 << 21) != 0 {
                                        words[((ctx + addr as u64) / 4) as usize] = data;
                                    } else {
                                        words[(lin((addr & !7) as u64) / 4) as usize] = data;
                                    }
                                }
                                (w & 0x3f) as u64 + 2
                            }
                            op => panic!("unexpected MI op {op:#x}"),
                        },
                        3 => {
                            self.cmds.push(w);
                            ((w & 0xfff) + 2) as u64
                        }
                        c => panic!("unexpected client {c}"),
                    };
                    self.head = (self.head + len * 4) % size;
                    let _ = RING_BYTES;
                }
            }
            self.regs.insert(r, v);
        }
    }

    struct RecBar<'a>(Recorder<'a, Vcs0Regs, Trace>);
    impl Mmio for RecBar<'_> {
        fn read(&mut self, o: u32) -> u32 { self.0.read32(o) }
        fn write(&mut self, o: u32, v: u32) { self.0.write32(o, v); }
    }

    fn run_h264_decode<M: Mmio>(bar: &mut M, mem: &mut Mem, simulate_fence: bool) -> u32 {
        assert!(HwDecodeProbe::probe_with_forcewake(bar, 0x8086, 0x9a49, 10).is_available());
        let area = Area::new(GPU, TOTAL, ENGINE, ENGINE_BYTES).unwrap();
        let mut vcs = VdboxEngine::start(bar, mem, VCS0, GPU, DMA, area, 10).unwrap();
        let nv12 = MediaSurface::new(
            GPU,
            1920,
            1080,
            1920,
            1920 * 1080,
            MediaSurfaceFormat::Nv12,
            SurfaceTiling::Linear,
        )
        .unwrap();
        let slice = VdboxBitstreamSlice {
            codec: VdboxCodec::H264Avc,
            bitstream_gpu_va: GPU + 0x20_0000,
            byte_length: 4096,
            bit_offset: 0,
            slice_index: 0,
            first_mb_in_slice: 0,
            qp: 24,
            intra_slice: true,
            last_slice: true,
        };
        vcs.emit_mfx_pipe_mode_select(VdboxCodec::H264Avc, true, true).unwrap();
        vcs.emit_mfx_surface_state(&nv12, 0).unwrap();
        vcs.emit_mfx_pipe_buf_addr_state(&nv12).unwrap();
        vcs.emit_mfx_ind_obj_base_addr_state(&slice).unwrap();
        vcs.emit_mfx_avc_img_state(1920, 1080, true, true).unwrap();
        vcs.emit_mfd_avc_bsd_object(&slice).unwrap();
        let seq = vcs.submit(bar, mem).unwrap();
        if simulate_fence {
            mem.write(area.hwsp + HWS_SEQNO, seq);
        }
        vcs.wait(mem, seq, 10).unwrap();
        let _ = vcs.status(bar, mem);
        vcs.release(bar, 10).unwrap();
        seq
    }

    let cell = RefCell::new(Trace::default());
    {
        let mut rec_mem = Mem(Rc::new(RefCell::new(vec![0; (TOTAL / 4) as usize])));
        let hw = Vcs0Regs {
            regs: HashMap::from([(GEN11_GT_VEBOX_VDBOX_DISABLE, 0)]),
            mem: rec_mem.clone(),
            head: 0,
            cmds: Vec::new(),
        };
        let mut bar = RecBar(Recorder::new(hw, Tap::new(&cell)));
        let seq = run_h264_decode(&mut bar, &mut rec_mem, false);
        assert_eq!(seq, 1);
    }

    let trace = cell.into_inner();
    let player = Player::new(&trace, Mode::Strict);
    let mut replay_mem = Mem(Rc::new(RefCell::new(vec![0; (TOTAL / 4) as usize])));
    let seq = run_h264_decode(&mut Bar(player.regs()), &mut replay_mem, true);
    assert_eq!(seq, 1);
    let rep = player.report();
    assert!(rep.exact(), "{rep}");

    // Also replay any captured physical x17 intel-vdbox-*.trace files when present.
    let root = traces_root(env!("CARGO_MANIFEST_DIR"));
    for machine in std::fs::read_dir(&root).into_iter().flatten().flatten() {
        for path in traces_in(machine.path(), "intel-vdbox-") {
            let x17_trace = Trace::load(&path).unwrap();
            let p = Player::new(&x17_trace, Mode::Loose);
            let _ = HwDecodeProbe::probe_with_forcewake(&mut Bar(p.regs()), 0x8086, 0x9a49, 10);
            let r = p.report();
            assert!(r.faithful(), "{}: {r}", path.display());
        }
    }
}
