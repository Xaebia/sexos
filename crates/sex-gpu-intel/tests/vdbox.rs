// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Golden pushbuffer, capability probe, and simulated VCS0/VECS0 execlist ring tests
//! for Gen12 Quick Sync VDBox & VeBox/SFC (`crates/sex-gpu-intel/src/vdbox.rs`).

use std::collections::HashMap;
use sex_gpu_intel::blit::{Area, Memory, RING_BYTES};
use sex_gpu_intel::vdbox::*;
use sex_gpu_intel::{Error, Mmio};

const GPU: u64 = 0x1000_0000;
const DMA: u64 = 0x4800_0000;
const PAGE: u64 = 4096;

const STRIDE: u64 = 7680;
const SPAN: u64 = 7680 * 1080;
const ENGINE: u64 = 2 * SPAN + 256 * 256 * 4;
const ENGINE_BYTES: u64 = (16 + 3 + 9 + 1) * PAGE;
const TOTAL: u64 = ENGINE + ENGINE_BYTES;

struct Mem {
    words: Vec<u32>,
}

impl Memory for Mem {
    fn write(&mut self, o: u64, v: u32) {
        self.words[(o / 4) as usize] = v;
    }
    fn read(&mut self, o: u64) -> u32 {
        self.words[(o / 4) as usize]
    }
    fn flush(&mut self, _: u64, _: u64) {}
    fn invalidate(&mut self, _: u64, _: u64) {}
}

#[derive(Default)]
struct MediaGpu {
    regs: HashMap<u32, u32>,
    engine_base: u32,
    expected_ccid: u32,
    head: u64,
    media_cmds: Vec<u32>,
    media_packets: Vec<Vec<u32>>,
    pending: Option<(u32, u32)>,
}

impl MediaGpu {
    fn new(engine_base: u32, expected_ccid: u32) -> Self {
        Self {
            regs: HashMap::new(),
            engine_base,
            expected_ccid,
            head: 0,
            media_cmds: Vec::new(),
            media_packets: Vec::new(),
            pending: None,
        }
    }

    fn run(&mut self, mem: &mut Mem) {
        let Some((lo, hi)) = self.pending.take() else {
            return;
        };
        assert_eq!(lo & 0b1_0000_0001, 0b1_0000_0001);
        assert_eq!((lo >> 3) & 3, 3);
        assert_eq!(hi, self.expected_ccid);
        let lin = |gpu: u64| -> u64 {
            assert!(gpu >= GPU && gpu - GPU < TOTAL);
            gpu - GPU
        };
        let ctx = lin((lo & !0xfff) as u64);
        let regs = (ctx + PAGE) / 4;
        let r = |i: usize| mem.words[regs as usize + i];
        assert_eq!(r(2), self.engine_base + 0x244);
        assert_eq!(r(8), self.engine_base + 0x038);
        if lo & 4 != 0 {
            self.head = r(5) as u64;
        }
        let ring = lin(r(9) as u64);
        let size = (r(11) & 0x1ff000) as u64 + PAGE;
        let tail = r(7) as u64;
        let mut guard = 0;
        while self.head != tail {
            guard += 1;
            assert!(guard < 10_000);
            let at = |o: u64| mem.words[((ring + o % size) / 4) as usize];
            let w = at(self.head);
            let len = match w >> 29 {
                0 => {
                    let op = (w >> 23) & 0x3f;
                    match op {
                        0 | 2 | 5 | 8 => 1,
                        0x26 => {
                            let (addr, data) = (at(self.head + 4), at(self.head + 12));
                            if w & (1 << 14) != 0 {
                                if w & (1 << 21) != 0 {
                                    mem.words[((ctx + addr as u64) / 4) as usize] = data;
                                } else {
                                    mem.words[(lin((addr & !7) as u64) / 4) as usize] = data;
                                }
                            }
                            (w & 0x3f) as u64 + 2
                        }
                        _ => panic!("unexpected MI opcode {op:#x}"),
                    }
                }
                3 => {
                    // GFXPIPE media command: DW0[11:0] = dwords - 2
                    let dwords = ((w & 0xfff) + 2) as u64;
                    let pkt = (0..dwords).map(|i| at(self.head + i * 4)).collect::<Vec<_>>();
                    self.media_cmds.push(w);
                    self.media_packets.push(pkt);
                    dwords
                }
                c => panic!("unexpected client {c}"),
            };
            self.head = (self.head + len * 4) % size;
            let _ = RING_BYTES;
        }
    }
}

impl Mmio for MediaGpu {
    fn read(&mut self, r: u32) -> u32 {
        *self.regs.get(&r).unwrap_or(&0)
    }
    fn write(&mut self, r: u32, v: u32) {
        for (req, ack) in [
            (sex_gpu_intel::blit::FORCEWAKE_GT, sex_gpu_intel::blit::FORCEWAKE_ACK_GT),
            (FORCEWAKE_MEDIA_VDBOX0, FORCEWAKE_ACK_MEDIA_VDBOX0),
            (FORCEWAKE_MEDIA_VEBOX0, FORCEWAKE_ACK_MEDIA_VEBOX0),
        ] {
            if r == req {
                let prev = self.read(ack);
                let mask = v >> 16;
                self.regs.insert(ack, (prev & !mask) | (v & mask));
            }
        }
        if r == self.engine_base + 0x550 && v == 1 {
            let lo = self.read(self.engine_base + 0x510);
            let hi = self.read(self.engine_base + 0x514);
            self.pending = Some((lo, hi));
        }
        self.regs.insert(r, v);
    }
}

#[test]
fn hw_decode_probe_honest_capability_and_fallback() {
    let mut g = MediaGpu::default();
    // Tiger Lake 0x9a49 with VCS0 (bit 0 = 0) and VECS0 (bit 16 = 0) active.
    g.regs.insert(GEN11_GT_VEBOX_VDBOX_DISABLE, 0);
    assert_eq!(
        HwDecodeProbe::probe_with_forcewake(&mut g, 0x8086, 0x9a49, 10),
        VdboxProbeResult::Available {
            vcs_mask: 0b101,
            vecs_mask: 1,
            sfc_available: true,
            avc_mfx: true,
            hevc_hcp: true,
            vp9_hcp: true,
            av1_avp: true,
        }
    );
    // VDBox fused off -> explicit Unavailable(VdboxFusedOff)
    g.regs.insert(GEN11_GT_VEBOX_VDBOX_DISABLE, GEN11_VDBOX_DISABLE_MASK);
    assert_eq!(
        probe_or_fallback(&mut g, 0x8086, 0x9a49),
        Err(ProbeUnavailableReason::VdboxFusedOff)
    );
    // Dead/unclaimed BAR0 -> Unavailable(UnclaimedMmio)
    g.regs.insert(GEN11_GT_VEBOX_VDBOX_DISABLE, u32::MAX);
    assert_eq!(
        probe_or_fallback(&mut g, 0x8086, 0x9a49),
        Err(ProbeUnavailableReason::UnclaimedMmio)
    );
    // Non-Intel GPU -> Unavailable(UnsupportedPciDevice)
    assert_eq!(
        probe_or_fallback(&mut g, 0x10de, 0x249d),
        Err(ProbeUnavailableReason::UnsupportedPciDevice)
    );
}

#[test]
fn vcs0_golden_mfx_hcp_avp_ring_submission_and_fence() {
    let mut g = MediaGpu::new(VCS0, CCID_VCS0);
    let mut m = Mem {
        words: vec![0; (TOTAL / 4) as usize],
    };
    let area = Area::new(GPU, TOTAL, ENGINE, ENGINE_BYTES).unwrap();
    let mut vcs = VdboxEngine::start(&mut g, &mut m, VCS0, GPU, DMA, area, 10).unwrap();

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
    let avc_slice = VdboxBitstreamSlice {
        codec: VdboxCodec::H264Avc,
        bitstream_gpu_va: GPU + 0x40_0000,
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
    vcs.emit_mfx_ind_obj_base_addr_state(&avc_slice).unwrap();
    vcs.emit_mfx_avc_img_state(1920, 1080, true, true).unwrap();
    vcs.emit_mfd_avc_bsd_object(&avc_slice).unwrap();

    let seq1 = vcs.submit(&mut g, &mut m).unwrap();
    g.run(&mut m);
    vcs.wait(&mut m, seq1, 10).unwrap();
    assert_eq!(
        g.media_cmds,
        vec![
            cmd::MFX_PIPE_MODE_SELECT_DW0,
            cmd::MFX_SURFACE_STATE_DW0,
            cmd::MFX_PIPE_BUF_ADDR_STATE_DW0,
            cmd::MFX_IND_OBJ_BASE_ADDR_STATE_DW0,
            cmd::MFX_AVC_IMG_STATE_DW0,
            cmd::MFD_AVC_BSD_OBJECT_DW0,
        ]
    );
    // Assert exact MFX_SURFACE_STATE (pkt 1) and MFX_AVC_IMG_STATE (pkt 4) payload dwords.
    let mfx_surf = &g.media_packets[1];
    assert_eq!(mfx_surf[1], 0); // Surface ID 0
    assert_eq!(mfx_surf[2], ((1080 - 1) << 18) | ((1920 - 1) << 4));
    assert_eq!(mfx_surf[3], (4 << 28) | (1 << 27) | (1920 - 1)); // Planar 4:2:0 8-bit | interleave | pitch-1
    assert_eq!(mfx_surf[4], 1080); // U(Cb) Y offset
    let avc_img = &g.media_packets[4];
    let mb_w = 1920u32.div_ceil(16);
    let mb_h = 1080u32.div_ceil(16);
    assert_eq!(avc_img[1], mb_w * mb_h - 1);
    assert_eq!(avc_img[2], ((mb_h - 1) << 16) | (mb_w - 1));
    assert_eq!(avc_img[4], (1 << 13) | (1 << 10) | (1 << 7));

    // Now test HEVC HCP & AV1 AVP packet sequences on the same VCS0 ring.
    g.media_cmds.clear();
    g.media_packets.clear();
    let hevc_slice = VdboxBitstreamSlice {
        codec: VdboxCodec::Hevc,
        ..avc_slice
    };
    vcs.emit_hcp_decode_frame(&nv12, &hevc_slice).unwrap();
    let av1_slice = VdboxBitstreamSlice {
        codec: VdboxCodec::Av1,
        ..avc_slice
    };
    vcs.emit_avp_decode_tile(&nv12, &av1_slice).unwrap();
    let seq2 = vcs.submit(&mut g, &mut m).unwrap();
    g.run(&mut m);
    vcs.wait(&mut m, seq2, 10).unwrap();
    assert_eq!(
        g.media_cmds,
        vec![
            cmd::HCP_PIPE_MODE_SELECT_DW0,
            cmd::HCP_SURFACE_STATE_DW0,
            cmd::HCP_IND_OBJ_BASE_ADDR_STATE_DW0,
            cmd::HCP_PIC_STATE_DW0,
            cmd::HCP_SLICE_STATE_DW0,
            cmd::HCP_BSD_OBJECT_DW0,
            cmd::AVP_PIPE_MODE_SELECT_DW0,
            cmd::AVP_SURFACE_STATE_DW0,
            cmd::AVP_IND_OBJ_BASE_ADDR_STATE_DW0,
            cmd::AVP_PIC_STATE_DW0,
            cmd::AVP_TILE_CODING_DW0,
            cmd::AVP_BSD_OBJECT_DW0,
        ]
    );
    // Assert HCP_PIC_STATE (pkt 3) and AVP_PIC_STATE (pkt 9) dimensions.
    let min_cb_w = 1920u32.div_ceil(8) - 1;
    let min_cb_h = 1080u32.div_ceil(8) - 1;
    assert_eq!(g.media_packets[3][1], (min_cb_h << 16) | min_cb_w);
    assert_eq!(g.media_packets[9][1], ((1080 - 1) << 16) | (1920 - 1));
}

#[test]
fn vecs0_sfc_nv12_to_rgba_golden_pushbuffer() {
    let mut g = MediaGpu::new(VECS0, CCID_VECS0);
    let mut m = Mem {
        words: vec![0; (TOTAL / 4) as usize],
    };
    let area = Area::new(GPU, TOTAL, ENGINE, ENGINE_BYTES).unwrap();
    let mut vecs = VdboxEngine::start(&mut g, &mut m, VECS0, GPU, DMA, area, 10).unwrap();

    let src = MediaSurface::new(
        GPU,
        1920,
        1080,
        1920,
        1920 * 1080,
        MediaSurfaceFormat::Nv12,
        SurfaceTiling::Linear,
    )
    .unwrap();
    let dst = MediaSurface::new(
        GPU + SPAN,
        1920,
        1080,
        STRIDE as u32,
        0,
        MediaSurfaceFormat::Rgba8,
        SurfaceTiling::Linear,
    )
    .unwrap();
    let job = VeboxSfcJob::new(src, dst, true).unwrap();
    vecs.emit_vebox_sfc_nv12_to_rgba(&job).unwrap();
    let seq = vecs.submit(&mut g, &mut m).unwrap();
    g.run(&mut m);
    vecs.wait(&mut m, seq, 10).unwrap();
    assert_eq!(
        g.media_cmds,
        vec![
            cmd::SFC_LOCK_DW0,
            cmd::VEB_SURFACE_STATE_DW0,
            cmd::SFC_STATE_DW0,
            cmd::SFC_FRAME_START_DW0,
        ]
    );
    // Assert exact VEB_SURFACE_STATE DW1 (Height-1[31:18], Width-1[17:4]) & SFC_STATE payload dwords.
    let veb_surf = &g.media_packets[1];
    assert_eq!(veb_surf[1], ((1080 - 1) << 18) | ((1920 - 1) << 4));
    assert_eq!(veb_surf[2], (4 << 28) | (1920 - 1));
    assert_eq!(veb_surf[3], GPU as u32);
    assert_eq!(veb_surf[5], 1080);

    let sfc = &g.media_packets[2];
    // Gen12 mhw_sfc_hwcmd_g12_X.h: SfcPipeMode[3:0] = 0 (VEBOX), BT.709 bit 8 = 1.
    assert_eq!(sfc[1], 1 << 8);
    assert_eq!(sfc[2], ((1080 - 1) << 16) | (1920 - 1));
    assert_eq!(sfc[3], (1 << 0) | (1 << 4));
    assert_eq!(sfc[4], (STRIDE as u32) - 1);
    assert_eq!(sfc[14], (GPU + SPAN) as u32);
    assert_eq!(sfc[15], ((GPU + SPAN) >> 32) as u32);

    // Reject wrong engine / invalid surface pairings cleanly.
    assert_eq!(VeboxSfcJob::new(dst, src, true), Err(Error::BadArgument));
}
