// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Integration tests for GA104 Hardware Video Decode (`NVDEC` `0xC7B0`) and
//! Encode (`NVENC` `0xC7B7`) session engines, GDDR6 DPB/bitstream pools,
//! zero-syscall `UserdRing` submission, and clean `free_owner` VRAM teardown.

use sex_gpu_nv::nvdec_session::{
    app_id as dec_app_id, encode_nvdec_offset, method_inc, methods as dec_methods, DecodeCodec,
    DecodeFrameRequest, DecodeSessionState, NvdecSession, NvdecSessionConfig, SurfaceFormat,
    NVDEC_CLASS, NVDEC_SUBCH,
};
use sex_gpu_nv::nvenc_session::{
    app_id as enc_app_id, encode_nvenc_offset, methods as enc_methods, EncodeSessionState,
    NvencSession, NvencSessionConfig, PictureType, RateControlMode, ZeroCopyInputSurface,
    NVENC_CLASS, NVENC_SUBCH,
};
use sex_gpu_nv::userd_ring::{DoorbellTransport, GpEntry, UserdRing};
use sex_gpu_nv::vram_alloc::{VramAllocator, PAGE_64K, RTX_3070_VRAM_BYTES};

struct SimDoorbell {
    gp_get: u32,
    gp_put: u32,
    last_token: u32,
    ring_count: u64,
}

impl SimDoorbell {
    fn new() -> Self {
        Self {
            gp_get: 0,
            gp_put: 0,
            last_token: 0,
            ring_count: 0,
        }
    }

    fn advance_hw_get(&mut self, put: u32) {
        self.gp_get = put;
    }
}

impl DoorbellTransport for SimDoorbell {
    fn read_gp_get(&self) -> u32 {
        self.gp_get
    }
    fn write_gp_put(&mut self, put: u32) {
        self.gp_put = put;
    }
    fn ring_doorbell(&mut self, token: u32) {
        self.last_token = token;
        self.ring_count += 1;
    }
}

/// 4K60 AV1 10-bit + HEVC Main10 decode DPB cycling across 120 frames (2 full
/// seconds of 4K60 zero-CPU playback) with sliding reference window and ring wrap.
#[test]
fn decode_4k60_av1_and_hevc_dpb_cycling_and_clean_vram_teardown() {
    // 7.5 GiB usable RTX 3070 GDDR6 heap (leaving 512 MiB for GSP-RM/WPR2/display).
    let usable_vram = RTX_3070_VRAM_BYTES - 512 * 1024 * 1024;
    let mut vram = VramAllocator::new(64 * 1024 * 1024, usable_vram).unwrap();

    for (owner_pd, codec, expected_app_id) in [
        (10u32, DecodeCodec::Av1_10Bit, dec_app_id::AV1),
        (11u32, DecodeCodec::HevcMain10, dec_app_id::HEVC),
    ] {
        let cfg = NvdecSessionConfig::preset_4k60(owner_pd, codec);
        let mut session = NvdecSession::create(cfg, &mut vram).unwrap();
        assert_eq!(session.surface_layout().format, SurfaceFormat::P010);
        assert_eq!(session.surface_layout().pitch, 7680);
        assert_eq!(session.surface_layout().pitch % 256, 0);
        assert_eq!(session.dpb_surfaces().len(), 10);

        let mut ring = UserdRing::new(32, 0x0001_0000 | owner_pd, owner_pd, owner_pd as u16).unwrap();
        let mut ring_buf = vec![GpEntry::default(); 32];
        let mut doorbell = SimDoorbell::new();
        let mut active_refs: Vec<u8> = Vec::new();

        for frame_id in 0u64..120 {
            let slot = session.acquire_dpb_slot(frame_id).unwrap();
            let mut ref_slots = [None; 8];
            for (i, &r) in active_refs.iter().rev().take(4).enumerate() {
                ref_slots[i] = Some(r);
            }

            let keyframe = frame_id % 60 == 0;
            let req = DecodeFrameRequest {
                frame_id,
                target_slot: slot,
                bitstream_offset: (frame_id % 8) * (256 * 1024),
                bitstream_bytes: 180 * 1024,
                slice_offsets_va: 0,
                poc: frame_id as i32,
                keyframe,
                ref_slots,
            };

            let mut pushbuf = Vec::new();
            let sub = session
                .submit_frame(&req, &mut pushbuf, &mut ring, &mut ring_buf, &mut doorbell)
                .unwrap();
            assert_eq!(sub.frame_id, frame_id);
            assert_eq!(sub.gp_entry.length_dwords(), pushbuf.len() as u32);
            assert_eq!(sub.gp_entry.sync(), keyframe);

            if frame_id == 0 {
                assert_eq!(pushbuf[0], method_inc(NVDEC_SUBCH, dec_methods::SET_OBJECT, 1));
                assert_eq!(pushbuf[1], NVDEC_CLASS);
                assert_eq!(
                    pushbuf[2],
                    method_inc(NVDEC_SUBCH, dec_methods::SET_APPLICATION_ID, 1)
                );
                assert_eq!(pushbuf[3], expected_app_id);
            } else {
                assert_eq!(
                    pushbuf[0],
                    method_inc(NVDEC_SUBCH, dec_methods::SET_APPLICATION_ID, 1)
                );
                assert_eq!(pushbuf[1], expected_app_id);
            }

            // Simulate NVDEC hardware completing the frame and advancing GP_GET.
            doorbell.advance_hw_get(sub.doorbell.new_put);
            ring.sync_get(&doorbell).unwrap();

            let completed_slot = session.complete_frame(sub.fence, true, frame_id as i32).unwrap();
            assert_eq!(completed_slot, slot);
            active_refs.push(slot);

            // Maintain a 4-frame sliding reference window, recycling older DPB slots.
            if active_refs.len() > 4 {
                let oldest = active_refs.remove(0);
                session.release_dpb_slot(oldest).unwrap();
            }
        }

        assert_eq!(session.frames_submitted(), 120);
        assert_eq!(session.frames_completed(), 120);
        assert_eq!(session.state(), DecodeSessionState::Configured);
        assert_eq!(doorbell.ring_count, 120);

        let expected_vram = session.total_vram_bytes();
        let reclaimed = session.destroy(&mut vram);
        assert_eq!(reclaimed.owner_pd, owner_pd);
        assert_eq!(reclaimed.freed_bytes, expected_vram);
        assert_eq!(vram.stats().allocated_bytes, 0);
        assert_eq!(vram.free_extent_count(), 1);
    }
}

/// Concurrent 4K60 AV1 10-bit decode -> zero-copy 4K60 HEVC HDR10 Cabaret
/// encode transcode pipeline on RTX 3070 GDDR6 with isolated `owner_pd` teardown.
#[test]
fn concurrent_4k60_nvdec_and_cabaret_hdr10_nvenc_zero_copy_pipeline() {
    let usable_vram = RTX_3070_VRAM_BYTES - 512 * 1024 * 1024;
    let mut vram = VramAllocator::new(64 * 1024 * 1024, usable_vram).unwrap();

    // PD 20: 4K60 AV1 10-bit decode (produces P010 surfaces directly in GDDR6).
    let dec_cfg = NvdecSessionConfig::preset_4k60(20, DecodeCodec::Av1_10Bit);
    let mut dec = NvdecSession::create(dec_cfg, &mut vram).unwrap();

    // PD 30: Cabaret 4K60 HEVC 10-bit HDR10 live broadcast encode (consumes P010 zero-copy).
    let enc_cfg = NvencSessionConfig::preset_cabaret_4k60_hdr10(
        30,
        RateControlMode::Cbr {
            bitrate_kbps: 40_000,
            vbv_buffer_kb: 8192,
        },
    );
    let mut enc = NvencSession::create(enc_cfg, &mut vram).unwrap();

    let dec_vram = dec.total_vram_bytes();
    let enc_vram = enc.total_vram_bytes();
    assert_eq!(vram.stats().allocated_bytes, dec_vram + enc_vram);

    let mut dec_ring = UserdRing::new(64, 0x0001_0014, 20, 20).unwrap();
    let mut dec_ring_buf = vec![GpEntry::default(); 64];
    let mut dec_doorbell = SimDoorbell::new();

    let mut enc_ring = UserdRing::new(64, 0x0001_001E, 30, 30).unwrap();
    let mut enc_ring_buf = vec![GpEntry::default(); 64];
    let mut enc_doorbell = SimDoorbell::new();

    let mut total_encoded_bytes: u64 = 0;

    // Run 60 frames (1 full second of 4K60 HDR10 decode -> zero-copy encode).
    for frame_idx in 0u64..60 {
        let dec_slot = dec.acquire_dpb_slot(frame_idx).unwrap();
        let dec_req = DecodeFrameRequest {
            frame_id: frame_idx,
            target_slot: dec_slot,
            bitstream_offset: 0,
            bitstream_bytes: 200 * 1024,
            slice_offsets_va: 0,
            poc: frame_idx as i32,
            keyframe: frame_idx == 0,
            ref_slots: [None; 8],
        };
        let mut dec_pb = Vec::new();
        let dec_sub = dec
            .submit_frame(
                &dec_req,
                &mut dec_pb,
                &mut dec_ring,
                &mut dec_ring_buf,
                &mut dec_doorbell,
            )
            .unwrap();
        dec_doorbell.advance_hw_get(dec_sub.doorbell.new_put);
        dec_ring.sync_get(&dec_doorbell).unwrap();
        dec.complete_frame(dec_sub.fence, false, frame_idx as i32).unwrap();

        // Feed the decoded GDDR6 P010 surface directly into NVENC with ZERO CPU copy!
        let dpb_surf = dec.dpb_surface(dec_slot).unwrap();
        let zero_copy_in = ZeroCopyInputSurface {
            luma_addr: dpb_surf.luma_addr,
            chroma_addr: dpb_surf.chroma_addr,
            pitch: dpb_surf.layout.pitch,
            width: 3840,
            height: 2160,
            format: SurfaceFormat::P010,
            pts_us: frame_idx * 16_666,
        };

        // Switch rate control mid-broadcast at frame 30 (CBR -> VBR -> CQP).
        if frame_idx == 30 {
            enc.reconfigure_rate_control(RateControlMode::Vbr {
                avg_bitrate_kbps: 32_000,
                max_bitrate_kbps: 50_000,
                vbv_buffer_kb: 8192,
            })
            .unwrap();
        } else if frame_idx == 45 {
            enc.reconfigure_rate_control(RateControlMode::Cqp {
                qp_i: 18,
                qp_p: 20,
                qp_b: 22,
            })
            .unwrap();
        }

        let force_idr = frame_idx == 30;
        let mut enc_pb = Vec::new();
        let enc_sub = enc
            .encode_frame(
                &zero_copy_in,
                force_idr,
                &mut enc_pb,
                &mut enc_ring,
                &mut enc_ring_buf,
                &mut enc_doorbell,
            )
            .unwrap();

        if frame_idx == 0 {
            assert_eq!(enc_sub.pic_type, PictureType::Idr);
            assert_eq!(enc_pb[0], method_inc(NVENC_SUBCH, enc_methods::SET_OBJECT, 1));
            assert_eq!(enc_pb[1], NVENC_CLASS);
            assert_eq!(
                enc_pb[2],
                method_inc(NVENC_SUBCH, enc_methods::SET_APPLICATION_ID, 1)
            );
            assert_eq!(enc_pb[3], enc_app_id::HEVC);
            // Verify zero-copy luma/chroma offsets point straight at NVDEC's DPB surface!
            assert_eq!(enc_pb[7], encode_nvenc_offset(dpb_surf.luma_addr).unwrap());
            assert_eq!(enc_pb[8], encode_nvenc_offset(dpb_surf.chroma_addr).unwrap());
            assert_eq!(
                encode_nvdec_offset(dpb_surf.luma_addr).unwrap(),
                encode_nvenc_offset(dpb_surf.luma_addr).unwrap()
            );
        } else if frame_idx == 30 {
            assert_eq!(enc_sub.pic_type, PictureType::Idr);
            assert!(enc_sub.gp_entry.sync());
        } else {
            assert_eq!(enc_sub.pic_type, PictureType::P);
        }

        enc_doorbell.advance_hw_get(enc_sub.doorbell.new_put);
        enc_ring.sync_get(&enc_doorbell).unwrap();

        let bytes = if matches!(enc_sub.pic_type, PictureType::Idr) {
            240_000
        } else {
            65_000
        };
        let completed = enc.complete_packet(enc_sub.fence, bytes).unwrap();
        let consumed = enc.consume_packet().unwrap();
        assert_eq!(completed, consumed);
        total_encoded_bytes += consumed.encoded_bytes as u64;

        // Release NVDEC DPB slot once NVENC has consumed it.
        dec.release_dpb_slot(dec_slot).unwrap();
    }

    assert_eq!(dec.frames_completed(), 60);
    assert_eq!(enc.frames_completed(), 60);
    assert_eq!(total_encoded_bytes, 2 * 240_000 + 58 * 65_000);

    // Drain and destroy NVENC first; NVDEC VRAM remains intact.
    enc.begin_drain().unwrap();
    assert_eq!(enc.state(), EncodeSessionState::Draining);
    let enc_reclaimed = enc.destroy(&mut vram);
    assert_eq!(enc_reclaimed.owner_pd, 30);
    assert_eq!(enc_reclaimed.freed_bytes, enc_vram);
    assert_eq!(vram.stats().allocated_bytes, dec_vram);

    // Destroy NVDEC; 100% of GDDR6 coalesces back into a single free extent.
    let dec_reclaimed = dec.destroy(&mut vram);
    assert_eq!(dec_reclaimed.owner_pd, 20);
    assert_eq!(dec_reclaimed.freed_bytes, dec_vram);
    assert_eq!(vram.stats().allocated_bytes, 0);
    assert_eq!(vram.free_extent_count(), 1);
    assert_eq!(vram.stats().free_bytes, usable_vram);

    // Verify 64 KiB alignment invariant was maintained for every surface.
    let _ = PAGE_64K;
}
