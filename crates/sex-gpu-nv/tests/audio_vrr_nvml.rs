// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Integration and unit tests for NVIDIA HDMI 2.1 Audio (`01:00.1` `10de:228b`),
//! VRR / G-Sync (48–360 Hz + LFC), CTA-861.3 HDR10 InfoFrames, NVML telemetry
//! & PMU counters, and Zero-Copy Cross-Engine Capability Interop.

use sex_gpu_nv::display_hdmi_audio_vrr::{
    bt2020_primaries, speaker_alloc, validate_eld, AudioBitDepth, AudioClockRegen,
    AudioSampleRate, DisplayAudioError, EldDescriptor, HdaHdmiStreamConfig, HdmiLinkMode,
    Hdr10InfoFrame, HdrEotf, ShortAudioDescriptor, VrrTimingConfig, AUDIO_INFOFRAME_SIZE,
    AUDIO_INFOFRAME_TYPE, HDR10_INFOFRAME_PAYLOAD_LEN, HDR10_INFOFRAME_SIZE,
    HDR10_INFOFRAME_TYPE, HDR10_INFOFRAME_VERSION, NV_HDA_PCI_BDF, NV_HDA_PCI_DEVICE_GA104,
    NV_HDA_PCI_LOCATION, NV_HDA_PCI_VENDOR,
};
use sex_gpu_nv::nvml_telemetry::{
    CapRights, EngineDomain, EngineUtilization, GpuTelemetrySnapshot, InteropError,
    InteropRegistry, PState, PmuCounters,
};
use sex_gpu_nv::vram_alloc::{VramAllocator, PAGE_64K, RTX_3070_VRAM_BYTES};

#[test]
fn hdmi_audio_eld_encoding_checksum_and_r535_bridge() {
    assert_eq!(NV_HDA_PCI_VENDOR, 0x10DE);
    assert_eq!(NV_HDA_PCI_DEVICE_GA104, 0x228B);
    assert_eq!(NV_HDA_PCI_BDF, "01:00.1");
    assert_eq!(NV_HDA_PCI_LOCATION, (0x01, 0x00, 0x01));

    let rates = AudioSampleRate::Hz48000.sad_bit()
        | AudioSampleRate::Hz96000.sad_bit()
        | AudioSampleRate::Hz192000.sad_bit();
    let depths = AudioBitDepth::Bits16.sad_bit() | AudioBitDepth::Bits24.sad_bit();

    let sad_stereo = ShortAudioDescriptor::lpcm(2, rates, depths).unwrap();
    let sad_7_1 = ShortAudioDescriptor::lpcm(8, rates, depths).unwrap();
    assert_eq!(
        ShortAudioDescriptor::decode(sad_7_1.encode()),
        sad_7_1
    );
    assert_eq!(
        ShortAudioDescriptor::lpcm(1, rates, depths),
        Err(DisplayAudioError::InvalidChannels(1))
    );
    assert_eq!(
        ShortAudioDescriptor::lpcm(9, rates, depths),
        Err(DisplayAudioError::InvalidChannels(9))
    );

    let eld = EldDescriptor {
        vendor: *b"DEL",
        product_code: 0xA1B2,
        port_id: 0x0001_0002_0003_0004,
        monitor_name: b"AW3225QF".to_vec(),
        speaker_allocation: speaker_alloc::SURROUND_7_1,
        audio_sync_delay_2ms: 4,
        hdcp: true,
        supports_ai: true,
        sads: vec![sad_stereo, sad_7_1],
    };

    let encoded = eld.encode().unwrap();
    assert_eq!(encoded.bytes.len() % 4, 0);
    assert_eq!(encoded.bytes.len(), 4 + usize::from(encoded.baseline_dwords) * 4);
    assert_eq!(encoded.bytes[0] >> 3, 2); // ELD_Ver = 2
    assert_eq!(encoded.bytes[4] & 0x1F, 8); // MNL = "AW3225QF".len()
    assert_eq!((encoded.bytes[5] >> 4) & 0x0F, 2); // 2 SADs
    assert_eq!(encoded.bytes[7], speaker_alloc::SURROUND_7_1);
    validate_eld(&encoded).unwrap();

    // Flipping any byte must fail checksum verification.
    let mut corrupted = encoded.clone();
    corrupted.bytes[20] ^= 0x01;
    assert_eq!(
        validate_eld(&corrupted),
        Err(DisplayAudioError::InvalidEld("ELD checksum mismatch"))
    );

    // Bridge to R535 SET_ELD_AUDIO_CAPS (120-byte parameter block).
    let r535 = eld
        .to_r535_eld_params(0x0000_0001, 0, AudioSampleRate::Hz192000)
        .unwrap();
    assert_eq!(u32::from_le_bytes(r535[4..8].try_into().unwrap()), 1);
    assert_eq!(
        u32::from_le_bytes(r535[8..12].try_into().unwrap()) as usize,
        encoded.bytes.len()
    );
    assert_eq!(u32::from_le_bytes(r535[108..112].try_into().unwrap()), 7); // 192 kHz CEA code
    assert_eq!(u32::from_le_bytes(r535[112..116].try_into().unwrap()), 3); // PD=1, ELDV=1
    assert_eq!(u32::from_le_bytes(r535[116..120].try_into().unwrap()), 0); // head 0
}

#[test]
fn hdmi_2_1_audio_clock_regen_tmds_and_frl_and_hda_stream() {
    let rates = [
        AudioSampleRate::Hz48000,
        AudioSampleRate::Hz96000,
        AudioSampleRate::Hz192000,
    ];

    // TMDS integer clocks (74.25 MHz, 148.5 MHz, 297 MHz, 594 MHz).
    for tmds_khz in [74_250u32, 148_500, 297_000, 594_000] {
        let link = HdmiLinkMode::Tmds {
            tmds_clock_khz: tmds_khz,
        };
        let clk = link.reference_clock_hz().unwrap();
        for rate in rates {
            let acr = AudioClockRegen::compute(rate, link).unwrap();
            assert!(acr.fits_20bit());
            assert_eq!(acr.reconstructed_sample_rate_hz(clk), rate.hz() as u64);
        }
    }

    // TMDS 1000/1001 fractional clocks (e.g., 148.352 MHz, 593.407 MHz).
    for (tmds_khz, exact_hz) in [(148_352u32, 148_351_648u64), (593_407, 593_406_593)] {
        let link = HdmiLinkMode::Tmds {
            tmds_clock_khz: tmds_khz,
        };
        for rate in rates {
            let acr = AudioClockRegen::compute(rate, link).unwrap();
            assert!(acr.fits_20bit());
            let recon = acr.reconstructed_sample_rate_hz(exact_hz);
            assert!(
                recon.abs_diff(rate.hz() as u64) <= 1,
                "fractional TMDS ACR drift too large: {recon} vs {}",
                rate.hz()
            );
        }
    }

    // HDMI 2.1 FRL modes: 9, 18, 24, 32, 40, 48 Gbps.
    for (lanes, lane_rate, total_gbps) in [
        (3u8, 3u8, 9u8),
        (3, 6, 18),
        (4, 6, 24),
        (4, 8, 32),
        (4, 10, 40),
        (4, 12, 48),
    ] {
        let link = HdmiLinkMode::Frl {
            lane_rate_gbps: lane_rate,
            lanes,
        };
        assert_eq!(link.frl_bandwidth_gbps(), Some(total_gbps));
        let char_clk = link.reference_clock_hz().unwrap();
        for rate in rates {
            let acr = AudioClockRegen::compute(rate, link).unwrap();
            assert!(acr.fits_20bit());
            assert_eq!(acr.reconstructed_sample_rate_hz(char_clk), rate.hz() as u64);
        }
    }

    // Invalid FRL mode rejected.
    assert_eq!(
        AudioClockRegen::compute(
            AudioSampleRate::Hz48000,
            HdmiLinkMode::Frl {
                lane_rate_gbps: 12,
                lanes: 3
            }
        ),
        Err(DisplayAudioError::InvalidLinkClock)
    );

    // HDA stream format word & CTA-861 Audio InfoFrame across 2..=8 channels.
    let stream = HdaHdmiStreamConfig::new_ga104(
        2,
        8,
        AudioSampleRate::Hz192000,
        AudioBitDepth::Bits24,
        HdmiLinkMode::Frl {
            lane_rate_gbps: 12,
            lanes: 4,
        },
    )
    .unwrap();
    // 192 kHz (0b011 << 11 = 0x1800) | 24-bit (0b011 << 4 = 0x0030) | 7 (8ch - 1 = 0x0007)
    assert_eq!(stream.hda_format_word(), 0x1837);
    assert_eq!(stream.cea_channel_allocation(), 0x13);

    let audio_if = stream.encode_audio_infoframe();
    assert_eq!(audio_if.len(), AUDIO_INFOFRAME_SIZE);
    assert_eq!(audio_if[0], AUDIO_INFOFRAME_TYPE);
    assert_eq!(audio_if[4], 7); // 8 channels - 1
    assert_eq!(audio_if[7], 0x13); // 7.1 speaker allocation
    assert_eq!(audio_if.iter().fold(0u8, |a, &b| a.wrapping_add(b)), 0);
}

#[test]
fn vrr_gsync_48_to_360hz_front_porch_and_lfc_doubling() {
    // 1080p 360 Hz G-Sync esports panel:
    // htotal = 2080, vactive = 1080, vfp_min = 3, vsync = 5, vbp = 37 => vtotal_min = 1125
    // pixel_clock = 2080 * 1125 * 360 = 842_400_000 Hz
    let vrr = VrrTimingConfig::new(842_400_000, 2080, 1080, 3, 5, 37, 48, 360).unwrap();
    assert!(vrr.lfc_supported());
    assert_eq!(vrr.vtotal_min, 1125);
    // At 48 Hz: 842_400_000 / (2080 * 48) = 8437.5 => ceil = 8438 lines.
    assert_eq!(vrr.vtotal_max, 8438);
    assert_eq!(vrr.vfront_porch_max, 8438 - (1080 + 5 + 37));

    // Native 360 Hz: minimum front porch, no LFC.
    let t360 = vrr.compute_frame_timing(360_000);
    assert!(!t360.lfc_active);
    assert_eq!(t360.lfc_multiplier, 1);
    assert_eq!(t360.vtotal, 1125);
    assert_eq!(t360.vfront_porch, 3);

    // Native 144 Hz: extended front porch, no LFC.
    let t144 = vrr.compute_frame_timing(144_000);
    assert!(!t144.lfc_active);
    assert_eq!(t144.lfc_multiplier, 1);
    assert_eq!(t144.panel_refresh_mhz, 144_000);
    assert_eq!(t144.vtotal, 2813); // 842_400_000 / (2080 * 144) = 2812.5 -> 2813
    assert!(t144.vfront_porch > t360.vfront_porch);

    // LFC frame-doubling at 30 Hz (< 48 Hz min) -> 2x = 60 Hz!
    let t30 = vrr.compute_frame_timing(30_000);
    assert!(t30.lfc_active);
    assert_eq!(t30.lfc_multiplier, 2);
    assert_eq!(t30.panel_refresh_mhz, 60_000);
    assert_eq!(t30.vtotal, 6750); // 842_400_000 / (2080 * 60) = 6750 exact

    // LFC frame-tripling at 20 Hz -> 3x = 60 Hz!
    let t20 = vrr.compute_frame_timing(20_000);
    assert!(t20.lfc_active);
    assert_eq!(t20.lfc_multiplier, 3);
    assert_eq!(t20.panel_refresh_mhz, 60_000);
    assert_eq!(t20.vtotal, 6750);

    // Above max Hz clamps cleanly to 360 Hz.
    let t500 = vrr.compute_frame_timing(500_000);
    assert!(!t500.lfc_active);
    assert_eq!(t500.panel_refresh_mhz, 360_000);
    assert_eq!(t500.vtotal, vrr.vtotal_min);

    // Out-of-bounds refresh range rejected.
    assert!(VrrTimingConfig::new(842_400_000, 2080, 1080, 3, 5, 37, 30, 360).is_err());
    assert!(VrrTimingConfig::new(842_400_000, 2080, 1080, 3, 5, 37, 48, 480).is_err());
}

#[test]
fn cta861_3_hdr10_infoframe_30_byte_exact_and_checksum() {
    // BT.2020 + D65 + SMPTE ST 2084 PQ, 1000 nits max / 0.0005 nits min (5 * 0.0001),
    // MaxCLL = 1000 nits, MaxFALL = 400 nits.
    let hdr = Hdr10InfoFrame::bt2020_pq(1000, 5, 1000, 400);
    let pkt = hdr.encode();

    assert_eq!(pkt.len(), HDR10_INFOFRAME_SIZE);
    assert_eq!(pkt[0], HDR10_INFOFRAME_TYPE); // 0x87
    assert_eq!(pkt[1], HDR10_INFOFRAME_VERSION); // 0x01
    assert_eq!(pkt[2], HDR10_INFOFRAME_PAYLOAD_LEN); // 26
    assert_eq!(pkt[4], HdrEotf::SmpteSt2084Pq as u8); // 2
    assert_eq!(pkt[5], 0x00); // Static Metadata Type 1

    // Checksum over all 30 bytes must be 0 mod 256.
    assert!(Hdr10InfoFrame::verify_checksum(&pkt));
    assert_eq!(pkt.iter().fold(0u8, |a, &b| a.wrapping_add(b)), 0);

    // Exact BT.2020 coordinates & luminance fields.
    assert_eq!(u16::from_le_bytes([pkt[6], pkt[7]]), bt2020_primaries::GREEN.x);
    assert_eq!(u16::from_le_bytes([pkt[8], pkt[9]]), bt2020_primaries::GREEN.y);
    assert_eq!(u16::from_le_bytes([pkt[10], pkt[11]]), bt2020_primaries::BLUE.x);
    assert_eq!(u16::from_le_bytes([pkt[12], pkt[13]]), bt2020_primaries::BLUE.y);
    assert_eq!(u16::from_le_bytes([pkt[14], pkt[15]]), bt2020_primaries::RED.x);
    assert_eq!(u16::from_le_bytes([pkt[16], pkt[17]]), bt2020_primaries::RED.y);
    assert_eq!(
        u16::from_le_bytes([pkt[18], pkt[19]]),
        bt2020_primaries::WHITE_D65.x
    );
    assert_eq!(
        u16::from_le_bytes([pkt[20], pkt[21]]),
        bt2020_primaries::WHITE_D65.y
    );
    assert_eq!(u16::from_le_bytes([pkt[22], pkt[23]]), 1000);
    assert_eq!(u16::from_le_bytes([pkt[24], pkt[25]]), 5);
    assert_eq!(u16::from_le_bytes([pkt[26], pkt[27]]), 1000);
    assert_eq!(u16::from_le_bytes([pkt[28], pkt[29]]), 400);

    // Round-trip decode.
    assert_eq!(Hdr10InfoFrame::decode(&pkt).unwrap(), hdr);

    // Single-bit corruption must fail checksum verification.
    let mut bad = pkt;
    bad[22] ^= 0x01;
    assert!(!Hdr10InfoFrame::verify_checksum(&bad));
    assert!(Hdr10InfoFrame::decode(&bad).is_err());
}

#[test]
fn nvml_telemetry_snapshot_pmu_counters_and_nvidia_smi_formatting() {
    let mut vram = VramAllocator::new(0x0010_0000, RTX_3070_VRAM_BYTES - 0x0010_0000).unwrap();
    let _buf = vram.alloc(512 * 1024 * 1024, PAGE_64K, 7).unwrap();
    let stats = vram.stats();

    let pmu_t0 = PmuCounters {
        sm_active_cycles: 1_000_000,
        sm_elapsed_cycles: 1_250_000,
        warps_launched: 50_000,
        instructions_executed: 2_500_000,
        l1_cache_hits: 90_000,
        l1_cache_misses: 10_000,
        l2_cache_hits: 85_000,
        l2_cache_misses: 15_000,
        dram_read_bytes: 100_000_000,
        dram_write_bytes: 50_000_000,
        tensor_core_cycles: 400_000,
    };
    let pmu_t1 = PmuCounters {
        sm_active_cycles: 2_800_000,
        sm_elapsed_cycles: 3_250_000,
        warps_launched: 140_000,
        instructions_executed: 7_900_000,
        l1_cache_hits: 270_000,
        l1_cache_misses: 30_000,
        l2_cache_hits: 255_000,
        l2_cache_misses: 45_000,
        dram_read_bytes: 340_000_000,
        dram_write_bytes: 170_000_000,
        tensor_core_cycles: 1_200_000,
    };
    let delta = pmu_t1.delta(&pmu_t0);
    assert_eq!(delta.sm_active_bps(), 9_000); // 1.8M / 2.0M = 90.00%
    assert_eq!(delta.l1_hit_rate_bps(), 9_000); // 90.00%
    assert_eq!(delta.l2_hit_rate_bps(), 8_500); // 85.00%
    assert_eq!(delta.ipc_x1000(), 3_000); // 5.4M / 1.8M = 3.000 IPC

    assert_eq!(PState::from_u8(0), Some(PState::P0));
    assert_eq!(PState::from_u8(8), Some(PState::P8));
    assert_eq!(PState::from_u8(9), None);

    let snap = GpuTelemetrySnapshot::from_vram_stats(
        "NVIDIA GeForce RTX 3070 Laptop GPU",
        "01:00.0",
        1770,
        7000,
        PState::P0,
        68,
        81,
        125_400,
        140_000,
        3450,
        72,
        EngineUtilization::new(92, 18, 44, 65),
        stats,
        delta,
    );

    assert_eq!(snap.vram_used_mib(), 512);
    assert!(!snap.is_power_capped());
    assert!(!snap.is_thermal_throttling(87));
    assert!(snap.is_thermal_throttling(80));

    let smi = snap.format_nvidia_smi();
    assert!(smi.contains("NVIDIA GeForce RTX 3070 Laptop GPU (01:00.0)"));
    assert!(smi.contains("Perf: P0 | Clocks: SM 1770 MHz, MEM 7000 MHz"));
    assert!(smi.contains("Temp: GPU 68C, Hotspot 81C | Fan: 72% (3450 RPM)"));
    assert!(smi.contains("Power: 125.4W / 140.0W"));
    assert!(smi.contains("VRAM: 512MiB /"));
    assert!(smi.contains("Util: SM 92%, Copy 18%, NVDEC 44%, NVENC 65%"));
    assert!(smi.contains("PMU: SM-Active 90.00%, L2-Hit 85.00%"));
}

#[test]
fn zero_copy_cross_engine_nvdec_cuda_vulkan_display_interop_and_revocation() {
    let mut vram = VramAllocator::new(0x0100_0000, 1024 * 1024 * 1024).unwrap();
    let mut registry = InteropRegistry::new();

    // PD 101 allocates a 4K HDR10 NV12/P010 surface in GDDR6.
    let frame_alloc = vram.alloc(32 * 1024 * 1024, PAGE_64K, 101).unwrap();
    // Unrelated PD 202 allocates its own surface to verify revocation isolation.
    let other_alloc = vram.alloc(16 * 1024 * 1024, PAGE_64K, 202).unwrap();
    let other_handle = registry.export(other_alloc, EngineDomain::Vulkan, CapRights::ALL);

    // 1. NVDEC exports the decoded GDDR6 surface (ref_count = 1).
    let nvdec_cap = registry.export(frame_alloc, EngineDomain::Nvdec, CapRights::ALL);
    assert_eq!(registry.ref_count(nvdec_cap).unwrap(), 1);

    // 2. NVDEC grants to sex-cuda (PD 102) for AI upscaling/tonemapping (R/W).
    let cuda_cap = registry
        .grant(
            nvdec_cap,
            EngineDomain::Cuda,
            102,
            CapRights::READ.union(CapRights::WRITE),
        )
        .unwrap();
    assert_eq!(cuda_cap.vram_addr, frame_alloc.addr);
    assert_eq!(cuda_cap.vram_size, frame_alloc.size);
    assert_eq!(registry.ref_count(nvdec_cap).unwrap(), 2);

    // 3. CUDA grants to Vulkan (PD 103) for compositing (READ only — attenuated).
    let vulkan_cap = registry
        .grant(cuda_cap, EngineDomain::Vulkan, 103, CapRights::READ)
        .unwrap();
    assert_eq!(vulkan_cap.vram_addr, frame_alloc.addr);
    assert_eq!(registry.ref_count(nvdec_cap).unwrap(), 3);

    // Attenuation check: Vulkan (READ-only) cannot escalate to WRITE or SCANOUT.
    assert_eq!(
        registry.grant(vulkan_cap, EngineDomain::Nvenc, 104, CapRights::WRITE),
        Err(InteropError::InsufficientRights {
            required: CapRights::WRITE,
            held: CapRights::READ,
        })
    );

    // 4. NVDEC grants SCANOUT + READ to sexdisplay (PD 104).
    let display_cap = registry
        .grant(
            nvdec_cap,
            EngineDomain::Display,
            104,
            CapRights::READ.union(CapRights::SCANOUT),
        )
        .unwrap();
    assert_eq!(display_cap.vram_addr, frame_alloc.addr);
    assert_eq!(registry.ref_count(nvdec_cap).unwrap(), 4);

    // Verify zero copies and zero syscalls across the entire 4-engine chain.
    assert_eq!(registry.copies_performed(), 0);
    assert_eq!(registry.syscalls_performed(), 0);

    // Every engine resolves to the EXACT same physical GDDR6 allocation.
    assert_eq!(
        registry
            .resolve(nvdec_cap, EngineDomain::Nvdec, CapRights::WRITE)
            .unwrap(),
        frame_alloc
    );
    assert_eq!(
        registry
            .resolve(cuda_cap, EngineDomain::Cuda, CapRights::READ.union(CapRights::WRITE))
            .unwrap(),
        frame_alloc
    );
    assert_eq!(
        registry
            .resolve(vulkan_cap, EngineDomain::Vulkan, CapRights::READ)
            .unwrap(),
        frame_alloc
    );
    assert_eq!(
        registry
            .resolve(display_cap, EngineDomain::Display, CapRights::SCANOUT)
            .unwrap(),
        frame_alloc
    );

    // Domain mismatch and forged generation must be rejected.
    assert_eq!(
        registry.resolve(vulkan_cap, EngineDomain::Display, CapRights::READ),
        Err(InteropError::DomainMismatch {
            expected: EngineDomain::Display,
            actual: EngineDomain::Vulkan,
        })
    );
    let mut forged = display_cap;
    forged.generation ^= 0xDEAD;
    assert_eq!(
        registry.resolve(forged, EngineDomain::Display, CapRights::SCANOUT),
        Err(InteropError::InvalidHandle)
    );

    // Active domains list includes all 4 engines.
    let domains = registry.active_domains(nvdec_cap).unwrap();
    assert_eq!(domains.len(), 4);
    assert!(domains.contains(&EngineDomain::Nvdec));
    assert!(domains.contains(&EngineDomain::Cuda));
    assert!(domains.contains(&EngineDomain::Vulkan));
    assert!(domains.contains(&EngineDomain::Display));

    // Release one handle (Vulkan) -> ref_count drops to 3, allocation stays live.
    assert_eq!(registry.release(vulkan_cap).unwrap(), None);
    assert_eq!(registry.ref_count(nvdec_cap).unwrap(), 3);
    assert!(!registry.is_live(vulkan_cap));

    // Owner PD 101 faults / exits -> INSTANT REVOCATION across ALL remaining engines!
    let report = registry.revoke_owner(101);
    assert_eq!(report.owner_pd, 101);
    assert_eq!(report.revoked_allocations, 1);
    assert_eq!(report.revoked_handles, 3); // nvdec + cuda + display
    assert_eq!(report.reclaimed_vram_bytes, frame_alloc.size);
    assert_eq!(report.allocations_to_free, vec![frame_alloc]);

    // Every revoked handle immediately returns InteropError::Revoked.
    for (cap, dom) in [
        (nvdec_cap, EngineDomain::Nvdec),
        (cuda_cap, EngineDomain::Cuda),
        (display_cap, EngineDomain::Display),
    ] {
        assert!(!registry.is_live(cap));
        assert_eq!(
            registry.resolve(cap, dom, CapRights::READ),
            Err(InteropError::Revoked {
                handle_id: cap.id,
                owner_pd: 101,
            })
        );
    }

    // Reclaim freed GDDR6 extent cleanly in VramAllocator.
    for alloc in report.allocations_to_free {
        vram.free(alloc.addr).unwrap();
    }

    // Unrelated PD 202 remains completely unaffected and drops cleanly on last release.
    assert!(registry.is_live(other_handle));
    assert_eq!(
        registry
            .resolve(other_handle, EngineDomain::Vulkan, CapRights::READ)
            .unwrap(),
        other_alloc
    );
    let final_alloc = registry.release(other_handle).unwrap().unwrap();
    assert_eq!(final_alloc, other_alloc);
    vram.free(final_alloc.addr).unwrap();
    assert_eq!(vram.stats().allocated_bytes, 0);
}
