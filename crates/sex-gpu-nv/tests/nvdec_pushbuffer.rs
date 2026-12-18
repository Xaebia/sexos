// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Golden pushbuffer, VA lease binding, and honest capability probe tests
//! for NVIDIA NVDEC (`0xC4B0` / `0xC7B0`).

use sex_gpu_nv::nvdec::*;
use sex_gpu_nv::vas_map::{PinTable, VA_USABLE_START};
use sex_satin::push;

#[test]
fn c7b0_ampere_av1_and_c4b0_h264_golden_pushbuffers() {
    let bitstream = BitstreamBuffer::new(0x1_2000_1000, 0x0010_0000).unwrap();
    let out_surf = NvdecSurfaceSlot::new(0, 0x1_2100_0000, 0x1_2200_0000).unwrap();
    let ref_surf = NvdecSurfaceSlot::new(1, 0x1_2300_0000, 0x1_2400_0000).unwrap();
    let pic_setup_va = 0x1_2020_0000u64;
    let push_va = 0x1_2030_0000u64;
    let fence_va = 0x1_2040_0000u64;

    let params = NvdecFrameDecodeParams {
        class: NvdecClass::AmpereC7B0,
        subchannel: SUBC_NVDEC,
        codec: NvdecCodecAppId::Av1,
        bitstream,
        drv_pic_setup_va: pic_setup_va,
        slice_offsets_va: Some(0x1_2021_0000),
        coloc_data_va: None,
        filter_buffer_va: None,
        status_va: Some(0x1_2022_0000),
        target_picture_index: 0,
        output_surface: out_surf,
        fence: Some((fence_va, 0xdead_0001)),
        error_conceal: true,
        awaken: true,
    };

    let mut words = [0u32; NvdecPushbufferBuilder::MAX_WORDS];
    let pkt = NvdecPushbufferBuilder::build(&params, &[ref_surf], push_va, &mut words).unwrap();
    assert_eq!(pkt.push_va, push_va);
    assert_eq!(
        pkt.gpfifo_entry,
        push::try_gp_entry(push_va, pkt.words_len as u32).unwrap()
    );

    // Check golden method words in exact emission order.
    let w = &words[..pkt.words_len];
    assert_eq!(w[0], push::header(1, SUBC_NVDEC, method::SET_OBJECT, 1));
    assert_eq!(w[1], NVDEC_CLASS);
    assert_eq!(w[2], push::header(1, SUBC_NVDEC, method::SET_APPLICATION_ID, 1));
    assert_eq!(w[3], NvdecCodecAppId::Av1 as u32);
    assert_eq!(w[4], push::header(1, SUBC_NVDEC, method::SET_CONTROL_PARAMS, 1));
    assert_eq!(w[5], (NvdecCodecAppId::Av1 as u32) | (1 << 5) | (1 << 8));
    assert_eq!(w[6], push::header(1, SUBC_NVDEC, method::SET_IN_BUF_BASE_OFFSET, 1));
    assert_eq!(w[7], bitstream.offset_256());
    assert_eq!(w[8], push::header(1, SUBC_NVDEC, method::SET_PICTURE_INDEX, 1));
    assert_eq!(w[9], 0);
    assert_eq!(w[10], push::header(1, SUBC_NVDEC, method::SET_DRV_PIC_SETUP_OFFSET, 1));
    assert_eq!(w[11], (pic_setup_va >> 8) as u32);

    // Verify EXECUTE and SEMAPHORE tail.
    let exec_hdr = push::header(1, SUBC_NVDEC, method::EXECUTE, 1);
    let exec_pos = w.iter().position(|&x| x == exec_hdr).expect("EXECUTE header");
    assert_eq!(w[exec_pos + 1], EXECUTE_NOTIFY | EXECUTE_AWAKEN);
    assert_eq!(w[exec_pos + 2], push::header(1, SUBC_NVDEC, method::SEMAPHORE_A, 4));
    assert_eq!(w[exec_pos + 3], (fence_va >> 32) as u32);
    assert_eq!(w[exec_pos + 4], fence_va as u32);
    assert_eq!(w[exec_pos + 5], 0xdead_0001);
    assert_eq!(w[exec_pos + 6], SEMAPHORE_D_RELEASE_32BIT);
    assert_eq!(
        SEMAPHORE_D_RELEASE_32BIT,
        sex_satin::push::REPORT_SEMAPHORE_D_ONE_WORD
    );

    // Also verify Turing 0xC4B0 H.264 class allocation & pushbuffer.
    let mut c4_words = [0u32; NvdecPushbufferBuilder::MAX_WORDS];
    let c4_params = NvdecFrameDecodeParams {
        class: NvdecClass::TuringC4B0,
        codec: NvdecCodecAppId::H264,
        slice_offsets_va: None,
        status_va: None,
        fence: None,
        ..params
    };
    let c4_pkt = NvdecPushbufferBuilder::build(&c4_params, &[], push_va, &mut c4_words).unwrap();
    assert_eq!(c4_words[1], TURING_NVDEC_CLASS);
    assert_eq!(c4_words[3], NvdecCodecAppId::H264 as u32);
    assert!(c4_pkt.words_len < pkt.words_len);

    // Check C4B0 alloc frame encoding & reply correlation.
    let alloc = encode_alloc_frame(0x10, 0x20, 0x30, TURING_NVDEC_CLASS, &BspAllocParams::for_nvdec0()).unwrap();
    let receipt = verify_alloc_reply(&alloc, &alloc).unwrap();
    assert_eq!(receipt.class, TURING_NVDEC_CLASS);
}

#[test]
fn nvdec_va_lease_binds_safely_alongside_nvk_without_overlap() {
    let mut pins = PinTable::boxed();
    let nvk_caller = 10u32;
    let media_caller = 20u32;

    // Existing Mesa NVK mapping at VA_USABLE_START..+64KiB.
    let nvk_obj = pins.insert(nvk_caller, 0x8000_0000, 16).unwrap();
    pins.record_bind(VA_USABLE_START, 16 * 4096, nvk_obj).unwrap();

    let bs_obj = pins.insert(media_caller, 0x8100_0000, 16).unwrap();
    let pic_obj = pins.insert(media_caller, 0x8200_0000, 4).unwrap();
    let surf_obj = pins.insert(media_caller, 0x8300_0000, 64).unwrap();

    // Attempt colliding with NVK's mapping must be rejected with zero side effects.
    let colliding = NvdecLeaseSpec {
        caller_pd: media_caller,
        bitstream_object: bs_obj,
        bitstream_va: VA_USABLE_START,
        bitstream_bytes: 16 * 4096,
        pic_setup_object: pic_obj,
        pic_setup_va: VA_USABLE_START + 0x2_0000,
        pic_setup_bytes: 4 * 4096,
        surface_object: surf_obj,
        surface_va: VA_USABLE_START + 0x4_0000,
        surface_bytes: 64 * 4096,
    };
    assert!(NvdecVaLease::bind(&mut pins, &colliding).is_err());

    // Attempt touching R535 reserved PD1 slot (< VA_USABLE_START) must be rejected.
    let reserved = NvdecLeaseSpec {
        bitstream_va: 0x1_0000_0000,
        ..colliding
    };
    assert!(NvdecVaLease::bind(&mut pins, &reserved).is_err());

    // Cross-caller object spoofing must be rejected (Rule 2/3).
    let spoofed = NvdecLeaseSpec {
        bitstream_object: nvk_obj,
        bitstream_va: VA_USABLE_START + 0x1_0000,
        ..colliding
    };
    assert!(NvdecVaLease::bind(&mut pins, &spoofed).is_err());

    // Valid isolated NVDEC VA lease succeeds cleanly, and Mesa NVK mapping stays intact.
    let valid = NvdecLeaseSpec {
        bitstream_va: VA_USABLE_START + 0x1_0000,
        ..colliding
    };
    let lease = NvdecVaLease::bind(&mut pins, &valid).unwrap();
    assert!(pins.is_mapped(VA_USABLE_START));
    assert!(pins.is_mapped(valid.bitstream_va));
    assert!(pins.is_mapped(valid.pic_setup_va));
    assert!(pins.is_mapped(valid.surface_va));

    // Unbind releases all NVDEC pins cleanly while preserving NVK's pin & mapping.
    lease.unbind(&mut pins).unwrap();
    assert!(pins.remove_if_unbound(bs_obj).is_ok());
    assert!(pins.remove_if_unbound(pic_obj).is_ok());
    assert!(pins.remove_if_unbound(surf_obj).is_ok());
    assert!(pins.is_mapped(VA_USABLE_START));
}

#[test]
fn nvdec_hw_probe_honest_reporting() {
    assert!(!NvdecHwProbe::probe_class_list(&[], None).is_available());

    let desc = NvdecEngineDescriptor::ga104_nvdec(0, 4, 0x905000).unwrap();
    assert_eq!(
        NvdecHwProbe::probe_class_list(&[0xc56f, 0xc797, NVDEC_CLASS], Some(desc)),
        NvdecHwProbe::Available {
            class: NvdecClass::AmpereC7B0,
            engine_instance: 0,
            supports_h264: true,
            supports_hevc: true,
            supports_vp9: true,
            supports_av1: true,
        }
    );

    assert_eq!(
        NvdecHwProbe::probe_class_list(&[TURING_NVDEC_CLASS], None),
        NvdecHwProbe::Available {
            class: NvdecClass::TuringC4B0,
            engine_instance: 0,
            supports_h264: true,
            supports_hevc: true,
            supports_vp9: true,
            supports_av1: false,
        }
    );
}
