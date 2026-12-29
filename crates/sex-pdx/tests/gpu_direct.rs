// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Host contract tests for GPUDirect Storage (`0xC7B5` CE2) and `VK_SEXOS_surface` Swapchain.

use sex_pdx::gpu_direct::*;

#[test]
fn direct_transfer_limits_reject_bad_configs() {
    let base = DirectTransferLimits::RTX3070_DEFAULT;
    assert_eq!(base.validate(), Ok(()));

    assert_eq!(
        DirectTransferLimits { min_transfer_bytes: 2048, ..base }.validate(),
        Err(GpuDirectError::InvalidLimits)
    );
    assert_eq!(
        DirectTransferLimits { max_transfer_bytes: MAX_TRANSFER_BYTES + PAGE_BYTES, ..base }
            .validate(),
        Err(GpuDirectError::InvalidLimits)
    );
    assert_eq!(
        DirectTransferLimits { max_in_flight: 0, ..base }.validate(),
        Err(GpuDirectError::InvalidLimits)
    );
    assert_eq!(
        DirectTransferLimits { copy_engine_class: 0xC5B5, ..base }.validate(),
        Err(GpuDirectError::InvalidLimits)
    );
    assert_eq!(
        DirectTransferLimits { max_loan_window_bytes: 32 * 1024 * 1024, ..base }.validate(),
        Err(GpuDirectError::InvalidLimits)
    );
}

#[test]
fn gds_streaming_llm_weight_chunks_roundtrip() {
    let limits = DirectTransferLimits::RTX3070_DEFAULT;
    // Simulate streaming 4 consecutive 32 MiB chunks from NVMe into GDDR6 VRAM.
    let chunk_bytes: u64 = 32 * 1024 * 1024;
    let base_lba: u64 = 1_048_576;
    let base_vram: u64 = 0x0000_0004_0000_0000;

    for i in 0..4u64 {
        let req = StorageToVramRequest {
            loan_object: 0x5000 + i as u32,
            offset: (i % 2) * chunk_bytes, // double-buffered inside 128 MiB dma_lend window
            byte_len: chunk_bytes,
            target_vram_va: base_vram + i * chunk_bytes,
            start_lba: base_lba + i * (chunk_bytes / 4096),
            sector_size: 4096,
            flags: GDS_FLAG_CE2_ASYNC | GDS_FLAG_BYPASS_L2 | GDS_FLAG_FENCE_AFTER,
        };
        let words = req.encode_words(&limits).unwrap();
        let decoded = StorageToVramRequest::decode_words(words, &limits).unwrap();
        assert_eq!(decoded, req);
        assert_eq!(decoded.sector_count(), Ok(8192));
    }
}

#[test]
fn swapchain_all_formats_and_backings_roundtrip() {
    let caps = SexosSurfaceCaps {
        surface_id: 0x1342,
        min_image_count: 2,
        max_image_count: 4,
        max_width: 3840,
        max_height: 2160,
        max_refresh_hz: 360,
        supported_formats_mask: SwapchainFormat::ALL_MASK,
        supported_present_modes_mask: PresentMode::ALL_MASK,
        supports_direct_scanout: true,
        supports_vram_scanout: true,
    };
    let caps_words = caps.encode_words().unwrap();
    assert_eq!(SexosSurfaceCaps::decode_words(caps_words), Ok(caps));

    let formats = [
        SwapchainFormat::Xrgb8888,
        SwapchainFormat::Argb8888,
        SwapchainFormat::A2Rgb10,
        SwapchainFormat::Fp16LinearRec2020,
    ];
    let backings = [ImageBacking::DmaLend, ImageBacking::VramDirect];

    for (idx, (&format, &backing)) in formats
        .iter()
        .zip(backings.iter().cycle())
        .enumerate()
    {
        let width: u16 = 2560;
        let height: u16 = 1440;
        let stride = (width as u32) * format.bytes_per_pixel();
        let raw = (stride as u64) * (height as u64);
        let byte_len = (raw + PAGE_BYTES - 1) & !(PAGE_BYTES - 1);
        let desc = SwapchainImageDesc {
            surface_id: caps.surface_id,
            image_index: idx as u8,
            backing,
            format,
            width,
            height,
            stride_bytes: stride,
            backing_handle: 0x0000_0001_0000_0000 + (idx as u64) * 0x0400_0000,
            byte_len,
        };
        assert_eq!(desc.validate_against_caps(&caps), Ok(()));
        let words = desc.encode_words().unwrap();
        assert_eq!(SwapchainImageDesc::decode_words(words), Ok(desc));
    }
}

#[test]
fn present_token_all_modes_and_high_timeline_points() {
    let caps = SexosSurfaceCaps {
        surface_id: 99,
        min_image_count: 2,
        max_image_count: 3,
        max_width: 3840,
        max_height: 2160,
        max_refresh_hz: 240,
        supported_formats_mask: SwapchainFormat::A2Rgb10.bit_mask(),
        supported_present_modes_mask: PresentMode::ALL_MASK,
        supports_direct_scanout: true,
        supports_vram_scanout: true,
    };

    for (i, mode) in [
        PresentMode::Immediate,
        PresentMode::Mailbox,
        PresentMode::Fifo,
        PresentMode::Vrr,
    ]
    .into_iter()
    .enumerate()
    {
        let flags = PRESENT_FLAG_DIRECT_SCANOUT
            | if mode.allows_tearing() { PRESENT_FLAG_ALLOW_TEARING } else { 0 }
            | if i % 2 == 0 { PRESENT_FLAG_HDR_METADATA_DIRTY } else { 0 };
        let token = PresentToken {
            surface_id: 99,
            image_index: (i % 3) as u8,
            present_mode: mode,
            flags,
            acquire_timeline_point: u64::MAX - 10,
            release_timeline_point: u64::MAX - 9,
        };
        assert_eq!(token.validate_against_caps(&caps), Ok(()));
        let words = token.encode_words().unwrap();
        assert_eq!(PresentToken::decode_words(words), Ok(token));
    }

    // Mismatched surface_id and out-of-range image_index rejected against caps.
    let bad_surface = PresentToken {
        surface_id: 100,
        image_index: 0,
        present_mode: PresentMode::Mailbox,
        flags: PRESENT_FLAG_DIRECT_SCANOUT,
        acquire_timeline_point: 1,
        release_timeline_point: 2,
    };
    assert_eq!(bad_surface.validate_against_caps(&caps), Err(GpuDirectError::SurfaceMismatch));

    let bad_index = PresentToken {
        surface_id: 99,
        image_index: 3, // max_image_count == 3 -> valid indices 0..3
        present_mode: PresentMode::Mailbox,
        flags: PRESENT_FLAG_DIRECT_SCANOUT,
        acquire_timeline_point: 1,
        release_timeline_point: 2,
    };
    assert_eq!(bad_index.validate_against_caps(&caps), Err(GpuDirectError::InvalidImageIndex));
}

#[test]
fn nvk_object_backing_names_object_and_offset() {
    let desc = SwapchainImageDesc {
        surface_id: 5,
        image_index: 1,
        backing: ImageBacking::NvkObject,
        format: SwapchainFormat::Xrgb8888,
        width: 1920,
        height: 1080,
        stride_bytes: 7680,
        backing_handle: (0x51u64 << 32) | 3,
        byte_len: 8_294_400u64.next_multiple_of(PAGE_BYTES),
    };
    assert_eq!(desc.validate(), Ok(()));
    assert_eq!(desc.nvk_object(), Some((0x51, 3 * PAGE_BYTES)));
    let words = desc.encode_words().unwrap();
    assert_eq!(SwapchainImageDesc::decode_words(words), Ok(desc));
    // An object id of 0 is refused; other backings have no object.
    assert!(SwapchainImageDesc { backing_handle: 3, ..desc }.validate().is_err());
    assert_eq!(SwapchainImageDesc { backing: ImageBacking::DmaLend, backing_handle: 0x10_0000, ..desc }.nvk_object(), None);
}
