// SPDX-License-Identifier: GPL-3.0-only
//! Unit tests for MediaTek MT7925 / MT7927 Wi-Fi 7 WFDMA ring & MCU firmware protocol.

use sex_wifi::mt7925::{
    claims, crc32_ieee, encode_mcu_fw_image, parse_mcu_fw_trailer, McuCmdHeader, McuRegionKind,
    McuRegionSpec, McuS2dIndex, McuSetQuery, Mt7925Chip, Mt7925Error, WfdmaDesc, WfdmaRing,
    CHIP_ID_MT7925, CHIP_ID_MT7927, DEVICE_MT7925, DEVICE_MT7925_A14, DEVICE_MT7927,
    MCU_CMD_HEADER_BYTES, MCU_CMD_MAX_PAYLOAD, MCU_FW_REGION_DESC_BYTES, MCU_FW_TRAILER_BYTES,
    MCU_PKT_TYPE_CMD, MCU_PQ_ID_FWDL, MCU_PQ_ID_WM, PCI_DEVICES, VENDOR_MEDIATEK,
    WFDMA_DESC_BYTES, WFDMA_MAX_DMA_ADDR, WFDMA_MAX_SDL0,
};

#[test]
fn pci_device_table_identifies_mt7925_variants() {
    assert_eq!(
        Mt7925Chip::identify(VENDOR_MEDIATEK, DEVICE_MT7925),
        Some(Mt7925Chip::Mt7925)
    );
    assert_eq!(
        Mt7925Chip::identify(VENDOR_MEDIATEK, DEVICE_MT7927),
        Some(Mt7925Chip::Mt7927)
    );
    assert_eq!(
        Mt7925Chip::identify(VENDOR_MEDIATEK, DEVICE_MT7925_A14),
        Some(Mt7925Chip::Mt7925A14)
    );
    assert_eq!(Mt7925Chip::identify(0x8086, DEVICE_MT7925), None);
    assert_eq!(Mt7925Chip::identify(VENDOR_MEDIATEK, 0x7921), None);
    assert!(claims(VENDOR_MEDIATEK, 0x0717));
    assert!(!claims(0x10ec, 0x0717));
    assert_eq!(PCI_DEVICES.len(), 3);
    assert_eq!(Mt7925Chip::Mt7925A14.chip_id(), CHIP_ID_MT7925);
    assert_eq!(Mt7925Chip::Mt7927.chip_id(), CHIP_ID_MT7927);
    assert_eq!(Mt7925Chip::Mt7925A14.max_bandwidth_mhz(), 160);
    assert_eq!(Mt7925Chip::Mt7927.max_bandwidth_mhz(), 320);
}

#[test]
fn wfdma_desc_roundtrip_36bit_addr_and_flags() {
    let dma_addr = 0x000a_beef_0004u64;
    let desc = WfdmaDesc::new(dma_addr, 1536, true, true, 0x1122_3344, 0x5566_7788).unwrap();
    assert_eq!(desc.sdp0(), 0xbeef_0004);
    assert_eq!(desc.sdp0_hi(), 0x0a);
    assert_eq!(desc.dma_addr(), dma_addr);
    assert_eq!(desc.sdl0(), 1536);
    assert!(desc.ls0());
    assert!(desc.ddone());
    assert_eq!(desc.sdp1_info(), 0x1122_3344);
    assert_eq!(desc.ctrl2(), 0x5566_7788);

    let wire = desc.to_le_bytes();
    assert_eq!(wire.len(), WFDMA_DESC_BYTES);
    let parsed = WfdmaDesc::from_le_bytes(wire);
    assert_eq!(parsed, desc);
    assert_eq!(WfdmaDesc::from_le_slice(&wire), Ok(desc));
    assert_eq!(
        WfdmaDesc::from_le_slice(&wire[..15]),
        Err(Mt7925Error::BadDescriptorSliceLen(15))
    );
}

#[test]
fn wfdma_desc_rejects_unaligned_zero_oversized_and_overflow_addrs() {
    assert_eq!(
        WfdmaDesc::new(0x1002, 64, true, false, 0, 0),
        Err(Mt7925Error::UnalignedDmaAddr(0x1002))
    );
    assert_eq!(
        WfdmaDesc::new(0x1000, 0, true, false, 0, 0),
        Err(Mt7925Error::ZeroLengthTransfer)
    );
    assert_eq!(
        WfdmaDesc::new(0x1000, WFDMA_MAX_SDL0 + 1, true, false, 0, 0),
        Err(Mt7925Error::TransferTooLong {
            len: usize::from(WFDMA_MAX_SDL0) + 1,
            max: usize::from(WFDMA_MAX_SDL0),
        })
    );
    assert_eq!(
        WfdmaDesc::new(WFDMA_MAX_DMA_ADDR + 1, 64, true, false, 0, 0),
        Err(Mt7925Error::DmaAddrOverflow(WFDMA_MAX_DMA_ADDR + 1 + 63))
    );
    // Segment starting inside 36-bit range but crossing the 64 GiB boundary.
    let near_end = WFDMA_MAX_DMA_ADDR - 15; // 16-byte aligned (..fff0)
    assert_eq!(
        WfdmaDesc::new(near_end, 64, true, false, 0, 0),
        Err(Mt7925Error::DmaAddrOverflow(near_end + 63))
    );
    // Segment ending exactly at WFDMA_MAX_DMA_ADDR succeeds.
    assert!(WfdmaDesc::new(WFDMA_MAX_DMA_ADDR - 63, 64, true, false, 0, 0).is_ok());
}

#[test]
fn wfdma_ring_wraparound_full_empty_and_reset() {
    let mut ring = WfdmaRing::<4>::new();
    assert_eq!(ring.capacity(), 4);
    assert_eq!(ring.available(), 4);
    assert_eq!(ring.in_flight(), 0);
    assert!(ring.is_empty());
    assert_eq!(ring.complete_next(), Err(Mt7925Error::RingEmpty));

    for i in 0..4u64 {
        let slot = ring.enqueue(0x2000 + i * 256, 128, true).unwrap();
        assert_eq!(slot, i as usize);
    }
    assert!(ring.is_full());
    assert_eq!(ring.available(), 0);
    assert_eq!(ring.in_flight(), 4);
    assert_eq!(ring.cpu_idx(), 0);
    assert_eq!(ring.dma_idx(), 0);
    assert_eq!(ring.enqueue(0x3000, 128, true), Err(Mt7925Error::RingFull));

    // Pop 2, push 2 to force power-of-2 wraparound.
    let d0 = ring.complete_next().unwrap();
    let d1 = ring.complete_next().unwrap();
    assert_eq!(d0.dma_addr(), 0x2000);
    assert_eq!(d1.dma_addr(), 0x2100);
    assert_eq!(ring.dma_idx(), 2);
    assert_eq!(ring.available(), 2);

    assert_eq!(ring.enqueue(0x4000, 256, false).unwrap(), 0);
    assert_eq!(ring.enqueue(0x4100, 512, true).unwrap(), 1);
    assert_eq!(ring.cpu_idx(), 2);
    assert!(ring.is_full());

    ring.reset();
    assert!(ring.is_empty());
    assert_eq!(ring.available(), 4);
    assert_eq!(ring.cpu_idx(), 0);
    assert_eq!(ring.dma_idx(), 0);
    assert_eq!(ring.descriptor(0), Some(&WfdmaDesc::empty()));
}

#[test]
fn wfdma_ring_complete_if_done_respects_hw_ddone_bit() {
    let mut ring = WfdmaRing::<8>::try_new().unwrap();
    let s0 = ring.enqueue(0x1_0000_0000, 64, true).unwrap();
    let s1 = ring.enqueue(0x1_0000_1000, 128, true).unwrap();
    assert_eq!(s0, 0);
    assert_eq!(s1, 1);

    assert_eq!(ring.complete_if_done(), Ok(None));
    ring.mark_hw_done(s0, Some(48)).unwrap();
    let completed = ring.complete_if_done().unwrap().unwrap();
    assert_eq!(completed.sdl0(), 48);
    assert!(completed.ddone());
    assert_eq!(ring.in_flight(), 1);
    assert_eq!(ring.complete_if_done(), Ok(None));
    assert_eq!(
        ring.mark_hw_done(99, None),
        Err(Mt7925Error::InvalidSlotIndex(99))
    );
}

#[test]
fn parse_mcu_fw_trailer_validates_ram_and_flash_regions() {
    let ram_bytes = b"MT7925_RAM_ILM_PAYLOAD_012345678";
    let flash_bytes = b"MT7925_FLASH_CAL_DATA_ABCD";
    let mut buf = [0u8; 512];
    let len = encode_mcu_fw_image(
        Mt7925Chip::Mt7925A14,
        0x11,
        *b"2026122501",
        *b"2026-12-25_07:18",
        &[
            (
                McuRegionSpec {
                    addr: 0x0008_0000,
                    kind: McuRegionKind::Ram,
                    feature_set: 0x01,
                    decomp_len: ram_bytes.len() as u32,
                },
                ram_bytes,
            ),
            (
                McuRegionSpec {
                    addr: 0x8000_0000,
                    kind: McuRegionKind::Flash,
                    feature_set: 0x00,
                    decomp_len: flash_bytes.len() as u32,
                },
                flash_bytes,
            ),
        ],
        &mut buf,
    )
    .unwrap();

    let parsed = parse_mcu_fw_trailer(&buf[..len], Some(Mt7925Chip::Mt7925A14)).unwrap();
    assert_eq!(parsed.trailer.chip_id, CHIP_ID_MT7925);
    assert_eq!(parsed.trailer.eco_code, 0x11);
    assert_eq!(parsed.region_count(), 2);
    let r0 = parsed.region(0).unwrap();
    assert_eq!(r0.kind, McuRegionKind::Ram);
    assert_eq!(r0.addr, 0x0008_0000);
    assert_eq!(r0.data, ram_bytes);
    let r1 = parsed.region(1).unwrap();
    assert_eq!(r1.kind, McuRegionKind::Flash);
    assert_eq!(r1.addr, 0x8000_0000);
    assert_eq!(r1.data, flash_bytes);
    assert!(parsed.region(2).is_none());
}

#[test]
fn parse_mcu_fw_trailer_rejects_truncated_and_bad_magic() {
    assert_eq!(
        parse_mcu_fw_trailer(&[0u8; MCU_FW_TRAILER_BYTES - 1], None),
        Err(Mt7925Error::FwTruncated)
    );
    let mut bad_magic = [0u8; MCU_FW_TRAILER_BYTES];
    bad_magic[0..4].copy_from_slice(&0xdead_beefu32.to_le_bytes());
    assert_eq!(
        parse_mcu_fw_trailer(&bad_magic, None),
        Err(Mt7925Error::FwBadMagic(0xdead_beef))
    );
}

#[test]
fn parse_mcu_fw_trailer_rejects_chip_mismatch_and_bad_format() {
    let payload = [0xaa; 32];
    let mut buf = [0u8; 256];
    let len = encode_mcu_fw_image(
        Mt7925Chip::Mt7925,
        0,
        *b"ver0000001",
        *b"2026-12-25_00:00",
        &[(
            McuRegionSpec {
                addr: 0x0040_0000,
                kind: McuRegionKind::Ram,
                feature_set: 0,
                decomp_len: 32,
            },
            &payload,
        )],
        &mut buf,
    )
    .unwrap();

    assert_eq!(
        parse_mcu_fw_trailer(&buf[..len], Some(Mt7925Chip::Mt7927)),
        Err(Mt7925Error::FwChipMismatch {
            expected: CHIP_ID_MT7927,
            found: CHIP_ID_MT7925,
        })
    );

    // Corrupt format_ver in trailer
    let t_off = len - MCU_FW_TRAILER_BYTES;
    buf[t_off + 10] = 99;
    assert_eq!(
        parse_mcu_fw_trailer(&buf[..len], None),
        Err(Mt7925Error::FwUnsupportedFormat(99))
    );
}

#[test]
fn parse_mcu_fw_trailer_rejects_zero_and_excess_region_counts() {
    let mut buf = [0u8; 256];
    let len = encode_mcu_fw_image(
        Mt7925Chip::Mt7925,
        0,
        *b"ver0000001",
        *b"2026-12-25_00:00",
        &[(
            McuRegionSpec {
                addr: 0x0040_0000,
                kind: McuRegionKind::Ram,
                feature_set: 0,
                decomp_len: 16,
            },
            &[0x11; 16],
        )],
        &mut buf,
    )
    .unwrap();

    let t_off = len - MCU_FW_TRAILER_BYTES;
    buf[t_off + 9] = 0;
    assert_eq!(
        parse_mcu_fw_trailer(&buf[..len], None),
        Err(Mt7925Error::FwEmptyRegions)
    );

    buf[t_off + 9] = 9;
    assert_eq!(
        parse_mcu_fw_trailer(&buf[..len], None),
        Err(Mt7925Error::FwTooManyRegions(9))
    );
}

#[test]
fn parse_mcu_fw_trailer_rejects_corrupt_trailer_and_region_checksums() {
    let mut buf = [0u8; 256];
    let len = encode_mcu_fw_image(
        Mt7925Chip::Mt7925,
        0,
        *b"ver0000001",
        *b"2026-12-25_00:00",
        &[(
            McuRegionSpec {
                addr: 0x0040_0000,
                kind: McuRegionKind::Ram,
                feature_set: 0,
                decomp_len: 16,
            },
            &[0x22; 16],
        )],
        &mut buf,
    )
    .unwrap();

    // Flip payload byte without updating checksums -> trailer CRC catches first.
    buf[0] ^= 0x01;
    assert_eq!(
        parse_mcu_fw_trailer(&buf[..len], None),
        Err(Mt7925Error::FwBadChecksum)
    );

    // Fix trailer CRC while leaving region CRC wrong -> region CRC catches it.
    let new_trailer_crc = crc32_ieee(&buf[..len - 4]);
    buf[len - 4..len].copy_from_slice(&new_trailer_crc.to_le_bytes());
    assert_eq!(
        parse_mcu_fw_trailer(&buf[..len], None),
        Err(Mt7925Error::FwBadRegionChecksum(0))
    );
}

#[test]
fn parse_mcu_fw_trailer_rejects_overlapping_regions() {
    let mut buf = [0u8; 512];
    let len = encode_mcu_fw_image(
        Mt7925Chip::Mt7925,
        0,
        *b"ver0000001",
        *b"2026-12-25_00:00",
        &[
            (
                McuRegionSpec {
                    addr: 0x0010_0000,
                    kind: McuRegionKind::Ram,
                    feature_set: 0,
                    decomp_len: 32,
                },
                &[0x10; 32],
            ),
            (
                McuRegionSpec {
                    addr: 0x0020_0000,
                    kind: McuRegionKind::Flash,
                    feature_set: 0,
                    decomp_len: 32,
                },
                &[0x20; 32],
            ),
        ],
        &mut buf,
    )
    .unwrap();

    // Make region 1 overlap region 0's target address [0x0010_0000..0x0010_0020).
    let table_start = len - MCU_FW_TRAILER_BYTES - 2 * MCU_FW_REGION_DESC_BYTES;
    let r1_off = table_start + MCU_FW_REGION_DESC_BYTES;
    buf[r1_off..r1_off + 4].copy_from_slice(&0x0010_0010u32.to_le_bytes());
    let new_crc = crc32_ieee(&buf[..len - 4]);
    buf[len - 4..len].copy_from_slice(&new_crc.to_le_bytes());

    assert_eq!(
        parse_mcu_fw_trailer(&buf[..len], None),
        Err(Mt7925Error::FwOverlappingRegions(0, 1))
    );
}

#[test]
fn parse_mcu_fw_trailer_rejects_address_and_offset_overflows() {
    let mut buf = [0u8; 256];
    let len = encode_mcu_fw_image(
        Mt7925Chip::Mt7925,
        0,
        *b"ver0000001",
        *b"2026-12-25_00:00",
        &[(
            McuRegionSpec {
                addr: 0x0040_0000,
                kind: McuRegionKind::Ram,
                feature_set: 0,
                decomp_len: 16,
            },
            &[0x33; 16],
        )],
        &mut buf,
    )
    .unwrap();

    // Set target addr to wrap u32::MAX (0xffff_fff8 + 16 overflows).
    let r0_off = len - MCU_FW_TRAILER_BYTES - MCU_FW_REGION_DESC_BYTES;
    buf[r0_off..r0_off + 4].copy_from_slice(&0xffff_fff8u32.to_le_bytes());
    let crc = crc32_ieee(&buf[..len - 4]);
    buf[len - 4..len].copy_from_slice(&crc.to_le_bytes());
    assert_eq!(
        parse_mcu_fw_trailer(&buf[..len], None),
        Err(Mt7925Error::FwRegionOverflow(0))
    );

    // Restore valid addr, set region offset past payload_area_len.
    buf[r0_off..r0_off + 4].copy_from_slice(&0x0040_0000u32.to_le_bytes());
    buf[r0_off + 8..r0_off + 12].copy_from_slice(&100u32.to_le_bytes());
    let crc2 = crc32_ieee(&buf[..len - 4]);
    buf[len - 4..len].copy_from_slice(&crc2.to_le_bytes());
    assert_eq!(
        parse_mcu_fw_trailer(&buf[..len], None),
        Err(Mt7925Error::FwTruncated)
    );
}

#[test]
fn mcu_cmd_header_txd_v2_roundtrip_and_encode() {
    let payload = [0x01u8, 0x02, 0x03, 0x04, 0xaa, 0xbb];
    let hdr = McuCmdHeader::new(
        MCU_PQ_ID_WM,
        0xed,
        0x14,
        7,
        McuSetQuery::Set,
        McuS2dIndex::H2N,
        true,
        payload.len() as u16,
    )
    .unwrap();
    assert_eq!(hdr.total_len() as usize, MCU_CMD_HEADER_BYTES + payload.len());

    let wire = hdr.to_le_bytes();
    assert_eq!(wire[12], 0xed);
    assert_eq!(wire[13], MCU_PKT_TYPE_CMD);
    assert_eq!(wire[14], McuSetQuery::Set as u8);
    assert_eq!(wire[15], 7);
    assert_eq!(wire[17], 0x14);
    assert_eq!(wire[18], McuS2dIndex::H2N as u8);
    assert_eq!(wire[19], 1);
    assert_eq!(McuCmdHeader::from_le_bytes(wire), Ok(hdr));

    let mut frame = [0u8; 64];
    let written = hdr.encode_into(&payload, &mut frame).unwrap();
    assert_eq!(written, MCU_CMD_HEADER_BYTES + payload.len());
    assert_eq!(&frame[MCU_CMD_HEADER_BYTES..written], &payload);
}

#[test]
fn mcu_cmd_header_rejects_oversized_and_corrupt_headers() {
    assert_eq!(
        McuCmdHeader::new(
            MCU_PQ_ID_FWDL,
            0xee,
            0,
            1,
            McuSetQuery::Set,
            McuS2dIndex::H2N,
            false,
            (MCU_CMD_MAX_PAYLOAD + 1) as u16,
        ),
        Err(Mt7925Error::TransferTooLong {
            len: usize::from(WFDMA_MAX_SDL0) + 1,
            max: usize::from(WFDMA_MAX_SDL0),
        })
    );

    let hdr = McuCmdHeader::new(
        MCU_PQ_ID_WM,
        0x01,
        0,
        0,
        McuSetQuery::Query,
        McuS2dIndex::H2C,
        false,
        4,
    )
    .unwrap();
    let mut wire = hdr.to_le_bytes();
    wire[13] = 0x55; // corrupt pkt_type
    assert_eq!(
        McuCmdHeader::from_le_bytes(wire),
        Err(Mt7925Error::InvalidMcuHeader)
    );

    let mut small = [0u8; 10];
    assert_eq!(
        hdr.encode_into(&[1, 2, 3, 4], &mut small),
        Err(Mt7925Error::BufferTooSmall {
            needed: 36,
            available: 10,
        })
    );
    assert_eq!(
        hdr.encode_into(&[1, 2], &mut [0u8; 64]),
        Err(Mt7925Error::McuPayloadLenMismatch {
            header: 4,
            actual: 2,
        })
    );
}

#[test]
fn wfdma_desc_from_raw_checked_and_set_sdl0_guards() {
    let mut d = WfdmaDesc::from_raw_checked(0x8000_1000, 512, true, false, 0x0f, 0, 0x99).unwrap();
    assert_eq!(d.dma_addr(), 0x000f_8000_1000);
    assert_eq!(d.set_sdl0(0), Err(Mt7925Error::ZeroLengthTransfer));
    assert_eq!(
        d.set_sdl0(WFDMA_MAX_SDL0 + 1),
        Err(Mt7925Error::TransferTooLong {
            len: usize::from(WFDMA_MAX_SDL0) + 1,
            max: usize::from(WFDMA_MAX_SDL0),
        })
    );
    d.set_sdl0(1024).unwrap();
    assert_eq!(d.sdl0(), 1024);

    assert_eq!(
        WfdmaDesc::from_raw_checked(0x1000, 64, true, false, 0x10, 0, 0),
        Err(Mt7925Error::DmaAddrOverflow(0x0010_0000_1000))
    );
}

#[test]
fn crc32_ieee_matches_standard_vector() {
    assert_eq!(crc32_ieee(b"123456789"), 0xcbf4_3926);
}

#[test]
fn wfdma_ring_failed_enqueue_does_not_mutate_state_and_preserves_info() {
    let mut ring = WfdmaRing::<4>::new();
    assert_eq!(
        ring.enqueue(0x1001, 64, true),
        Err(Mt7925Error::UnalignedDmaAddr(0x1001))
    );
    assert_eq!(
        ring.enqueue(0x1000, 0, true),
        Err(Mt7925Error::ZeroLengthTransfer)
    );
    assert_eq!(ring.in_flight(), 0);
    assert_eq!(ring.cpu_idx(), 0);
    assert_eq!(ring.dma_idx(), 0);

    let slot = ring
        .enqueue_with_info(0x2000, 256, true, 0xaabb_ccdd, 0x1234_5678)
        .unwrap();
    assert_eq!(slot, 0);
    let popped = ring.complete_next().unwrap();
    assert_eq!(popped.sdp1_info(), 0xaabb_ccdd);
    assert_eq!(popped.ctrl2(), 0x1234_5678);
}

#[test]
fn parse_mcu_fw_trailer_rejects_bad_kind_zero_len_and_file_slice_overlap() {
    let mut buf = [0u8; 512];
    let len = encode_mcu_fw_image(
        Mt7925Chip::Mt7927,
        0x22,
        *b"2026122502",
        *b"2026-12-25_07:20",
        &[
            (
                McuRegionSpec {
                    addr: 0x0008_0000,
                    kind: McuRegionKind::Patch,
                    feature_set: 0x03,
                    decomp_len: 16,
                },
                &[0xaa; 16],
            ),
            (
                McuRegionSpec {
                    addr: 0x0040_0000,
                    kind: McuRegionKind::Ram,
                    feature_set: 0x04,
                    decomp_len: 16,
                },
                &[0xbb; 16],
            ),
        ],
        &mut buf,
    )
    .unwrap();

    // Valid Patch + Ram image passes and iterates in order.
    let img = parse_mcu_fw_trailer(&buf[..len], Some(Mt7925Chip::Mt7927)).unwrap();
    let kinds: Vec<McuRegionKind> = img.regions().map(|r| r.kind).collect();
    assert_eq!(kinds, vec![McuRegionKind::Patch, McuRegionKind::Ram]);
    assert_eq!(
        Mt7925Chip::Mt7927.firmware_name(),
        "mediatek/mt7927/WIFI_RAM_CODE_MT7927_1_1.bin"
    );
    assert_eq!(
        Mt7925Chip::Mt7925A14.patch_name(),
        "mediatek/mt7925/WIFI_MT7925_PATCH_MCU_1_1_hdr.bin"
    );

    // Point region 1's file offset at region 0's payload (same checksum) -> file-slice overlap rejected.
    let table_start = len - MCU_FW_TRAILER_BYTES - 2 * MCU_FW_REGION_DESC_BYTES;
    let r1_off = table_start + MCU_FW_REGION_DESC_BYTES;
    let r0_crc = crc32_ieee(&[0xaa; 16]);
    buf[r1_off + 8..r1_off + 12].copy_from_slice(&0u32.to_le_bytes());
    buf[r1_off + 12..r1_off + 16].copy_from_slice(&r0_crc.to_le_bytes());
    let crc = crc32_ieee(&buf[..len - 4]);
    buf[len - 4..len].copy_from_slice(&crc.to_le_bytes());
    assert_eq!(
        parse_mcu_fw_trailer(&buf[..len], None),
        Err(Mt7925Error::FwOverlappingRegions(0, 1))
    );

    // Unknown region kind -> rejected.
    buf[r1_off + 16] = 7;
    let crc2 = crc32_ieee(&buf[..len - 4]);
    buf[len - 4..len].copy_from_slice(&crc2.to_le_bytes());
    assert_eq!(
        parse_mcu_fw_trailer(&buf[..len], None),
        Err(Mt7925Error::FwMalformedRegion(1))
    );

    // Zero-length region -> rejected.
    buf[r1_off + 16] = McuRegionKind::Ram as u8;
    buf[r1_off + 4..r1_off + 8].copy_from_slice(&0u32.to_le_bytes());
    let crc3 = crc32_ieee(&buf[..len - 4]);
    buf[len - 4..len].copy_from_slice(&crc3.to_le_bytes());
    assert_eq!(
        parse_mcu_fw_trailer(&buf[..len], None),
        Err(Mt7925Error::FwMalformedRegion(1))
    );
}

#[test]
fn wfdma_ring_try_new_capacity_validation_and_n2_wraparound() {
    assert_eq!(
        WfdmaRing::<0>::try_new(),
        Err(Mt7925Error::InvalidRingCapacity(0))
    );
    assert_eq!(
        WfdmaRing::<1>::try_new(),
        Err(Mt7925Error::InvalidRingCapacity(1))
    );
    assert_eq!(
        WfdmaRing::<3>::try_new(),
        Err(Mt7925Error::InvalidRingCapacity(3))
    );
    assert_eq!(
        WfdmaRing::<6>::try_new(),
        Err(Mt7925Error::InvalidRingCapacity(6))
    );

    let mut ring = WfdmaRing::<2>::try_new().unwrap();
    assert_eq!(ring.enqueue(0x1000, 64, true), Ok(0));
    assert_eq!(ring.enqueue(0x2000, 128, true), Ok(1));
    assert_eq!(ring.enqueue(0x3000, 64, true), Err(Mt7925Error::RingFull));
    assert_eq!(ring.complete_next().unwrap().dma_addr(), 0x1000);
    assert_eq!(ring.enqueue(0x3000, 256, false), Ok(0));
    assert_eq!(ring.complete_next().unwrap().dma_addr(), 0x2000);
    assert_eq!(ring.complete_next().unwrap().dma_addr(), 0x3000);
    assert!(ring.is_empty());
}

#[test]
fn wfdma_ring_mark_hw_done_rejects_idle_and_oversized_slots() {
    let mut ring = WfdmaRing::<4>::new();
    // Empty ring: slot 0 is idle.
    assert_eq!(
        ring.mark_hw_done(0, None),
        Err(Mt7925Error::InvalidSlotIndex(0))
    );

    // Enqueue 2 at slots 0 and 1, pop slot 0 -> tail is 1, head is 2.
    let s0 = ring.enqueue(0x1000, 128, true).unwrap();
    let s1 = ring.enqueue(0x2000, 256, true).unwrap();
    assert_eq!(s0, 0);
    assert_eq!(s1, 1);
    ring.complete_next().unwrap();

    // Slot 0 (completed) and slot 2 (never queued) are idle.
    assert_eq!(
        ring.mark_hw_done(0, None),
        Err(Mt7925Error::InvalidSlotIndex(0))
    );
    assert_eq!(
        ring.mark_hw_done(2, None),
        Err(Mt7925Error::InvalidSlotIndex(2))
    );

    // Slot 1 is in-flight with sdl0 = 256: reject actual_len > 256, accept <= 256.
    assert_eq!(
        ring.mark_hw_done(1, Some(257)),
        Err(Mt7925Error::TransferTooLong { len: 257, max: 256 })
    );
    assert!(!ring.descriptor(1).unwrap().ddone());
    assert_eq!(ring.mark_hw_done(1, Some(256)), Ok(()));
    assert!(ring.descriptor(1).unwrap().ddone());
}

#[test]
fn mcu_fw_encode_and_parse_unsorted_overlap_adjacent_and_u32_offset_overflow() {
    // Adjacent non-overlapping regions ([0x1000..0x1010) and [0x1010..0x1020)) in reverse address order.
    let mut buf = [0u8; 512];
    let len = encode_mcu_fw_image(
        Mt7925Chip::Mt7925,
        0,
        *b"ver0000002",
        *b"2026-12-25_07:30",
        &[
            (
                McuRegionSpec {
                    addr: 0x0010_0010,
                    kind: McuRegionKind::Ram,
                    feature_set: 0,
                    decomp_len: 16,
                },
                &[0x11; 16],
            ),
            (
                McuRegionSpec {
                    addr: 0x0010_0000,
                    kind: McuRegionKind::Ram,
                    feature_set: 0,
                    decomp_len: 16,
                },
                &[0x22; 16],
            ),
        ],
        &mut buf,
    )
    .unwrap();
    let parsed = parse_mcu_fw_trailer(&buf[..len], Some(Mt7925Chip::Mt7925)).unwrap();
    assert_eq!(parsed.region_count(), 2);

    // Unsorted overlapping regions in encode_mcu_fw_image are rejected cleanly.
    let mut enc_err_buf = [0u8; 512];
    assert_eq!(
        encode_mcu_fw_image(
            Mt7925Chip::Mt7925,
            0,
            *b"ver0000002",
            *b"2026-12-25_07:30",
            &[
                (
                    McuRegionSpec {
                        addr: 0x0010_0010,
                        kind: McuRegionKind::Ram,
                        feature_set: 0,
                        decomp_len: 32,
                    },
                    &[0x11; 32],
                ),
                (
                    McuRegionSpec {
                        addr: 0x0010_0000,
                        kind: McuRegionKind::Flash,
                        feature_set: 0,
                        decomp_len: 32,
                    },
                    &[0x22; 32],
                ),
            ],
            &mut enc_err_buf,
        ),
        Err(Mt7925Error::FwOverlappingRegions(0, 1))
    );

    // Unsorted overlap in raw image (patch region 1 addr to overlap region 0 from lower addr).
    let table_start = len - MCU_FW_TRAILER_BYTES - 2 * MCU_FW_REGION_DESC_BYTES;
    let r1_off = table_start + MCU_FW_REGION_DESC_BYTES;
    buf[r1_off..r1_off + 4].copy_from_slice(&0x0010_0008u32.to_le_bytes());
    let crc = crc32_ieee(&buf[..len - 4]);
    buf[len - 4..len].copy_from_slice(&crc.to_le_bytes());
    assert_eq!(
        parse_mcu_fw_trailer(&buf[..len], None),
        Err(Mt7925Error::FwOverlappingRegions(0, 1))
    );

    // Restore region 1 addr and test u32 offset + len overflow (0xffff_fff8 + 16).
    buf[r1_off..r1_off + 4].copy_from_slice(&0x0010_0000u32.to_le_bytes());
    buf[r1_off + 8..r1_off + 12].copy_from_slice(&0xffff_fff8u32.to_le_bytes());
    let crc2 = crc32_ieee(&buf[..len - 4]);
    buf[len - 4..len].copy_from_slice(&crc2.to_le_bytes());
    assert_eq!(
        parse_mcu_fw_trailer(&buf[..len], None),
        Err(Mt7925Error::FwRegionOverflow(1))
    );

    // > MCU_FW_MAX_REGIONS (9) rejected by encode_mcu_fw_image.
    let too_many = [(
        McuRegionSpec {
            addr: 0x1000,
            kind: McuRegionKind::Ram,
            feature_set: 0,
            decomp_len: 4,
        },
        &[1u8; 4][..],
    ); 9];
    assert_eq!(
        encode_mcu_fw_image(
            Mt7925Chip::Mt7925,
            0,
            *b"ver0000002",
            *b"2026-12-25_07:30",
            &too_many,
            &mut enc_err_buf,
        ),
        Err(Mt7925Error::FwTooManyRegions(9))
    );
}

#[test]
fn mcu_cmd_header_invariant_getters_wire_positions_and_reserved_bytes() {
    let mut hdr = McuCmdHeader::new(
        MCU_PQ_ID_WM,
        0xed,
        0x22,
        0x5a,
        McuSetQuery::Set,
        McuS2dIndex::H2NAndH2C,
        true,
        MCU_CMD_MAX_PAYLOAD as u16,
    )
    .unwrap();
    assert_eq!(hdr.pq_id(), MCU_PQ_ID_WM);
    assert_eq!(hdr.cid(), 0xed);
    assert_eq!(hdr.ext_cid(), 0x22);
    assert_eq!(hdr.seq(), 0x5a);
    assert_eq!(hdr.set_query(), McuSetQuery::Set);
    assert_eq!(hdr.s2d_index(), McuS2dIndex::H2NAndH2C);
    assert!(hdr.ext_cid_ack());
    assert_eq!(hdr.payload_len(), MCU_CMD_MAX_PAYLOAD as u16);

    assert_eq!(
        hdr.set_payload_len(MCU_CMD_MAX_PAYLOAD as u16 + 1),
        Err(Mt7925Error::TransferTooLong {
            len: usize::from(WFDMA_MAX_SDL0) + 1,
            max: usize::from(WFDMA_MAX_SDL0),
        })
    );
    assert_eq!(hdr.payload_len(), MCU_CMD_MAX_PAYLOAD as u16);
    hdr.set_payload_len(12).unwrap();
    assert_eq!(hdr.payload_len(), 12);
    assert_eq!(hdr.total_len(), 44);

    let wire = hdr.to_le_bytes();
    assert_eq!(u16::from_le_bytes([wire[0], wire[1]]), 44);
    assert_eq!(u16::from_le_bytes([wire[2], wire[3]]), MCU_PQ_ID_WM);
    assert_eq!(
        u32::from_le_bytes([wire[4], wire[5], wire[6], wire[7]]),
        (0x2 << 16) | (0x2 << 25)
    );
    assert_eq!(u16::from_le_bytes([wire[8], wire[9]]), 36);
    assert_eq!(u16::from_le_bytes([wire[10], wire[11]]), MCU_PQ_ID_WM);
    assert_eq!(wire[16], 0);
    assert_eq!(u32::from_le_bytes([wire[20], wire[21], wire[22], wire[23]]), 2);
    assert_eq!(&wire[24..32], &[0u8; 8]);

    // Reject non-zero reserved byte 16.
    let mut bad_rsv16 = wire;
    bad_rsv16[16] = 1;
    assert_eq!(
        McuCmdHeader::from_le_bytes(bad_rsv16),
        Err(Mt7925Error::InvalidMcuHeader)
    );

    // Reject non-zero reserved tail bytes [24..32].
    let mut bad_rsv_tail = wire;
    bad_rsv_tail[31] = 0xff;
    assert_eq!(
        McuCmdHeader::from_le_bytes(bad_rsv_tail),
        Err(Mt7925Error::InvalidMcuHeader)
    );
}

#[test]
fn wfdma_desc_ctrl_bit_isolation() {
    let mut d = WfdmaDesc::new(0x000f_0000_1000, WFDMA_MAX_SDL0, true, false, 0, 0).unwrap();
    assert_eq!(d.sdp0_hi(), 0x0f);
    assert_eq!(d.sdl0(), WFDMA_MAX_SDL0);
    assert!(d.ls0());
    assert!(!d.ddone());

    // Toggling ddone preserves sdp0_hi, sdl0, and ls0.
    d.set_ddone(true);
    assert!(d.ddone());
    assert!(d.ls0());
    assert_eq!(d.sdl0(), WFDMA_MAX_SDL0);
    assert_eq!(d.sdp0_hi(), 0x0f);

    // Updating sdl0 preserves ddone, ls0, and sdp0_hi.
    d.set_sdl0(64).unwrap();
    assert!(d.ddone());
    assert!(d.ls0());
    assert_eq!(d.sdl0(), 64);
    assert_eq!(d.sdp0_hi(), 0x0f);

    d.set_ddone(false);
    assert!(!d.ddone());
    assert!(d.ls0());
    assert_eq!(d.sdl0(), 64);
    assert_eq!(d.sdp0_hi(), 0x0f);
}
