// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
#![deny(warnings)]
use sex_gpu_nv::ce_scrub::{
    ce_method_header, ce_select_words, encode_phys_memset_zero, encode_phys_memset_zero_chunked,
    phys_memset_zero_word_count, PendingScrubList, ScrubError, ScrubRange, ScrubRingState,
    AMPERE_DMA_COPY_B, CE_ADDR_LIMIT, CE_METHOD_LAUNCH_DMA, CE_METHOD_LINE_LENGTH_IN,
    CE_METHOD_OFFSET_OUT_LOWER, CE_METHOD_OFFSET_OUT_UPPER, CE_METHOD_SET_DST_PHYS_MODE,
    CE_METHOD_SET_OBJECT, CE_METHOD_SET_REMAP_COMPONENTS, CE_METHOD_SET_REMAP_CONST_A,
    CE_METHOD_SET_SEMAPHORE_A, CE_METHOD_SET_SEMAPHORE_B, CE_METHOD_SET_SEMAPHORE_PAYLOAD,
    DEFAULT_SCRUB_CHUNK_BYTES, DEFAULT_SCRUB_RING_ENTRIES, DEFAULT_SCRUB_RING_HEADROOM,
    DEFAULT_SCRUB_RING_MAX_USABLE, LAUNCH_DMA_DISABLE_PLC, LAUNCH_DMA_DST_PHYSICAL,
    LAUNCH_DMA_DST_PITCH, LAUNCH_DMA_FLUSH_ENABLE, LAUNCH_DMA_FLUSH_TYPE_GL,
    LAUNCH_DMA_FLUSH_TYPE_MASK, LAUNCH_DMA_FLUSH_TYPE_SYS, LAUNCH_DMA_PHYS_MEMSET_PIPELINED,
    LAUNCH_DMA_PHYS_MEMSET_PIPELINED_BASE, LAUNCH_DMA_PHYS_MEMSET_PIPELINED_SEM_SYS,
    LAUNCH_DMA_PHYS_MEMSET_PIPELINED_SEM_SYS_BASE, LAUNCH_DMA_REMAP_ENABLE,
    LAUNCH_DMA_SEMAPHORE_ONE_WORD, LAUNCH_DMA_SEMAPHORE_TYPE_MASK, LAUNCH_DMA_SRC_PITCH,
    LAUNCH_DMA_TRANSFER_NON_PIPELINED, LAUNCH_DMA_TRANSFER_PIPELINED,
    LAUNCH_DMA_TRANSFER_TYPE_MASK, REMAP_COMPONENTS_16B, REMAP_COMPONENTS_1B,
    REMAP_COMPONENTS_8B, REMAP_COMPONENTS_ZERO_4B, SET_DST_PHYS_MODE_LOCAL_FB, SUBCH_CE,
};
use sex_gpu_nv::copy_dma;
use sex_satin::push;

#[test]
fn copy_dma_and_satin_constant_parity() {
    assert_eq!(SUBCH_CE, push::SUBC_COPY);
    assert_eq!(AMPERE_DMA_COPY_B, push::AMPERE_DMA_COPY_B);
    assert_eq!(ce_select_words(), copy_dma::ce2_select());
    assert_eq!(CE_METHOD_SET_OBJECT, push::method::SET_OBJECT);
    assert_eq!(CE_METHOD_SET_SEMAPHORE_A, copy_dma::CE2_METHOD_SET_SEMAPHORE_A);
    assert_eq!(CE_METHOD_LAUNCH_DMA, copy_dma::CE2_METHOD_LAUNCH_DMA);
    assert_eq!(CE_METHOD_OFFSET_OUT_UPPER, copy_dma::CE2_METHOD_OFFSET_OUT_UPPER);
    assert_eq!(CE_METHOD_LINE_LENGTH_IN, copy_dma::CE2_METHOD_LINE_LENGTH_IN);
    assert_eq!(CE_METHOD_SET_REMAP_CONST_A, copy_dma::CE2_METHOD_SET_REMAP_CONST_A);
    assert_eq!(CE_METHOD_SET_REMAP_COMPONENTS, copy_dma::CE2_METHOD_SET_REMAP_COMPONENTS);
    assert_eq!(REMAP_COMPONENTS_ZERO_4B, copy_dma::CE2_REMAP_COMPONENTS_ZERO_4B);

    // Compare LAUNCH_DMA_PHYS_MEMSET_PIPELINED_SEM_SYS against copy_dma::CE2_LAUNCH_DMA_INLINE_ZERO:
    // only TRANSFER_TYPE (PIPELINED vs NON_PIPELINED) and DST_TYPE (PHYSICAL vs VIRTUAL) differ.
    let virtual_non_pipelined = (LAUNCH_DMA_PHYS_MEMSET_PIPELINED_SEM_SYS
        & !LAUNCH_DMA_TRANSFER_TYPE_MASK
        & !LAUNCH_DMA_DST_PHYSICAL)
        | LAUNCH_DMA_TRANSFER_NON_PIPELINED;
    assert_eq!(virtual_non_pipelined, copy_dma::CE2_LAUNCH_DMA_INLINE_ZERO);
}

#[test]
fn ce_method_header_math_matches_satin_push_header() {
    for &(method, count) in &[
        (CE_METHOD_SET_OBJECT, 1),
        (CE_METHOD_SET_SEMAPHORE_A, 3),
        (CE_METHOD_SET_DST_PHYS_MODE, 1),
        (CE_METHOD_LAUNCH_DMA, 1),
        (CE_METHOD_OFFSET_OUT_UPPER, 2),
        (CE_METHOD_LINE_LENGTH_IN, 1),
        (CE_METHOD_SET_REMAP_CONST_A, 1),
        (CE_METHOD_SET_REMAP_COMPONENTS, 1),
    ] {
        assert_eq!(
            ce_method_header(SUBCH_CE, method, count),
            push::header(1, push::SUBC_COPY, method, count)
        );
    }
}

#[test]
fn single_chunk_phys_memset_zero_emits_preamble_and_fused_sem_sys() {
    let mut buf = [0u32; 32];
    let dst_phys = 0x1_2000_0000u64;
    let len = 0x1_0000u64;
    let fence_va = 0x0070_0000u64;
    let payload = 0xdead_beefu32;

    let n = encode_phys_memset_zero(&mut buf, dst_phys, len, fence_va, payload).unwrap();
    assert_eq!(n, 17);
    assert_eq!(phys_memset_zero_word_count(len, DEFAULT_SCRUB_CHUNK_BYTES), Some(17));

    assert_eq!(buf[0], ce_method_header(SUBCH_CE, CE_METHOD_SET_DST_PHYS_MODE, 1));
    assert_eq!(buf[1], SET_DST_PHYS_MODE_LOCAL_FB);
    assert_eq!(buf[2], ce_method_header(SUBCH_CE, CE_METHOD_SET_REMAP_CONST_A, 1));
    assert_eq!(buf[3], 0);
    assert_eq!(buf[4], ce_method_header(SUBCH_CE, CE_METHOD_SET_REMAP_COMPONENTS, 1));
    assert_eq!(buf[5], REMAP_COMPONENTS_ZERO_4B);

    assert_eq!(buf[6], ce_method_header(SUBCH_CE, CE_METHOD_SET_SEMAPHORE_A, 3));
    assert_eq!(buf[7], 0);
    assert_eq!(buf[8], 0x0070_0000);
    assert_eq!(buf[9], payload);

    assert_eq!(buf[10], ce_method_header(SUBCH_CE, CE_METHOD_OFFSET_OUT_UPPER, 2));
    assert_eq!(buf[11], 0x1);
    assert_eq!(buf[12], 0x2000_0000);
    assert_eq!(buf[13], ce_method_header(SUBCH_CE, CE_METHOD_LINE_LENGTH_IN, 1));
    assert_eq!(buf[14], (len / 4) as u32);
    assert_eq!(buf[15], ce_method_header(SUBCH_CE, CE_METHOD_LAUNCH_DMA, 1));
    assert_eq!(buf[16], LAUNCH_DMA_PHYS_MEMSET_PIPELINED_SEM_SYS);
    assert_eq!(
        buf[16],
        LAUNCH_DMA_TRANSFER_PIPELINED
            | LAUNCH_DMA_FLUSH_ENABLE
            | LAUNCH_DMA_FLUSH_TYPE_SYS
            | LAUNCH_DMA_SEMAPHORE_ONE_WORD
            | LAUNCH_DMA_SRC_PITCH
            | LAUNCH_DMA_DST_PITCH
            | LAUNCH_DMA_REMAP_ENABLE
            | LAUNCH_DMA_DST_PHYSICAL
            | LAUNCH_DMA_DISABLE_PLC
    );
}

#[test]
fn multi_chunk_pipelined_fuses_flush_and_semaphore_only_on_final_chunk() {
    // 10 MiB split by 4 MiB default chunk -> 3 chunks: 4 MiB, 4 MiB, 2 MiB.
    let len = 10 * 1024 * 1024u64;
    let dst_phys = 0x2_0000_0000u64;
    let fence_va = 0x0001_0080_0000u64;
    let payload = 42u32;

    let expected_words = phys_memset_zero_word_count(len, DEFAULT_SCRUB_CHUNK_BYTES).unwrap();
    assert_eq!(expected_words, 6 + 7 + 7 + 11);

    let mut buf = [0u32; 31];
    let written = encode_phys_memset_zero(&mut buf, dst_phys, len, fence_va, payload).unwrap();
    assert_eq!(written, 31);

    // Chunk 0 (intermediate, 4 MiB at dst_phys): 7 words at buf[6..13].
    assert_eq!(buf[6], ce_method_header(SUBCH_CE, CE_METHOD_OFFSET_OUT_UPPER, 2));
    assert_eq!(buf[7], 0x2);
    assert_eq!(buf[8], 0x0000_0000);
    assert_eq!(buf[9], ce_method_header(SUBCH_CE, CE_METHOD_LINE_LENGTH_IN, 1));
    assert_eq!(buf[10], (4 * 1024 * 1024) / 4);
    assert_eq!(buf[11], ce_method_header(SUBCH_CE, CE_METHOD_LAUNCH_DMA, 1));
    assert_eq!(buf[12], LAUNCH_DMA_PHYS_MEMSET_PIPELINED);
    assert_eq!(buf[12] & LAUNCH_DMA_FLUSH_ENABLE, 0);
    assert_eq!(buf[12] & LAUNCH_DMA_SEMAPHORE_TYPE_MASK, 0);
    assert_eq!(buf[12] & LAUNCH_DMA_TRANSFER_TYPE_MASK, LAUNCH_DMA_TRANSFER_PIPELINED);

    // Chunk 1 (intermediate, 4 MiB at dst_phys + 4 MiB): 7 words at buf[13..20].
    assert_eq!(buf[13], ce_method_header(SUBCH_CE, CE_METHOD_OFFSET_OUT_UPPER, 2));
    assert_eq!(buf[14], 0x2);
    assert_eq!(buf[15], 0x0040_0000);
    assert_eq!(buf[17], (4 * 1024 * 1024) / 4);
    assert_eq!(buf[19], LAUNCH_DMA_PHYS_MEMSET_PIPELINED);
    assert_eq!(buf[19] & (LAUNCH_DMA_FLUSH_ENABLE | LAUNCH_DMA_SEMAPHORE_TYPE_MASK), 0);

    // Chunk 2 (final, 2 MiB at dst_phys + 8 MiB): 11 words at buf[20..31].
    assert_eq!(buf[20], ce_method_header(SUBCH_CE, CE_METHOD_SET_SEMAPHORE_A, 3));
    assert_eq!(buf[21], 0x1);
    assert_eq!(buf[22], 0x0080_0000);
    assert_eq!(buf[23], payload);
    assert_eq!(buf[24], ce_method_header(SUBCH_CE, CE_METHOD_OFFSET_OUT_UPPER, 2));
    assert_eq!(buf[25], 0x2);
    assert_eq!(buf[26], 0x0080_0000);
    assert_eq!(buf[28], (2 * 1024 * 1024) / 4);
    assert_eq!(buf[30], LAUNCH_DMA_PHYS_MEMSET_PIPELINED_SEM_SYS);
    assert_ne!(buf[30] & LAUNCH_DMA_FLUSH_ENABLE, 0);
    assert_eq!(buf[30] & LAUNCH_DMA_FLUSH_TYPE_MASK, LAUNCH_DMA_FLUSH_TYPE_SYS);
    assert_ne!(buf[30] & LAUNCH_DMA_FLUSH_TYPE_MASK, LAUNCH_DMA_FLUSH_TYPE_GL);
    assert_eq!(buf[30] & LAUNCH_DMA_SEMAPHORE_TYPE_MASK, LAUNCH_DMA_SEMAPHORE_ONE_WORD);

    // Confirm SET_SEMAPHORE_A header appears exactly once across the entire pushbuffer.
    let sem_hdr = ce_method_header(SUBCH_CE, CE_METHOD_SET_SEMAPHORE_A, 3);
    assert_eq!(buf.iter().filter(|&&w| w == sem_hdr).count(), 1);
}

#[test]
fn phys_memset_zero_validates_addresses_alignment_chunk_size_and_buffer() {
    let mut buf = [0xaa55_aa55u32; 32];

    // High 49-bit address boundary succeeds.
    assert_eq!(
        encode_phys_memset_zero(&mut buf, CE_ADDR_LIMIT - 4096, 4096, CE_ADDR_LIMIT - 4, 1),
        Ok(17)
    );

    let mut untouched = [0xaa55_aa55u32; 16];
    assert_eq!(
        encode_phys_memset_zero(&mut untouched, 0x1000, 0, 0x2000, 1),
        Err(ScrubError::InvalidRange)
    );
    assert_eq!(
        encode_phys_memset_zero(&mut untouched, 0x1002, 4096, 0x2000, 1),
        Err(ScrubError::InvalidAlignment)
    );
    assert_eq!(
        encode_phys_memset_zero(&mut untouched, 0x1000, 6, 0x2000, 1),
        Err(ScrubError::InvalidAlignment)
    );
    assert_eq!(
        encode_phys_memset_zero(&mut untouched, 0x1000, 4096, 0x2002, 1),
        Err(ScrubError::InvalidAlignment)
    );
    assert_eq!(
        encode_phys_memset_zero(&mut untouched, u64::MAX - 3, 8, 0x2000, 1),
        Err(ScrubError::RangeOverflow)
    );
    assert_eq!(
        encode_phys_memset_zero(&mut untouched, CE_ADDR_LIMIT - 4, 8, 0x2000, 1),
        Err(ScrubError::AddressOutOfRange)
    );
    assert_eq!(
        encode_phys_memset_zero(&mut untouched, 0x1000, 4096, CE_ADDR_LIMIT, 1),
        Err(ScrubError::AddressOutOfRange)
    );
    assert_eq!(
        encode_phys_memset_zero_chunked(&mut untouched, 0x1000, 4096, 0, 0x2000, 1),
        Err(ScrubError::InvalidChunkSize)
    );
    assert_eq!(
        encode_phys_memset_zero_chunked(&mut untouched, 0x1000, 4096, 6, 0x2000, 1),
        Err(ScrubError::InvalidChunkSize)
    );
    assert_eq!(
        encode_phys_memset_zero_chunked(
            &mut untouched,
            0x1000,
            4096,
            (u64::from(u32::MAX) + 1) * 4,
            0x2000,
            1
        ),
        Err(ScrubError::InvalidChunkSize)
    );
    assert_eq!(
        encode_phys_memset_zero(&mut untouched, 0x1000, 4096, 0x2000, 1),
        Err(ScrubError::BufferTooSmall { need: 17, have: 16 })
    );
    assert!(untouched.iter().all(|&w| w == 0xaa55_aa55));
}

#[test]
fn pending_scrub_list_inserts_sorted_and_merges_contiguous_frees() {
    let mut list: PendingScrubList<8> = PendingScrubList::new();
    assert!(list.is_empty());
    assert_eq!(list.capacity(), 8);

    assert_eq!(list.insert(0x2000, 0x1000), Ok(()));
    assert_eq!(list.insert(0x4000, 0x1000), Ok(()));
    assert_eq!(list.insert(0x1000, 0x1000), Ok(())); // merges left into [0x1000, 0x3000)
    assert_eq!(
        list.as_slice(),
        &[
            ScrubRange { start: 0x1000, end: 0x3000 },
            ScrubRange { start: 0x4000, end: 0x5000 },
        ]
    );

    // Bridging [0x3000, 0x4000) collapses both into a single range.
    assert_eq!(list.insert(0x3000, 0x1000), Ok(()));
    assert_eq!(list.as_slice(), &[ScrubRange { start: 0x1000, end: 0x5000 }]);
    assert_eq!(list.total_bytes(), 0x4000);
}

#[test]
fn pending_scrub_list_coalesces_overlaps_even_at_max_capacity() {
    let mut list: PendingScrubList<3> = PendingScrubList::new();
    assert_eq!(list.insert(0x1000, 0x1000), Ok(()));
    assert_eq!(list.insert(0x3000, 0x1000), Ok(()));
    assert_eq!(list.insert(0x5000, 0x1000), Ok(()));
    assert_eq!(list.len(), 3);

    // A disjoint insert fails with ListFull, leaving state unchanged.
    assert_eq!(list.insert(0x7000, 0x1000), Err(ScrubError::ListFull));
    assert_eq!(list.len(), 3);

    // A spanning insert at full capacity succeeds because it coalesces existing entries.
    assert_eq!(list.insert(0x1800, 0x4000), Ok(()));
    assert_eq!(list.as_slice(), &[ScrubRange { start: 0x1000, end: 0x6000 }]);
}

#[test]
fn pending_scrub_list_rejects_invalid_and_overflow_inserts() {
    let mut list: PendingScrubList<4> = PendingScrubList::new();
    assert_eq!(list.insert(0x1000, 0), Err(ScrubError::InvalidRange));
    assert_eq!(list.insert(u64::MAX - 7, 16), Err(ScrubError::RangeOverflow));
    assert!(list.is_empty());

    // Exact boundary up to u64::MAX is valid.
    assert_eq!(list.insert(u64::MAX - 15, 15), Ok(()));
    assert_eq!(
        list.as_slice(),
        &[ScrubRange { start: u64::MAX - 15, end: u64::MAX }]
    );
}

#[test]
fn pending_scrub_list_remove_completed_exact_prefix_suffix_and_noop() {
    let mut list: PendingScrubList<4> = PendingScrubList::new();
    list.insert(0x1000, 0x3000).unwrap();
    list.insert(0x8000, 0x2000).unwrap();

    // Non-overlapping removal returns 0 bytes removed.
    assert_eq!(list.remove_completed(0x5000, 0x1000), Ok(0));
    assert_eq!(list.len(), 2);

    // Prefix trim of [0x1000, 0x4000) -> [0x2000, 0x4000).
    assert_eq!(list.remove_completed(0x0800, 0x1800), Ok(0x1000));
    assert_eq!(list.as_slice()[0], ScrubRange { start: 0x2000, end: 0x4000 });

    // Suffix trim of [0x2000, 0x4000) -> [0x2000, 0x3000).
    assert_eq!(list.remove_completed(0x3000, 0x2000), Ok(0x1000));
    assert_eq!(list.as_slice()[0], ScrubRange { start: 0x2000, end: 0x3000 });

    // Exact removal of [0x8000, 0xa000).
    assert_eq!(list.remove_completed(0x8000, 0x2000), Ok(0x2000));
    assert_eq!(list.as_slice(), &[ScrubRange { start: 0x2000, end: 0x3000 }]);
}

#[test]
fn pending_scrub_list_remove_completed_middle_split_and_capacity_guard() {
    let mut list: PendingScrubList<2> = PendingScrubList::new();
    list.insert(0x1000, 0x5000).unwrap(); // [0x1000, 0x6000)

    // Middle split turns 1 entry into 2.
    assert_eq!(list.remove_completed(0x2000, 0x2000), Ok(0x2000));
    assert_eq!(
        list.as_slice(),
        &[
            ScrubRange { start: 0x1000, end: 0x2000 },
            ScrubRange { start: 0x4000, end: 0x6000 },
        ]
    );

    // At MAX_RANGES == 2, another middle split fails atomically without mutation.
    assert_eq!(list.remove_completed(0x4800, 0x0800), Err(ScrubError::ListFull));
    assert_eq!(
        list.as_slice(),
        &[
            ScrubRange { start: 0x1000, end: 0x2000 },
            ScrubRange { start: 0x4000, end: 0x6000 },
        ]
    );
}

#[test]
fn pending_scrub_list_remove_completed_multi_range_span() {
    let mut list: PendingScrubList<8> = PendingScrubList::new();
    list.insert(0x1000, 0x2000).unwrap(); // [0x1000, 0x3000)
    list.insert(0x4000, 0x1000).unwrap(); // [0x4000, 0x5000)
    list.insert(0x6000, 0x3000).unwrap(); // [0x6000, 0x9000)
    list.insert(0xa000, 0x1000).unwrap(); // [0xa000, 0xb000)

    // Remove [0x2000, 0x7000): trims first, drops middle, trims third, keeps fourth.
    let removed = list.remove_completed(0x2000, 0x5000).unwrap();
    assert_eq!(removed, 0x1000 + 0x1000 + 0x1000);
    assert_eq!(
        list.as_slice(),
        &[
            ScrubRange { start: 0x1000, end: 0x2000 },
            ScrubRange { start: 0x7000, end: 0x9000 },
            ScrubRange { start: 0xa000, end: 0xb000 },
        ]
    );

    // Invalid removal inputs.
    assert_eq!(list.remove_completed(0x1000, 0), Err(ScrubError::InvalidRange));
    assert_eq!(list.remove_completed(u64::MAX - 1, 8), Err(ScrubError::RangeOverflow));
}

#[test]
fn pending_scrub_list_binary_search_overlaps_boundaries() {
    let mut list: PendingScrubList<8> = PendingScrubList::new();
    assert!(!list.overlaps(0x1000, 0x1000));

    list.insert(0x2000, 0x1000).unwrap(); // [0x2000, 0x3000)
    list.insert(0x5000, 0x1000).unwrap(); // [0x5000, 0x6000)

    assert!(!list.overlaps(0x1000, 0)); // empty query
    assert!(!list.overlaps(0x1000, 0x1000)); // ends at 0x2000 (half-open)
    assert!(list.overlaps(0x1000, 0x1001)); // touches first byte
    assert!(list.overlaps(0x2800, 0x0100)); // interior
    assert!(!list.overlaps(0x3000, 0x2000)); // exact gap [0x3000, 0x5000)
    assert!(list.overlaps(0x3000, 0x2001)); // spills 1 byte into second range
    assert!(!list.overlaps(0x6000, 0x1000)); // past end
    assert!(list.overlaps(0x0000, 0x1_0000)); // spans all ranges
}

#[test]
fn scrub_ring_state_defaults_to_4096_entries_and_4064_usable() {
    let ring = ScrubRingState::new();
    assert_eq!(DEFAULT_SCRUB_RING_ENTRIES, 4096);
    assert_eq!(DEFAULT_SCRUB_RING_HEADROOM, 32);
    assert_eq!(DEFAULT_SCRUB_RING_MAX_USABLE, 4064);
    assert_eq!(ring.capacity(), 4096);
    assert_eq!(ring.headroom(), 32);
    assert_eq!(ring.max_usable(), 4064);
    assert_eq!(ring.available(), 4064);
    assert_eq!(ring.in_flight(), 0);
    assert!(ring.is_empty());
    assert!(!ring.is_full());
    assert_eq!(ring.gp_put_word(), 0);
    assert!(!ring.should_kick_doorbell());
}

#[test]
fn raw_clc7b5_hex_literals_match_nvidia_spec_and_nvdriver_base() {
    assert_eq!(CE_METHOD_SET_SEMAPHORE_A, 0x0240);
    assert_eq!(CE_METHOD_SET_SEMAPHORE_B, 0x0244);
    assert_eq!(CE_METHOD_SET_SEMAPHORE_PAYLOAD, 0x0248);
    assert_eq!(CE_METHOD_SET_DST_PHYS_MODE, 0x0264);
    assert_eq!(CE_METHOD_LAUNCH_DMA, 0x0300);
    assert_eq!(CE_METHOD_OFFSET_OUT_UPPER, 0x0408);
    assert_eq!(CE_METHOD_OFFSET_OUT_LOWER, 0x040C);
    assert_eq!(CE_METHOD_LINE_LENGTH_IN, 0x0418);
    assert_eq!(CE_METHOD_SET_REMAP_CONST_A, 0x0700);
    assert_eq!(CE_METHOD_SET_REMAP_COMPONENTS, 0x0708);

    assert_eq!(LAUNCH_DMA_DST_PHYSICAL, 0x2000);
    assert_eq!(LAUNCH_DMA_DISABLE_PLC, 1 << 26);
    assert_eq!(LAUNCH_DMA_PHYS_MEMSET_PIPELINED_BASE, 0x2581);
    assert_eq!(LAUNCH_DMA_PHYS_MEMSET_PIPELINED_SEM_SYS_BASE, 0x258d);
    assert_eq!(LAUNCH_DMA_PHYS_MEMSET_PIPELINED, 0x0400_2581);
    assert_eq!(LAUNCH_DMA_PHYS_MEMSET_PIPELINED_SEM_SYS, 0x0400_258d);

    assert_eq!(REMAP_COMPONENTS_ZERO_4B, 0x0003_6664);
    assert_eq!(REMAP_COMPONENTS_16B, 0x0303_5454);
    assert_eq!(REMAP_COMPONENTS_8B, 0x0103_0054);
    assert_eq!(REMAP_COMPONENTS_1B, 5);

    // Raw INC_METHOD header literals on subchannel 4:
    assert_eq!(ce_method_header(SUBCH_CE, CE_METHOD_SET_SEMAPHORE_A, 3), 0x2003_8090);
    assert_eq!(ce_method_header(SUBCH_CE, CE_METHOD_LAUNCH_DMA, 1), 0x2001_80c0);
    assert_eq!(ce_method_header(SUBCH_CE, CE_METHOD_OFFSET_OUT_UPPER, 2), 0x2002_8102);
    assert_eq!(ce_method_header(SUBCH_CE, CE_METHOD_SET_REMAP_COMPONENTS, 1), 0x2001_81c2);
}

#[test]
fn multi_chunk_crosses_4gib_physical_boundary_cleanly() {
    // Start 4 MiB below 4 GiB and scrub 12 MiB (3 chunks of 4 MiB).
    let dst_phys = (1u64 << 32) - DEFAULT_SCRUB_CHUNK_BYTES;
    let len = 3 * DEFAULT_SCRUB_CHUNK_BYTES;
    let mut buf = [0u32; 31];
    let n = encode_phys_memset_zero(&mut buf, dst_phys, len, 0x8000_0000, 0x77).unwrap();
    assert_eq!(n, 31);

    // Chunk 0: 0x0_FFC0_0000
    assert_eq!((buf[7], buf[8]), (0x0, 0xFFC0_0000));
    assert_eq!(buf[12], 0x0400_2581);
    // Chunk 1: 0x1_0000_0000 (crosses 32-bit boundary)
    assert_eq!((buf[14], buf[15]), (0x1, 0x0000_0000));
    assert_eq!(buf[19], 0x0400_2581);
    // Chunk 2 (final): 0x1_0040_0000
    assert_eq!((buf[25], buf[26]), (0x1, 0x0040_0000));
    assert_eq!(buf[30], 0x0400_258d);
}

#[test]
fn scrub_ring_state_validates_power_of_two_and_headroom() {
    for &(cap, headroom) in &[
        (0, 0),
        (1, 0),
        (3, 1),
        (500, 16),
        (4095, 32),
        (1 << 31, 32),
        (4096, 0),
        (2, 0),
        (64, 64),
        (64, 65),
    ] {
        assert_eq!(
            ScrubRingState::with_capacity(cap, headroom),
            Err(ScrubError::InvalidRingConfig)
        );
    }
    assert!(ScrubRingState::with_capacity(4096, 32).is_ok());
    assert!(ScrubRingState::with_capacity(2, 1).is_ok());
}

#[test]
fn scrub_ring_state_enforces_4064_usable_limit_and_recovers_after_get() {
    let mut ring = ScrubRingState::new();
    assert_eq!(ring.try_reserve(4063), Ok(0));
    assert_eq!(ring.available(), 1);
    assert_eq!(ring.try_push(), Ok(4063));
    assert_eq!(ring.available(), 0);
    assert_eq!(ring.in_flight(), 4064);
    assert!(ring.is_full());
    assert_eq!(ring.gp_put_word(), 4064);

    // Next push must fail with RingFull (preserving 32-entry headroom).
    assert_eq!(ring.try_push(), Err(ScrubError::RingFull));
    assert_eq!(ring.try_reserve(1), Err(ScrubError::RingFull));

    // Retire 100 entries -> 100 slots become available again.
    assert_eq!(ring.advance_get(100), Ok(100));
    assert_eq!(ring.in_flight(), 3964);
    assert_eq!(ring.available(), 100);
    assert!(!ring.is_full());
}

#[test]
fn scrub_ring_state_handles_u32_wraparound_cleanly() {
    let mut ring = ScrubRingState::with_initial_seq(4096, 32, u32::MAX - 3).unwrap();
    assert_eq!(ring.gp_put_word(), (u32::MAX - 3) & 4095);

    // Push 6 entries crossing u32::MAX -> 0 -> 1.
    assert_eq!(ring.try_reserve(6), Ok(u32::MAX - 3));
    assert_eq!(ring.put(), 2);
    assert_eq!(ring.in_flight(), 6);
    assert_eq!(ring.available(), 4058);
    assert_eq!(ring.gp_put_word(), 2);
    assert_eq!(ring.slot_index(u32::MAX), 4095);
    assert_eq!(ring.slot_index(0), 0);

    // Sync hardware GP_GET across the 4096-entry and u32::MAX wraparound.
    // Initial get was (u32::MAX - 3) & 4095 == 4092; advancing 4 -> 0, + 1 -> 1.
    assert_eq!(ring.sync_hw_get(1), Ok(5));
    assert_eq!(ring.get(), 1);
    assert_eq!(ring.in_flight(), 1);
    assert_eq!(ring.available(), 4063);
}

#[test]
fn scrub_ring_state_gp_put_word_and_doorbell_kick_coalescing() {
    let mut ring = ScrubRingState::new();
    assert!(!ring.should_kick_doorbell());

    assert_eq!(ring.try_push(), Ok(0));
    assert_eq!(ring.try_push(), Ok(1));
    assert_eq!(ring.gp_put_word(), 2);
    assert!(ring.should_kick_doorbell());

    ring.mark_doorbell_kicked();
    assert!(!ring.should_kick_doorbell());

    assert_eq!(ring.try_reserve(0), Err(ScrubError::InvalidRange));
    assert!(!ring.should_kick_doorbell());

    assert_eq!(ring.try_reserve(4062), Ok(2));
    assert_eq!(ring.gp_put_word(), 4064);
    assert!(ring.should_kick_doorbell());
}

#[test]
fn scrub_ring_state_sync_hw_get_rejects_bogus_hardware_pointer() {
    let mut ring = ScrubRingState::new();
    ring.try_reserve(10).unwrap();

    assert_eq!(ring.sync_hw_get(4096), Err(ScrubError::InvalidProgress));
    assert_eq!(ring.sync_hw_get(11), Err(ScrubError::InvalidProgress));
    assert_eq!(ring.advance_get(11), Err(ScrubError::InvalidProgress));
    assert_eq!(ring.get(), 0);
    assert_eq!(ring.in_flight(), 10);

    // Valid catch-up to put == 10 drains the ring.
    assert_eq!(ring.sync_hw_get(10), Ok(10));
    assert!(ring.is_empty());

    // Idempotent 0-delta poll on empty ring returns Ok(0).
    assert_eq!(ring.sync_hw_get(10), Ok(0));

    // Stale/backwards hw_gp_get (behind current get == 10) is rejected.
    ring.try_reserve(5).unwrap();
    assert_eq!(ring.sync_hw_get(9), Err(ScrubError::InvalidProgress));
    assert_eq!(ring.get(), 10);
    assert_eq!(ring.in_flight(), 5);
}

#[test]
fn scrub_ring_state_full_4064_fill_and_drain_across_u32_max() {
    let mut ring = ScrubRingState::with_initial_seq(4096, 32, u32::MAX - 2000).unwrap();
    assert_eq!(ring.try_reserve(4064), Ok(u32::MAX - 2000));
    assert!(ring.is_full());
    assert_eq!(ring.available(), 0);
    assert_eq!(ring.in_flight(), 4064);
    assert_eq!(ring.try_push(), Err(ScrubError::RingFull));

    // 0-delta poll while full returns Ok(0) and does NOT mistake full ring for empty!
    let get_idx = ring.slot_index(ring.get());
    assert_eq!(ring.sync_hw_get(get_idx), Ok(0));
    assert!(ring.is_full());

    // Drain in two steps across the ring and u32::MAX boundary.
    let mid_hw = ring.slot_index(ring.get().wrapping_add(2064));
    assert_eq!(ring.sync_hw_get(mid_hw), Ok(2064));
    assert_eq!(ring.in_flight(), 2000);
    assert_eq!(ring.available(), 2064);

    let end_hw = ring.gp_put_word();
    assert_eq!(ring.sync_hw_get(end_hw), Ok(2000));
    assert!(ring.is_empty());
    assert_eq!(ring.available(), 4064);
}

#[test]
fn pending_scrub_list_edge_cases_zero_base_u64_max_and_tiny_capacities() {
    // Inverted ScrubRange::len saturates safely to 0 without panicking.
    assert_eq!(ScrubRange { start: 100, end: 50 }.len(), 0);

    // MAX_RANGES == 0 behaves cleanly as an empty bounded list.
    let mut zero_cap: PendingScrubList<0> = PendingScrubList::new();
    assert_eq!(zero_cap.insert(0, 4096), Err(ScrubError::ListFull));
    assert!(!zero_cap.overlaps(0, 4096));
    assert_eq!(zero_cap.remove_completed(0, 4096), Ok(0));

    // MAX_RANGES == 1 allows contiguous merge, rejects disjoint insert or split.
    let mut one_cap: PendingScrubList<1> = PendingScrubList::new();
    assert_eq!(one_cap.insert(0, 4096), Ok(()));
    assert_eq!(one_cap.insert(4096, 4096), Ok(()));
    assert_eq!(one_cap.as_slice(), &[ScrubRange { start: 0, end: 8192 }]);
    assert!(one_cap.overlaps(0, 1));
    assert_eq!(one_cap.insert(16384, 4096), Err(ScrubError::ListFull));
    assert_eq!(one_cap.remove_completed(2048, 2048), Err(ScrubError::ListFull));
    assert_eq!(one_cap.remove_completed(0, 4096), Ok(4096));
    assert_eq!(one_cap.as_slice(), &[ScrubRange { start: 4096, end: 8192 }]);

    // u64::MAX upper boundary insert, overlaps, and removal.
    let mut high: PendingScrubList<2> = PendingScrubList::new();
    assert_eq!(high.insert(u64::MAX - 16, 16), Ok(()));
    assert_eq!(high.insert(u64::MAX, 1), Err(ScrubError::RangeOverflow));
    assert!(high.overlaps(u64::MAX - 1, 1));
    assert!(high.overlaps(u64::MAX - 1, 100));
    assert!(!high.overlaps(u64::MAX, 1));
    assert_eq!(high.remove_completed(u64::MAX - 8, 8), Ok(8));
    assert_eq!(
        high.as_slice(),
        &[ScrubRange { start: u64::MAX - 16, end: u64::MAX - 8 }]
    );
}
