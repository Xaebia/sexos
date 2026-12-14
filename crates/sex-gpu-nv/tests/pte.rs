// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
use sex_gpu_nv::pte::{copy_leaf, program_leaf, Access::*, Aperture::*, SPARSE_LEAF};

#[test]
fn copy_buffer_words_match_ver2() {
    let host = 0x5000_1000..0x5000_2000;
    assert_eq!(
        copy_leaf(CoherentSystem, host.clone(), host.start, ReadOnly),
        Some(0x0500_01cd)
    );
    assert_eq!(
        copy_leaf(CoherentSystem, host.clone(), host.start, ReadWrite),
        Some(0x0500_018d)
    );
    let video = 0x1_1234_5000..0x1_1234_6000;
    assert_eq!(
        copy_leaf(LocalVideo, video.clone(), video.start, ReadWrite),
        Some(0x1123_4581)
    );
    assert_eq!(
        copy_leaf(LocalVideo, video.clone(), video.start, ReadOnly),
        Some(0x1123_45c1)
    );
}

#[test]
fn rejects_spilling_pages_or_unrepresentable_addresses() {
    for (aperture, limit) in [(CoherentSystem, 1u64 << 47), (LocalVideo, 1 << 37)] {
        assert!(copy_leaf(aperture, limit - 4096..limit, limit - 4096, ReadWrite).is_some());
        assert!(copy_leaf(aperture, limit..limit + 4096, limit, ReadWrite).is_none());
        for (range, page) in [
            (0x1001..0x2000, 0x1000),
            (0x1000..0x1fff, 0x1000),
            (0x1000..0x3000, 0x1001),
            (0..u64::MAX, u64::MAX - 4095),
        ] {
            assert!(copy_leaf(aperture, range, page, ReadOnly).is_none());
        }
    }
    assert!(copy_leaf(CoherentSystem, 0..4096, 0, ReadWrite).is_none());
}

#[test]
fn copy_leaf_vs_pinned_uvm_c_encoders() {
    // The two UVM encoders use GENERIC_MEMORY (kind 6); the GA104 copy staging
    // profile uses Nouveau's uncompressed pitch (kind 0). Compare every other bit.
    let vectors: &[(u8, u8, u64, u64)] = include!("common/uvm_leaf.inc");
    assert_eq!(vectors.len(), 32);
    for &(ap, prot, page, uvm) in vectors {
        let aperture = match ap {
            0 => LocalVideo,
            1 => CoherentSystem,
            _ => panic!("aperture"),
        };
        let access = match prot {
            1 => ReadOnly,
            2 => ReadWrite,
            _ => panic!("access"),
        };
        let word = copy_leaf(aperture, page..page + 4096, page, access);
        let accepted = page % 4096 == 0
            && match aperture {
                LocalVideo => page < 1 << 37,
                CoherentSystem => page != 0 && page < 1 << 47,
            };
        assert_eq!(uvm >> 56, 6);
        if accepted {
            assert_eq!(
                word,
                Some(uvm ^ (6 << 56)),
                "ap={ap} prot={prot} page={page:#x}"
            );
        } else {
            // UVM's low-level C helper can emit a word for these inputs; the
            // SexOS encoder validates alignment, DMA width and its staging scope.
            assert_eq!(word, None, "ap={ap} prot={prot} page={page:#x}");
        }
    }
}

#[test]
fn program_leaf_encodes_kind_and_sparse_leaf_matches_gp100() {
    assert_eq!(SPARSE_LEAF, 1 << 3);
    let host = 0x5000_1000..0x5000_2000;
    let w = program_leaf(CoherentSystem, host.clone(), host.start, ReadWrite, 6).unwrap();
    assert_eq!(w >> 56, 6);
    assert_eq!(w & !(0xffu64 << 56), copy_leaf(CoherentSystem, host.clone(), host.start, ReadWrite).unwrap());
    // LocalVideo clears ATOMIC_DISABLE (bit 7) for shader atomics.
    let vram = 0x1_1234_5000..0x1_1234_6000;
    let vw = program_leaf(LocalVideo, vram.clone(), vram.start, ReadWrite, 6).unwrap();
    assert_eq!(vw >> 56, 6);
    assert_eq!(vw & (1 << 7), 0);
}

#[test]
fn big_page_leaf_enforces_64k_alignment_and_matches_ver2_encoding() {
    use sex_gpu_nv::pte::{big_page_leaf, BIG_PAGE_BYTES};
    assert_eq!(BIG_PAGE_BYTES, 65536);

    // 64 KiB-aligned LocalVideo leaf with GENERIC_MEMORY (kind 6).
    let vram = 0x1_1234_0000..0x1_1235_0000;
    let word = big_page_leaf(LocalVideo, vram.clone(), vram.start, ReadWrite, 6).unwrap();
    assert_eq!(word, program_leaf(LocalVideo, vram.clone(), vram.start, ReadWrite, 6).unwrap());
    assert_eq!(word >> 56, 6);
    assert_eq!(word & 0xf00, 0, "64 KiB alignment clears PA[15:12] in ADDRESS[11:8]");
    assert_eq!(word & 1, 1);
    assert_eq!(word & (1 << 7), 0, "LocalVideo allows GPU atomics");

    // 64 KiB-aligned CoherentSystem leaf keeps ATOMIC_DISABLE=1 and VOL=1.
    let host = 0x5000_0000..0x5001_0000;
    let hw = big_page_leaf(CoherentSystem, host.clone(), host.start, ReadOnly, 0).unwrap();
    assert_eq!(hw, 0x0500_00cd);

    // Rejects 4 KiB-only alignment, partial 64 KiB backing, zero sysmem, and out-of-range.
    assert!(big_page_leaf(LocalVideo, 0x1000_0000..0x1002_0000, 0x1000_1000, ReadWrite, 6).is_none());
    assert!(big_page_leaf(LocalVideo, 0x1000_0000..0x1000_f000, 0x1000_0000, ReadWrite, 6).is_none());
    assert!(big_page_leaf(CoherentSystem, 0..BIG_PAGE_BYTES, 0, ReadWrite, 0).is_none());
    assert!(big_page_leaf(LocalVideo, (1 << 37)..(1 << 37) + BIG_PAGE_BYTES, 1 << 37, ReadWrite, 0).is_none());
    assert!(big_page_leaf(LocalVideo, (1 << 37) - BIG_PAGE_BYTES..(1 << 37), (1 << 37) - BIG_PAGE_BYTES, ReadWrite, 0).is_some());
}
