// SPDX-License-Identifier: GPL-3.0-only

use sex_build_gpu::all_compute_kernels;
use sex_build_gpu::link_accel::{
    elf_gnu_hash, merge_string_sections_cpu, string_merge_dispatch_plan,
    symbol_hash_dispatch_plan, RelocBatch, RelocEntry, RelocError, RelocKind, StringSectionInput,
    SymbolHashTable, SymbolInput,
};
use sex_build_gpu::merkle_hash::{
    diff_trees, execute_batch_cpu, hash_file_tree_cpu, reduce_merkle_root_cpu, sha256,
    verify_chunk_parity, ChunkDigest, HashBatchDescriptor, MerkleBatch, MerkleBatchError,
    CHUNK_SIZE,
};
use sex_build_gpu::opcode_scan::{
    classify_after_0f, scan_batch_cpu, scan_segment_scalar, scan_segment_swar, verify_scan_parity,
    OpcodeKind, OpcodeViolation, ScanError, TextScanBatch,
};
use sex_build_gpu::pack_accel::{
    apply_delta_cpu, compress_archive_cpu, compute_delta_cpu, crc32_ieee, decompress_archive_cpu,
    delta_match_dispatch_plan, lz4_compress_block, lz4_decompress_block,
    pack_compress_dispatch_plan, BlockCodec, PackError, PackedArchive, PACK_BLOCK_SIZE,
};
use sex_build_gpu::spirv::{
    validate_spirv_module, ComputeDispatchPlan, SpirvError, NV_CLASS_AMPERE_COMPUTE,
    NV_CLASS_DMA_COPY_A, SPIRV_MAGIC, SPIRV_VERSION_1_5,
};

fn hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        use std::fmt::Write;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

// ---------------------------------------------------------------------------
// 1. SPIR-V 1.5 & WGSL Shader Invariants
// ---------------------------------------------------------------------------

#[test]
fn all_eight_kernels_emit_valid_spirv_1_5_and_wgsl() {
    let kernels = all_compute_kernels();
    assert_eq!(kernels.len(), 8);

    for k in &kernels {
        // Header invariants
        assert!(k.spirv.len() >= 5, "kernel {} too short", k.name);
        assert_eq!(k.spirv[0], SPIRV_MAGIC);
        assert_eq!(k.spirv[1], SPIRV_VERSION_1_5);
        assert_eq!(k.spirv[4], 0);

        // Full structural + SSA validator
        let stats = validate_spirv_module(&k.spirv)
            .unwrap_or_else(|e| panic!("SPIR-V validation failed for {}: {:?}", k.name, e));
        assert_eq!(stats.version, SPIRV_VERSION_1_5);
        assert_eq!(stats.local_size, k.workgroup_size);
        assert_eq!(stats.entry_point_name, k.entry_point);
        assert!(stats.unique_ssa_ids > 10);
        assert!(stats.bound > stats.unique_ssa_ids as u32);

        // WGSL presence & structure
        assert!(k.wgsl.contains("@compute"), "{} missing @compute", k.name);
        assert!(
            k.wgsl.contains("@workgroup_size"),
            "{} missing @workgroup_size",
            k.name
        );
        assert!(
            k.wgsl.contains(k.entry_point),
            "{} WGSL missing entry point {}",
            k.name,
            k.entry_point
        );
        for b in &k.bindings {
            let needle = format!("@binding({})", b.binding);
            assert!(
                k.wgsl.contains(&needle),
                "{} WGSL missing {}",
                k.name,
                needle
            );
        }
    }
}

#[test]
fn spirv_validator_rejects_corrupted_modules() {
    let valid = all_compute_kernels().remove(0).spirv;

    let mut bad_magic = valid.clone();
    bad_magic[0] = 0xDEAD_BEEF;
    assert_eq!(
        validate_spirv_module(&bad_magic),
        Err(SpirvError::BadMagic(0xDEAD_BEEF))
    );

    let mut bad_ver = valid.clone();
    bad_ver[1] = 0x0001_0000;
    assert_eq!(
        validate_spirv_module(&bad_ver),
        Err(SpirvError::UnsupportedVersion(0x0001_0000))
    );

    let truncated = &valid[..valid.len() - 1];
    assert!(matches!(
        validate_spirv_module(truncated),
        Err(SpirvError::TruncatedInstruction { .. })
            | Err(SpirvError::UnbalancedFunction)
    ));
}

#[test]
fn dispatch_workgroups_1d_folds_large_grids() {
    assert_eq!(ComputeDispatchPlan::workgroups_1d(0, 256), [0, 1, 1]);
    assert_eq!(ComputeDispatchPlan::workgroups_1d(1, 256), [1, 1, 1]);
    assert_eq!(ComputeDispatchPlan::workgroups_1d(256, 256), [1, 1, 1]);
    assert_eq!(ComputeDispatchPlan::workgroups_1d(257, 256), [2, 1, 1]);
    let huge = 65_536u64 * 256;
    let wg = ComputeDispatchPlan::workgroups_1d(huge, 256);
    assert_eq!(wg[0], 65_535);
    assert_eq!(wg[1], 2);
}

// ---------------------------------------------------------------------------
// 2. Engine 1: merkle_hash
// ---------------------------------------------------------------------------

#[test]
fn sha256_matches_nist_fips_180_4_vectors() {
    assert_eq!(
        hex(&sha256(b"")),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        hex(&sha256(b"abc")),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(
        hex(&sha256(
            b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"
        )),
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
    );
}

#[test]
fn merkle_batch_multi_chunk_dispatch_and_parity() {
    let mut batch = MerkleBatch::new();
    let big_file: Vec<u8> = (0..(CHUNK_SIZE * 2 + 1234))
        .map(|i| ((i * 31) & 0xFF) as u8)
        .collect();

    assert_eq!(batch.push_file(1, b"").unwrap(), 1);
    assert_eq!(batch.push_file(2, b"sexos kernel").unwrap(), 1);
    assert_eq!(batch.push_file(3, &big_file).unwrap(), 3);
    assert_eq!(batch.descriptors.len(), 5);
    assert_eq!(batch.payload.len() % 4, 0);

    // Round-trip descriptor words
    for d in &batch.descriptors {
        assert_eq!(HashBatchDescriptor::from_words(d.to_words()), *d);
    }
    assert_eq!(batch.descriptor_words().len(), 5 * 4);

    // Dispatch plan checks
    let plan = batch.chunk_dispatch_plan(0x1000_0000);
    assert_eq!(plan.nv_compute_class, NV_CLASS_AMPERE_COMPUTE);
    assert_eq!(plan.total_invocations, 5);
    assert_eq!(plan.workgroup_count, [1, 1, 1]);
    let dma = plan.dma_upload.expect("CE2 DMA upload descriptor expected");
    assert_eq!(dma.engine_class, NV_CLASS_DMA_COPY_A);

    let reduce_plan = MerkleBatch::reduce_dispatch_plan(5);
    assert_eq!(reduce_plan.total_invocations, 3);

    // CPU execution + parity verification
    let digests = execute_batch_cpu(&batch);
    assert_eq!(digests.len(), 5);
    assert!(verify_chunk_parity(&batch, &digests).is_ok());

    // Round-trip ChunkDigest u32 words
    for d in &digests {
        assert_eq!(ChunkDigest::from_u32_words(d.to_u32_words()), *d);
    }

    // Single-bit mismatch must be caught
    let mut corrupted = digests.clone();
    corrupted[2].0[17] ^= 0x01;
    assert!(matches!(
        verify_chunk_parity(&batch, &corrupted),
        Err(MerkleBatchError::DigestParityMismatch { chunk_idx: 2, .. })
    ));

    // Odd-node Merkle root reduction is deterministic
    let root1 = reduce_merkle_root_cpu(&digests);
    let root2 = reduce_merkle_root_cpu(&digests);
    assert_eq!(root1, root2);
    assert_ne!(root1, reduce_merkle_root_cpu(&corrupted));
}

#[test]
fn merkle_tree_incremental_diff_detects_all_changes() {
    let f1 = b"kernel/src/main.rs";
    let f2 = b"crates/sex-pdx/src/lib.rs";
    let f3 = b"servers/sexgpu-nv/src/lib.rs";
    let f2_mod = b"crates/sex-pdx/src/lib.rs // modified";
    let f4 = b"crates/sex-build-gpu/src/lib.rs";

    let (old_entries, old_root) =
        hash_file_tree_cpu(&[(1, 100, f1), (2, 200, f2), (3, 300, f3)]);
    let (new_entries, new_root) =
        hash_file_tree_cpu(&[(1, 100, f1), (2, 200, f2_mod), (4, 400, f4)]);

    assert_ne!(old_root, new_root);
    let diff = diff_trees(&old_entries, &new_entries);
    assert!(diff.has_changes());
    assert_eq!(diff.unchanged, vec![1]);
    assert_eq!(diff.modified, vec![2]);
    assert_eq!(diff.removed, vec![3]);
    assert_eq!(diff.added, vec![4]);
}

// ---------------------------------------------------------------------------
// 3. Engine 2: opcode_scan
// ---------------------------------------------------------------------------

#[test]
fn opcode_classifier_matches_sexos_key_bytes_rules() {
    // WRPKRU: 0F 01 EF
    assert_eq!(classify_after_0f(0x01, 0xEF), Some(OpcodeKind::Wrpkru));
    assert_eq!(classify_after_0f(0x01, 0xEE), None); // RDPKRU is allowed

    // XRSTOR: 0F AE /5 memory form (mod != 3)
    assert_eq!(classify_after_0f(0xAE, 0x28), Some(OpcodeKind::Xrstor)); // mod=00 reg=5 rm=0
    assert_eq!(classify_after_0f(0xAE, 0x6F), Some(OpcodeKind::Xrstor)); // mod=01 reg=5 rm=7
    assert_eq!(classify_after_0f(0xAE, 0xAF), Some(OpcodeKind::Xrstor)); // mod=10 reg=5 rm=7
    assert_eq!(classify_after_0f(0xAE, 0xE8), None); // mod=11 reg=5 (LFENCE) MUST NOT trigger

    // XRSTORS: 0F C7 /3 memory form (mod != 3)
    assert_eq!(classify_after_0f(0xC7, 0x18), Some(OpcodeKind::Xrstors)); // mod=00 reg=3 rm=0
    assert_eq!(classify_after_0f(0xC7, 0x5B), Some(OpcodeKind::Xrstors)); // mod=01 reg=3 rm=3
    assert_eq!(classify_after_0f(0xC7, 0x9C), Some(OpcodeKind::Xrstors)); // mod=10 reg=3 rm=4
    assert_eq!(classify_after_0f(0xC7, 0xD8), None); // mod=11 reg=3 MUST NOT trigger
}

#[test]
fn opcode_swar_matches_scalar_at_all_alignments_and_boundaries() {
    // Place violations at every byte lane mod 8 + tail boundaries + clean register forms
    let mut buf = vec![0x90u8; 128];
    // Lane 0: WRPKRU
    buf[0..3].copy_from_slice(&[0x0F, 0x01, 0xEF]);
    // Lane 7 (crosses 8-byte word boundary!): XRSTOR
    buf[7..10].copy_from_slice(&[0x0F, 0xAE, 0x28]);
    // Lane 5: LFENCE (register form, must be ignored)
    buf[21..24].copy_from_slice(&[0x0F, 0xAE, 0xE8]);
    // Lane 3: XRSTORS
    buf[35..38].copy_from_slice(&[0x0F, 0xC7, 0x18]);
    // Tail boundary at len - 3: WRPKRU
    let len = buf.len();
    buf[len - 3..len].copy_from_slice(&[0x0F, 0x01, 0xEF]);

    let swar = scan_segment_swar(42, &buf);
    let scalar = scan_segment_scalar(42, &buf);
    assert_eq!(swar, scalar);
    assert_eq!(
        swar,
        vec![
            OpcodeViolation {
                binary_id: 42,
                offset: 0,
                kind: OpcodeKind::Wrpkru,
            },
            OpcodeViolation {
                binary_id: 42,
                offset: 7,
                kind: OpcodeKind::Xrstor,
            },
            OpcodeViolation {
                binary_id: 42,
                offset: 35,
                kind: OpcodeKind::Xrstors,
            },
            OpcodeViolation {
                binary_id: 42,
                offset: (len - 3) as u32,
                kind: OpcodeKind::Wrpkru,
            },
        ]
    );
}

#[test]
fn opcode_batch_prevents_cross_segment_false_positives_and_checks_parity() {
    let mut batch = TextScanBatch::new();
    // Segment 1 ends with 0x0F; Segment 2 starts with 0x01, 0xEF.
    // Packing MUST NOT create a cross-segment WRPKRU false positive!
    batch.push_segment(1, 0x401000, 0x5, &[0x90, 0x90, 0x0F]).unwrap();
    batch
        .push_segment(2, 0x402000, 0x5, &[0x01, 0xEF, 0x90, 0x0F, 0x01, 0xEF])
        .unwrap();

    let hits = scan_batch_cpu(&batch);
    assert_eq!(
        hits,
        vec![OpcodeViolation {
            binary_id: 2,
            offset: 3,
            kind: OpcodeKind::Wrpkru,
        }]
    );
    assert_eq!(hits[0].vaddr(&batch.segments[1]), 0x402003);

    let plan = batch.dispatch_plan(1024, 0x2000_0000);
    assert_eq!(plan.nv_compute_class, NV_CLASS_AMPERE_COMPUTE);
    assert!(plan.total_invocations >= batch.flat_text.len() as u64);

    // Unordered GPU results pass parity; missing results fail parity
    assert!(verify_scan_parity(&batch, &hits).is_ok());
    assert!(matches!(
        verify_scan_parity(&batch, &[]),
        Err(ScanError::ParityMismatch {
            cpu_count: 1,
            gpu_count: 0
        })
    ));
}

// ---------------------------------------------------------------------------
// 4. Engine 3: link_accel
// ---------------------------------------------------------------------------

#[test]
fn link_string_merge_deduplicates_across_objects() {
    let sections = vec![
        StringSectionInput {
            object_id: 1,
            data: b"sexos\0kernel\0wild\0".to_vec(),
        },
        StringSectionInput {
            object_id: 2,
            data: b"wild\0sexgpu-nv\0sexos\0".to_vec(),
        },
    ];
    let merged = merge_string_sections_cpu(&sections);
    assert_eq!(merged.input_count, 6);
    assert_eq!(merged.unique_count, 4);
    assert_eq!(merged.remaps.len(), 6);

    // "sexos" in obj 1 and obj 2 map to identical offset
    assert_eq!(merged.remaps[0].new_offset, merged.remaps[5].new_offset);
    assert_eq!(merged.slice_for(&merged.remaps[0]), b"sexos");
    // "wild" in obj 1 and obj 2 map to identical offset
    assert_eq!(merged.remaps[2].new_offset, merged.remaps[3].new_offset);
    assert_eq!(merged.slice_for(&merged.remaps[3]), b"wild");

    let plan = string_merge_dispatch_plan(merged.input_count, merged.data.len());
    assert_eq!(plan.nv_compute_class, NV_CLASS_AMPERE_COMPUTE);
}

#[test]
fn link_symbol_hash_table_gnu_hash_and_lookups() {
    assert_eq!(elf_gnu_hash(b""), 5381);
    assert_eq!(elf_gnu_hash(b"printf"), 0x156b_2bb8);

    let pool = b"kmain\0sex_alloc\0nv_submit_c7c0\0wild_reloc\0";
    let symbols = vec![
        SymbolInput {
            name_offset: 0,
            name_len: 5,
            value: 0xFFFF_8000_0010_0000,
            size: 128,
            section_idx: 1,
            binding: 1,
            sym_type: 2,
            object_id: 0,
        },
        SymbolInput {
            name_offset: 6,
            name_len: 9,
            value: 0xFFFF_8000_0010_0400,
            size: 64,
            section_idx: 1,
            binding: 1,
            sym_type: 2,
            object_id: 1,
        },
        SymbolInput {
            name_offset: 16,
            name_len: 14,
            value: 0xFFFF_8000_0010_0800,
            size: 256,
            section_idx: 1,
            binding: 1,
            sym_type: 2,
            object_id: 2,
        },
        SymbolInput {
            name_offset: 31,
            name_len: 10,
            value: 0xFFFF_8000_0010_0C00,
            size: 96,
            section_idx: 1,
            binding: 1,
            sym_type: 2,
            object_id: 3,
        },
    ];

    let table = SymbolHashTable::build_cpu(pool, &symbols);
    assert!(table.capacity.is_power_of_two());
    assert_eq!(
        table.lookup(pool, b"nv_submit_c7c0").map(|s| s.value),
        Some(0xFFFF_8000_0010_0800)
    );
    assert_eq!(
        table.lookup(pool, b"kmain").map(|s| s.value),
        Some(0xFFFF_8000_0010_0000)
    );
    assert_eq!(table.lookup(pool, b"nonexistent_sym"), None);

    let plan = symbol_hash_dispatch_plan(symbols.len(), table.capacity);
    assert_eq!(plan.total_invocations, 4);
}

#[test]
fn link_reloc_batcher_applies_all_five_elf64_x86_64_kinds() {
    let mut batch = RelocBatch::new(0x0000_7F00_0000_0000, 0x0040_8000);
    // 0: R_X86_64_64: S + A = 0x1000_0000 + 0x40
    batch.push(RelocEntry {
        target_offset: 0,
        place_vaddr: 0x0040_1000,
        symbol_vaddr: 0x1000_0000,
        addend: 0x40,
        kind: RelocKind::Abs64,
    });
    // 1: R_X86_64_PC32: S + A - P = 0x40_2000 - 4 - 0x40_1008 = 0xFF4
    batch.push(RelocEntry {
        target_offset: 8,
        place_vaddr: 0x0040_1008,
        symbol_vaddr: 0x0040_2000,
        addend: -4,
        kind: RelocKind::Pc32,
    });
    // 2: R_X86_64_PLT32: L + A - P = 0x40_0500 - 4 - 0x40_100C = -0xB10
    batch.push(RelocEntry {
        target_offset: 12,
        place_vaddr: 0x0040_100C,
        symbol_vaddr: 0x0040_0500,
        addend: -4,
        kind: RelocKind::Plt32,
    });
    // 3: R_X86_64_RELATIVE: B + A = 0x7F00_0000_0000 + 0x1234
    batch.push(RelocEntry {
        target_offset: 16,
        place_vaddr: 0x0040_1010,
        symbol_vaddr: 0,
        addend: 0x1234,
        kind: RelocKind::Relative,
    });
    // 4: R_X86_64_GOTPCREL: G + GOT + A - P = 0x18 + 0x40_8000 - 4 - 0x40_1018 = 0x6FFC
    batch.push(RelocEntry {
        target_offset: 24,
        place_vaddr: 0x0040_1018,
        symbol_vaddr: 0x18,
        addend: -4,
        kind: RelocKind::GotPcRel,
    });

    let mut image = vec![0u8; 32];
    let applied = batch.apply_relocations_cpu(&mut image).unwrap();
    assert_eq!(applied, 5);

    assert_eq!(
        u64::from_le_bytes(image[0..8].try_into().unwrap()),
        0x1000_0040
    );
    assert_eq!(
        i32::from_le_bytes(image[8..12].try_into().unwrap()),
        0x0FF4
    );
    assert_eq!(
        i32::from_le_bytes(image[12..16].try_into().unwrap()),
        -0x0B10
    );
    assert_eq!(
        u64::from_le_bytes(image[16..24].try_into().unwrap()),
        0x0000_7F00_0000_1234
    );
    assert_eq!(
        i32::from_le_bytes(image[24..28].try_into().unwrap()),
        0x6FFC
    );

    let plan = batch.dispatch_plan(image.len());
    assert_eq!(plan.total_invocations, 5);

    // Verify signed 32-bit overflow detection
    let mut bad = RelocBatch::new(0, 0);
    bad.push(RelocEntry {
        target_offset: 0,
        place_vaddr: 0,
        symbol_vaddr: 0x1_0000_0000,
        addend: 0,
        kind: RelocKind::Pc32,
    });
    let mut small = vec![0u8; 8];
    assert!(matches!(
        bad.apply_relocations_cpu(&mut small),
        Err(RelocError::Signed32Overflow { index: 0, .. })
    ));
}

// ---------------------------------------------------------------------------
// 5. Engine 4: pack_accel (LZ4 Block Framing + Patchwork A/B Delta)
// ---------------------------------------------------------------------------

#[test]
fn crc32_ieee_matches_standard_vector() {
    assert_eq!(crc32_ieee(b"123456789"), 0xCBF4_3926);
}

#[test]
fn lz4_block_roundtrip_on_edge_cases_and_rle_overlaps() {
    // Empty
    let c0 = lz4_compress_block(b"");
    assert_eq!(lz4_decompress_block(&c0, 0).unwrap(), b"");

    // Tiny (< 13 bytes)
    let tiny = b"hello sexos";
    let c1 = lz4_compress_block(tiny);
    assert_eq!(lz4_decompress_block(&c1, tiny.len()).unwrap(), tiny);

    // Highly repetitive (triggers overlapping RLE matches offset=1)
    let rle = vec![0xAAu8; 4096];
    let c2 = lz4_compress_block(&rle);
    assert!(c2.len() < 64, "expected strong RLE compression, got {}", c2.len());
    assert_eq!(lz4_decompress_block(&c2, rle.len()).unwrap(), rle);

    // Structured pattern
    let mut patterned = Vec::new();
    for i in 0..512u32 {
        patterned.extend_from_slice(b"SEXOS_INITRD_ENTRY_");
        patterned.extend_from_slice(&i.to_le_bytes());
    }
    let c3 = lz4_compress_block(&patterned);
    assert!(c3.len() < patterned.len() / 2);
    assert_eq!(
        lz4_decompress_block(&c3, patterned.len()).unwrap(),
        patterned
    );
}

#[test]
fn packed_archive_multi_block_roundtrip_and_integrity_footer() {
    // 3 full 64 KiB blocks + 1 partial block:
    // Block 0: highly compressible zeros/text
    // Block 1: pseudorandom incompressible data (exercises BlockCodec::Raw fallback)
    // Block 2: structured repeating ELF-like pages
    // Block 3: tail 1234 bytes
    let mut payload = Vec::with_capacity(PACK_BLOCK_SIZE * 3 + 1234);
    payload.extend(std::iter::repeat(b'S').take(PACK_BLOCK_SIZE));

    let mut lcg: u64 = 0x9E37_79B9_7F4A_7C15;
    for _ in 0..PACK_BLOCK_SIZE {
        lcg = lcg.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        payload.push((lcg >> 56) as u8);
    }

    for i in 0..(PACK_BLOCK_SIZE / 16) {
        payload.extend_from_slice(b"ELF64_PAGE__");
        payload.extend_from_slice(&(i as u32).to_le_bytes());
    }
    payload.extend_from_slice(&vec![0x5A; 1234]);

    let archive = compress_archive_cpu(&payload);
    assert_eq!(archive.blocks.len(), 4);
    assert_eq!(archive.blocks[0].codec, BlockCodec::Lz4Block);
    assert_eq!(archive.blocks[1].codec, BlockCodec::Raw);
    assert_eq!(archive.blocks[2].codec, BlockCodec::Lz4Block);

    let wire = archive.to_bytes();
    let parsed = PackedArchive::from_bytes(&wire).unwrap();
    assert_eq!(parsed, archive);

    let restored = decompress_archive_cpu(&parsed).unwrap();
    assert_eq!(restored, payload);

    // Flipping a byte in block 1 must be caught by per-block CRC32
    let mut tampered = parsed.clone();
    let b1_off = tampered.blocks[1].compressed_offset as usize;
    tampered.data[b1_off + 10] ^= 0xFF;
    assert!(matches!(
        decompress_archive_cpu(&tampered),
        Err(PackError::BlockCrcMismatch { block_index: 1, .. })
    ));

    let plan = pack_compress_dispatch_plan(payload.len());
    assert_eq!(plan.total_invocations, 4);
    assert_eq!(plan.nv_compute_class, NV_CLASS_AMPERE_COMPUTE);
}

#[test]
fn patchwork_ab_binary_delta_roundtrip_and_savings() {
    // Construct a 160 KiB A-slot OS image
    let mut old_img = Vec::with_capacity(160 * 1024);
    for i in 0..(160 * 1024 / 4) {
        old_img.extend_from_slice(&(i as u32).wrapping_mul(2654435761).to_le_bytes());
    }

    // B-slot image: patch 256 bytes in the middle + append 512 bytes
    let mut new_img = old_img.clone();
    for b in &mut new_img[70_000..70_256] {
        *b ^= 0xA5;
    }
    new_img.extend_from_slice(&[0xEE; 512]);

    let delta = compute_delta_cpu(&old_img, &new_img);
    assert!(
        delta.copied_bytes() > 150 * 1024,
        "expected >150 KiB copied from A-slot, got {}",
        delta.copied_bytes()
    );
    assert!(
        delta.inserted_bytes() < 2048,
        "expected <2 KiB inserted, got {}",
        delta.inserted_bytes()
    );

    let reconstructed = apply_delta_cpu(&old_img, &delta).unwrap();
    assert_eq!(reconstructed, new_img);

    // Wrong source image must fail verification
    let mut wrong_old = old_img.clone();
    wrong_old[0] ^= 0x01;
    assert_eq!(
        apply_delta_cpu(&wrong_old, &delta),
        Err(PackError::DeltaSourceHashMismatch)
    );

    let plan = delta_match_dispatch_plan(old_img.len(), new_img.len());
    assert_eq!(plan.nv_compute_class, NV_CLASS_AMPERE_COMPUTE);
    assert_eq!(plan.total_invocations, 3);
}
