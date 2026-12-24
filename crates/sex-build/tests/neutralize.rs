// SPDX-License-Identifier: GPL-3.0-only
use sex_build::neutralize::{
    apply_rel32_shift, neutralize_elf_text, neutralize_plan, write_canonical_nop,
    HitClassification, NeutralizeConfig, NeutralizeError, OperandKind, PaddingKind, PaddingRange,
};
use sex_build::scan::{scan_elf_or_raw, ForbiddenInstruction, ScanError};

/// Builds a minimal 64-bit little-endian ET_EXEC ELF with one PF_R|PF_X PT_LOAD
/// segment at file offset `0x100` mapped at `vaddr`.
fn make_exec_elf(vaddr: u64, code: &[u8]) -> Vec<u8> {
    let seg_off = 0x100usize;
    let mut elf = vec![0u8; seg_off + code.len()];
    elf[0..4].copy_from_slice(b"\x7fELF");
    elf[4] = 2; // ELFCLASS64
    elf[5] = 1; // ELFDATA2LSB
    elf[16..18].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC
    elf[32..40].copy_from_slice(&64u64.to_le_bytes()); // e_phoff
    elf[54..56].copy_from_slice(&56u16.to_le_bytes()); // e_phentsize
    elf[56..58].copy_from_slice(&1u16.to_le_bytes()); // e_phnum

    let ph = 64;
    elf[ph..ph + 4].copy_from_slice(&1u32.to_le_bytes()); // PT_LOAD
    elf[ph + 4..ph + 8].copy_from_slice(&5u32.to_le_bytes()); // PF_R | PF_X
    elf[ph + 8..ph + 16].copy_from_slice(&(seg_off as u64).to_le_bytes());
    elf[ph + 16..ph + 24].copy_from_slice(&vaddr.to_le_bytes());
    elf[ph + 32..ph + 40].copy_from_slice(&(code.len() as u64).to_le_bytes());
    elf[ph + 40..ph + 48].copy_from_slice(&(code.len() as u64).to_le_bytes());
    elf[seg_off..seg_off + code.len()].copy_from_slice(code);
    elf
}

/// Builds a minimal ET_EXEC ELF with multiple PT_LOAD segments.
fn make_multi_seg_elf(segs: &[(u32, usize, u64, &[u8])]) -> Vec<u8> {
    let mut max_end = 64 + segs.len() * 56;
    for &(_, off, _, data) in segs {
        max_end = max_end.max(off + data.len());
    }
    let mut elf = vec![0u8; max_end];
    elf[0..4].copy_from_slice(b"\x7fELF");
    elf[4] = 2;
    elf[5] = 1;
    elf[16..18].copy_from_slice(&2u16.to_le_bytes());
    elf[32..40].copy_from_slice(&64u64.to_le_bytes());
    elf[54..56].copy_from_slice(&56u16.to_le_bytes());
    elf[56..58].copy_from_slice(&(segs.len() as u16).to_le_bytes());

    for (i, &(flags, off, vaddr, data)) in segs.iter().enumerate() {
        let ph = 64 + i * 56;
        elf[ph..ph + 4].copy_from_slice(&1u32.to_le_bytes());
        elf[ph + 4..ph + 8].copy_from_slice(&flags.to_le_bytes());
        elf[ph + 8..ph + 16].copy_from_slice(&(off as u64).to_le_bytes());
        elf[ph + 16..ph + 24].copy_from_slice(&vaddr.to_le_bytes());
        elf[ph + 32..ph + 40].copy_from_slice(&(data.len() as u64).to_le_bytes());
        elf[ph + 40..ph + 48].copy_from_slice(&(data.len() as u64).to_le_bytes());
        elf[off..off + data.len()].copy_from_slice(data);
    }
    elf
}

#[test]
fn clean_elf_is_byte_identical_with_zero_hits() {
    // push rbp; mov rbp, rsp; lfence (0F AE E8 - allowed!); pop rbp; ret
    let code = [0x55, 0x48, 0x89, 0xE5, 0x0F, 0xAE, 0xE8, 0x5D, 0xC3];
    let elf = make_exec_elf(0x401000, &code);
    let out = neutralize_elf_text(&elf, &NeutralizeConfig::strict()).unwrap();
    assert_eq!(out.bytes, elf);
    assert_eq!(out.rewrites_applied, 0);
    assert!(out.plan.is_clean());
    assert!(scan_elf_or_raw(&out.bytes).unwrap().is_clean());
}

#[test]
fn non_executable_segment_data_is_untouched() {
    let exec_code = [0x90, 0x90, 0x90, 0xC3];
    let rodata = [0x0F, 0x01, 0xEF, 0x0F, 0xAE, 0x28, 0x0F, 0xC7, 0x18];
    let elf = make_multi_seg_elf(&[
        (5, 0x100, 0x401000, &exec_code),
        (4, 0x120, 0x402000, &rodata),
    ]);
    let out = neutralize_elf_text(&elf, &NeutralizeConfig::strict()).unwrap();
    assert_eq!(out.bytes, elf);
    assert_eq!(out.rewrites_applied, 0);
    assert_eq!(out.plan.regions_scanned, 1);
}

#[test]
fn accidental_triples_in_verified_padding_are_neutralized_to_zero_hits() {
    let mut code = vec![0x90u8; 48];
    code[0..4].copy_from_slice(&[0x55, 0x48, 0x89, 0xE5]);
    code[4..6].copy_from_slice(&[0x5D, 0xC3]);
    // Alignment gap at code[8..40] (file offsets 0x108..0x128) holding all 3 forbidden triples.
    code[10..13].copy_from_slice(&[0x0F, 0x01, 0xEF]); // WRPKRU
    code[20..23].copy_from_slice(&[0x0F, 0xAE, 0x28]); // XRSTOR [rax]
    code[30..33].copy_from_slice(&[0x0F, 0xC7, 0x18]); // XRSTORS [rax]

    let elf = make_exec_elf(0x401000, &code);
    assert!(!scan_elf_or_raw(&elf).unwrap().is_clean());

    let cfg = NeutralizeConfig::with_padding_ranges(vec![PaddingRange::new(
        0x108,
        0x128,
        PaddingKind::NopSled,
    )]);
    let out = neutralize_elf_text(&elf, &cfg).unwrap();
    assert_eq!(out.rewrites_applied, 3);
    assert_eq!(out.plan.hits.len(), 3);
    assert_eq!(out.plan.hits[0].triple_kind, ForbiddenInstruction::Wrpkru);
    assert_eq!(out.plan.hits[1].triple_kind, ForbiddenInstruction::Xrstor);
    assert_eq!(out.plan.hits[2].triple_kind, ForbiddenInstruction::Xrstors);
    assert_eq!(out.plan.hits[0].file_offset, 0x10A);
    assert_eq!(out.plan.hits[0].vaddr, 0x40100A);
    // All 3 replaced with canonical NOPs.
    assert_eq!(&out.bytes[0x10A..0x10D], &[0x90, 0x90, 0x90]);
    assert_eq!(&out.bytes[0x114..0x117], &[0x90, 0x90, 0x90]);
    assert_eq!(&out.bytes[0x11E..0x121], &[0x90, 0x90, 0x90]);
    // Unrelated function bytes untouched.
    assert_eq!(&out.bytes[0x100..0x106], &code[0..6]);
    // Post-condition re-scan passes cleanly.
    assert!(scan_elf_or_raw(&out.bytes).unwrap().is_clean());
}

#[test]
fn heuristic_padding_allows_int3_and_zero_flanks_but_rejects_nop_flanks() {
    // Flanked by CC CC on both sides -> neutralized only when heuristic mode is enabled.
    let code_cc = [0xCC, 0xCC, 0x0F, 0x01, 0xEF, 0xCC, 0xCC];
    let elf_cc = make_exec_elf(0x401000, &code_cc);
    assert!(matches!(
        neutralize_elf_text(&elf_cc, &NeutralizeConfig::strict()),
        Err(NeutralizeError::GenuineForbiddenInstruction(_))
    ));
    let mut cfg = NeutralizeConfig::strict();
    cfg.allow_heuristic_pad_rewrite = true;
    let out = neutralize_elf_text(&elf_cc, &cfg).unwrap();
    assert_eq!(out.rewrites_applied, 1);
    assert!(scan_elf_or_raw(&out.bytes).unwrap().is_clean());

    // Flanked by 00 00 -> also allowed under heuristic mode.
    let code_zero = [0x00, 0x00, 0x0F, 0xAE, 0x28, 0x00, 0x00];
    let elf_zero = make_exec_elf(0x401000, &code_zero);
    let out_zero = neutralize_elf_text(&elf_zero, &cfg).unwrap();
    assert_eq!(out_zero.rewrites_applied, 1);
    assert!(scan_elf_or_raw(&out_zero.bytes).unwrap().is_clean());

    // Flanked by 90 90 (fall-through NOPs!) -> MUST STILL BE REJECTED!
    let code_nop = [0x90, 0x90, 0x0F, 0x01, 0xEF, 0x90, 0x90];
    let elf_nop = make_exec_elf(0x401000, &code_nop);
    assert!(matches!(
        neutralize_elf_text(&elf_nop, &cfg),
        Err(NeutralizeError::GenuineForbiddenInstruction(_))
    ));
}

#[test]
fn genuine_instructions_at_instruction_start_are_rejected_never_mutated() {
    let cases: [(&[u8], ForbiddenInstruction); 4] = [
        (&[0x0F, 0x01, 0xEF, 0xC3], ForbiddenInstruction::Wrpkru),
        (
            &[0x55, 0x48, 0x89, 0xE5, 0x0F, 0x01, 0xEF, 0x5D, 0xC3],
            ForbiddenInstruction::Wrpkru,
        ),
        (
            &[0x48, 0x89, 0xE5, 0x0F, 0xAE, 0x28, 0xC3],
            ForbiddenInstruction::Xrstor,
        ),
        (&[0x0F, 0xC7, 0x18, 0xC3], ForbiddenInstruction::Xrstors),
    ];

    for (code, expected) in cases {
        let elf = make_exec_elf(0x401000, code);
        let err = neutralize_elf_text(&elf, &NeutralizeConfig::strict()).unwrap_err();
        match err {
            NeutralizeError::GenuineForbiddenInstruction(hit) => {
                assert_eq!(hit.triple_kind, expected);
                assert!(matches!(
                    hit.classification,
                    HitClassification::GenuineOrAmbiguous { .. }
                ));
            }
            other => panic!("expected GenuineForbiddenInstruction for {expected}, got {other:?}"),
        }
    }
}

#[test]
fn rel32_and_riprel_disp32_hits_produce_deterministic_single_pass_shift_plan() {
    // `call +0x00EF010F` (E8 0F 01 EF 00) followed by `ret` (C3)
    let call_code = [0xE8, 0x0F, 0x01, 0xEF, 0x00, 0xC3];
    let elf_call = make_exec_elf(0x401000, &call_code);

    let plan = neutralize_plan(&elf_call, &NeutralizeConfig::strict()).unwrap();
    assert_eq!(plan.hits.len(), 1);
    assert!(matches!(
        plan.hits[0].classification,
        HitClassification::OperandPayload {
            operand_kind: OperandKind::Rel32,
            ..
        }
    ));
    let shift = plan.shift_plan.as_ref().expect("expected deterministic shift plan");
    assert_eq!(shift.attempts_needed, 1);
    assert_eq!(shift.seed, 0);
    assert!((1..=4).contains(&shift.section_align_shift));
    assert!(shift.linker_script_fragment.contains("SEX_SECTION_ALIGN_SHIFT"));
    assert_eq!(shift.predictions.len(), 1);
    assert!(shift.predictions[0].verified_clean);

    // `neutralize_elf_text` must fail closed instead of returning an unshifted dirty ELF.
    assert!(matches!(
        neutralize_elf_text(&elf_call, &NeutralizeConfig::strict()),
        Err(NeutralizeError::RequiresLinkerShift(_))
    ));

    // Applying the deterministic shift delta yields a clean binary on attempt 1.
    let mut shifted = elf_call.clone();
    apply_rel32_shift(&mut shifted, &plan).unwrap();
    assert!(scan_elf_or_raw(&shifted).unwrap().is_clean());

    // `lea rax, [rip + 0x00EF010F]` (48 8D 05 0F 01 EF 00) followed by `ret` (C3)
    let lea_code = [0x48, 0x8D, 0x05, 0x0F, 0x01, 0xEF, 0x00, 0xC3];
    let elf_lea = make_exec_elf(0x401000, &lea_code);
    let lea_plan = neutralize_plan(&elf_lea, &NeutralizeConfig::strict()).unwrap();
    assert!(matches!(
        lea_plan.hits[0].classification,
        HitClassification::OperandPayload {
            operand_kind: OperandKind::RipRelDisp32,
            ..
        }
    ));
    let lea_shift = lea_plan.shift_plan.as_ref().unwrap();
    assert_eq!(lea_shift.attempts_needed, 1);
    assert_eq!(lea_shift.seed, 0);
    let mut lea_shifted = elf_lea.clone();
    apply_rel32_shift(&mut lea_shifted, &lea_plan).unwrap();
    assert!(scan_elf_or_raw(&lea_shifted).unwrap().is_clean());

    // Near conditional jump `je +0x00EF010F` (0F 84 0F 01 EF 00)
    let je_code = [0x0F, 0x84, 0x0F, 0x01, 0xEF, 0x00, 0xC3];
    let elf_je = make_exec_elf(0x401000, &je_code);
    let je_plan = neutralize_plan(&elf_je, &NeutralizeConfig::strict()).unwrap();
    let mut je_shifted = elf_je.clone();
    apply_rel32_shift(&mut je_shifted, &je_plan).unwrap();
    assert!(scan_elf_or_raw(&je_shifted).unwrap().is_clean());
}

#[test]
fn multi_hit_shift_solver_skips_bad_deltas_and_handles_exhaustion() {
    // Unreachable carry/borrow within 4 bytes: neither +1..=4 nor -1..=4 alters
    // byte 1 (`0x0F`), so `max_shift = 4` must fail closed with ShiftPlanExhausted.
    let unreach_code = [0xE8, 0x10, 0x0F, 0xAE, 0x28, 0xC3];
    let elf_unreach = make_exec_elf(0x401000, &unreach_code);
    let mut cfg = NeutralizeConfig::strict();
    cfg.max_shift = 4;
    assert!(matches!(
        neutralize_plan(&elf_unreach, &cfg),
        Err(NeutralizeError::ShiftPlanExhausted { attempts: 4 })
    ));

    // Multi-hit case:
    //   Hit 1: `call +0x00EF010F` (delta=1,2,3 all clean)
    //   Hit 2: `call +0x28AE0F02` (delta=1,2 fail; delta=3 Sub borrows to 0x28AE0EFF -> clean!)
    // Solver must skip deltas 1 and 2 deterministically and emit delta=3 Sub in 1 pass!
    let multi_code = [
        0xE8, 0x0F, 0x01, 0xEF, 0x00,
        0xE8, 0x02, 0x0F, 0xAE, 0x28,
        0xC3,
    ];
    let elf_multi = make_exec_elf(0x401000, &multi_code);
    let multi_plan = neutralize_plan(&elf_multi, &NeutralizeConfig::strict()).unwrap();
    assert_eq!(multi_plan.hits.len(), 2);
    let multi_shift = multi_plan.shift_plan.as_ref().unwrap();
    assert_eq!(multi_shift.section_align_shift, 3);
    assert_eq!(multi_shift.attempts_needed, 1);
    assert_eq!(multi_shift.seed, 0);
    let mut multi_shifted = elf_multi.clone();
    apply_rel32_shift(&mut multi_shifted, &multi_plan).unwrap();
    assert!(scan_elf_or_raw(&multi_shifted).unwrap().is_clean());

    // By contrast, `[0xFF, 0x0F, 0x01, 0xEF]` carries on delta=1 Add (`0x00, 0x10, 0x01, 0xEF`).
    let carry_code = [0xE8, 0xFF, 0x0F, 0x01, 0xEF, 0xC3];
    let elf_carry = make_exec_elf(0x401000, &carry_code);
    let plan = neutralize_plan(&elf_carry, &NeutralizeConfig::strict()).unwrap();
    let shift = plan.shift_plan.as_ref().unwrap();
    assert_eq!(shift.section_align_shift, 1);
    assert_eq!(shift.attempts_needed, 1);
    let mut shifted = elf_carry.clone();
    apply_rel32_shift(&mut shifted, &plan).unwrap();
    assert!(scan_elf_or_raw(&shifted).unwrap().is_clean());
}

#[test]
fn non_shiftable_imm8_accidental_hit_is_reported_honestly() {
    // Classic compiler accident from scripts/key_bytes.py:
    // `rol ebx, 0xf; add edi, ebp` => C1 C3 0F 01 EF
    let code = [0xC1, 0xC3, 0x0F, 0x01, 0xEF, 0xC3];
    let elf = make_exec_elf(0x401000, &code);
    let err = neutralize_plan(&elf, &NeutralizeConfig::strict()).unwrap_err();
    match err {
        NeutralizeError::Unneutralizable { hit, .. } => {
            assert_eq!(hit.triple_kind, ForbiddenInstruction::Wrpkru);
            assert!(matches!(
                hit.classification,
                HitClassification::OperandPayload {
                    operand_kind: OperandKind::Imm8,
                    ..
                }
            ));
        }
        other => panic!("expected Unneutralizable(Imm8), got {other:?}"),
    }
}

#[test]
fn cross_page_boundary_triple_is_detected_and_neutralized() {
    // Put a 0x2000-byte executable segment starting at 0x401000.
    // Page boundary is at relative offset 4096 (0x1000, vaddr 0x402000).
    let mut code = vec![0x90u8; 0x1010];
    // Place WRPKRU at 4094..4097 (vaddr 0x401FFE..0x402001).
    code[4094..4097].copy_from_slice(&[0x0F, 0x01, 0xEF]);
    let elf = make_exec_elf(0x401000, &code);

    let cfg = NeutralizeConfig::with_padding_ranges(vec![PaddingRange::new(
        0x100 + 4090,
        0x100 + 4102,
        PaddingKind::NopSled,
    )]);
    let out = neutralize_elf_text(&elf, &cfg).unwrap();
    assert_eq!(out.plan.hits.len(), 1);
    assert_eq!(out.plan.hits[0].page_offset, 4094);
    assert!(out.plan.hits[0].crosses_page_boundary);
    assert_eq!(out.rewrites_applied, 1);
    assert!(scan_elf_or_raw(&out.bytes).unwrap().is_clean());
}

#[test]
fn cross_segment_seam_triple_is_detected_and_handled_fail_closed() {
    // Two virtually adjacent segments sharing a 4 KiB page boundary:
    // seg0: vaddr 0x401FF8..0x402000 (ends with 0x0F at 0x401FFF)
    // seg1: vaddr 0x402000..0x402008 (starts with 0x01, 0xEF)
    let seg0 = [0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x0F];
    let seg1 = [0x01, 0xEF, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90];

    // Discontiguous on disk -> MUST fail closed even with padding range covering seg0!
    let discontig = make_multi_seg_elf(&[
        (5, 0x100, 0x401FF8, &seg0),
        (5, 0x120, 0x402000, &seg1),
    ]);
    assert!(matches!(
        neutralize_plan(&discontig, &NeutralizeConfig::strict()),
        Err(NeutralizeError::GenuineForbiddenInstruction(_))
    ));

    // Contiguous on disk inside verified PaddingRange -> neutralized cleanly!
    let contig = make_multi_seg_elf(&[
        (5, 0x100, 0x401FF8, &seg0),
        (5, 0x108, 0x402000, &seg1),
    ]);
    let cfg = NeutralizeConfig::with_padding_ranges(vec![PaddingRange::new(
        0x100,
        0x110,
        PaddingKind::NopSled,
    )]);
    let out = neutralize_elf_text(&contig, &cfg).unwrap();
    assert_eq!(out.plan.hits.len(), 1);
    assert!(out.plan.hits[0].crosses_page_boundary);
    assert_eq!(out.plan.hits[0].page_offset, 4095);
    assert_eq!(out.rewrites_applied, 1);
    assert!(neutralize_plan(&out.bytes, &NeutralizeConfig::strict()).unwrap().is_clean());
}

#[test]
fn canonical_nop_writer_produces_clean_encodings() {
    let mut even = [0xFFu8; 6];
    write_canonical_nop(&mut even);
    assert_eq!(even, [0x66, 0x90, 0x66, 0x90, 0x66, 0x90]);

    let mut odd = [0xFFu8; 3];
    write_canonical_nop(&mut odd);
    assert_eq!(odd, [0x90, 0x90, 0x90]);
}

#[test]
fn malformed_and_truncated_elfs_return_errors_without_panicking() {
    // Truncated magic-only ELF
    assert_eq!(
        neutralize_elf_text(b"\x7fELF", &NeutralizeConfig::strict()),
        Err(NeutralizeError::TruncatedElfHeader)
    );
    assert_eq!(
        neutralize_plan(b"\x7fELF\x02\x01\x01\x00", &NeutralizeConfig::strict()),
        Err(NeutralizeError::TruncatedElfHeader)
    );

    // 32-bit ELFCLASS32
    let mut elf32 = vec![0u8; 64];
    elf32[0..4].copy_from_slice(b"\x7fELF");
    elf32[4] = 1;
    elf32[5] = 1;
    assert_eq!(
        neutralize_plan(&elf32, &NeutralizeConfig::strict()),
        Err(NeutralizeError::Scan(ScanError::UnsupportedElfClass))
    );

    // Big-endian ELFDATA2MSB
    let mut elf_be = vec![0u8; 64];
    elf_be[0..4].copy_from_slice(b"\x7fELF");
    elf_be[4] = 2;
    elf_be[5] = 2;
    assert_eq!(
        neutralize_plan(&elf_be, &NeutralizeConfig::strict()),
        Err(NeutralizeError::Scan(ScanError::UnsupportedElfClass))
    );

    // Overflowing e_phoff
    let mut elf_ovf = vec![0u8; 64];
    elf_ovf[0..4].copy_from_slice(b"\x7fELF");
    elf_ovf[4] = 2;
    elf_ovf[5] = 1;
    elf_ovf[16..18].copy_from_slice(&2u16.to_le_bytes());
    elf_ovf[32..40].copy_from_slice(&u64::MAX.to_le_bytes());
    elf_ovf[54..56].copy_from_slice(&56u16.to_le_bytes());
    elf_ovf[56..58].copy_from_slice(&1u16.to_le_bytes());
    assert_eq!(
        neutralize_plan(&elf_ovf, &NeutralizeConfig::strict()),
        Err(NeutralizeError::Scan(ScanError::TruncatedProgramHeaders))
    );

    // Segment extending past EOF
    let mut elf_oob = make_exec_elf(0x401000, &[0x90; 16]);
    elf_oob[64 + 32..64 + 40].copy_from_slice(&4096u64.to_le_bytes());
    assert_eq!(
        neutralize_plan(&elf_oob, &NeutralizeConfig::strict()),
        Err(NeutralizeError::Scan(ScanError::SegmentOutOfBounds))
    );

    // Truncated ET_REL section headers
    let mut obj_trunc = vec![0u8; 64];
    obj_trunc[0..4].copy_from_slice(b"\x7fELF");
    obj_trunc[4] = 2;
    obj_trunc[5] = 1;
    obj_trunc[16..18].copy_from_slice(&1u16.to_le_bytes()); // ET_REL
    obj_trunc[40..48].copy_from_slice(&64u64.to_le_bytes());
    obj_trunc[58..60].copy_from_slice(&64u16.to_le_bytes());
    obj_trunc[60..62].copy_from_slice(&2u16.to_le_bytes());
    assert_eq!(
        neutralize_plan(&obj_trunc, &NeutralizeConfig::strict()),
        Err(NeutralizeError::Scan(ScanError::TruncatedSectionHeaders))
    );
}
