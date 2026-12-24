// SPDX-License-Identifier: GPL-3.0-only
use sex_build::neutralize::{
    apply_rel32_shift, neutralize_elf_text, neutralize_plan, write_canonical_nop,
    HitClassification, NeutralizeConfig, NeutralizeError, OperandKind, PaddingKind, PaddingRange,
    ShiftDirection,
};
use sex_build::scan::{scan_elf_or_raw, ForbiddenInstruction, ScanError};

/// Builds a minimal 64-bit little-endian ET_EXEC ELF with one PF_R|PF_X PT_LOAD
/// segment at file offset `0x100` mapped at `vaddr` (`p_memsz == p_filesz`).
fn make_exec_elf(vaddr: u64, code: &[u8]) -> Vec<u8> {
    make_multi_seg_elf(&[(5, 0x100, vaddr, code.len() as u64, code)])
}

/// Builds a minimal ET_EXEC ELF with multiple PT_LOAD segments:
/// `(flags, file_offset, vaddr, memsz, bytes)`.
fn make_multi_seg_elf(segs: &[(u32, usize, u64, u64, &[u8])]) -> Vec<u8> {
    let mut max_end = 64 + segs.len() * 56;
    for &(_, off, _, _, data) in segs {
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

    for (i, &(flags, off, vaddr, memsz, data)) in segs.iter().enumerate() {
        let ph = 64 + i * 56;
        elf[ph..ph + 4].copy_from_slice(&1u32.to_le_bytes());
        elf[ph + 4..ph + 8].copy_from_slice(&flags.to_le_bytes());
        elf[ph + 8..ph + 16].copy_from_slice(&(off as u64).to_le_bytes());
        elf[ph + 16..ph + 24].copy_from_slice(&vaddr.to_le_bytes());
        elf[ph + 32..ph + 40].copy_from_slice(&(data.len() as u64).to_le_bytes());
        elf[ph + 40..ph + 48].copy_from_slice(&memsz.to_le_bytes());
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
        (5, 0x100, 0x401000, exec_code.len() as u64, &exec_code),
        (4, 0x120, 0x402000, rodata.len() as u64, &rodata),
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
    code[4..6].copy_from_slice(&[0x5D, 0xC3]); // RET stops CFG fall-through!
    // Unreachable alignment gap at code[8..40] (file offsets 0x108..0x128).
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
    assert_eq!(&out.bytes[0x10A..0x10D], &[0x90, 0x90, 0x90]);
    assert_eq!(&out.bytes[0x114..0x117], &[0x90, 0x90, 0x90]);
    assert_eq!(&out.bytes[0x11E..0x121], &[0x90, 0x90, 0x90]);
    assert_eq!(&out.bytes[0x100..0x106], &code[0..6]);
    assert!(scan_elf_or_raw(&out.bytes).unwrap().is_clean());
}

#[test]
fn p0_3_zero_fallthrough_and_sloppy_padding_ranges_are_rejected() {
    // `00 00` is executable `add [rax], al`, NOT inert padding — must reject!
    let code_zero = [0x00, 0x00, 0x0F, 0xAE, 0x28, 0x00, 0x00];
    let elf_zero = make_exec_elf(0x401000, &code_zero);
    assert!(matches!(
        neutralize_elf_text(&elf_zero, &NeutralizeConfig::strict()),
        Err(NeutralizeError::GenuineForbiddenInstruction(_))
    ));

    // Even `CC CC`-flanked triples require an explicit linker-verified PaddingRange.
    let code_cc = [0xCC, 0xCC, 0x0F, 0x01, 0xEF, 0xCC, 0xCC];
    let elf_cc = make_exec_elf(0x401000, &code_cc);
    assert!(matches!(
        neutralize_elf_text(&elf_cc, &NeutralizeConfig::strict()),
        Err(NeutralizeError::GenuineForbiddenInstruction(_))
    ));

    // Explicit PaddingRange MUST NOT override a CFG-reachable boundary (`0x90 0x90 WRPKRU`).
    let code_nop = [0x90, 0x90, 0x0F, 0x01, 0xEF, 0x90, 0x90];
    let elf_nop = make_exec_elf(0x401000, &code_nop);
    let sloppy_cfg = NeutralizeConfig::with_padding_ranges(vec![PaddingRange::new(
        0x100,
        0x107,
        PaddingKind::NopSled,
    )]);
    assert!(matches!(
        neutralize_elf_text(&elf_nop, &sloppy_cfg),
        Err(NeutralizeError::GenuineForbiddenInstruction(_))
    ));

    // Explicit PaddingRange MUST NOT override a declared `code_anchor` after `ret`.
    let code_anchored = [0xC3, 0x90, 0x0F, 0x01, 0xEF, 0xC3];
    let elf_anchored = make_exec_elf(0x401000, &code_anchored);
    let mut cfg = NeutralizeConfig::with_padding_ranges(vec![PaddingRange::new(
        0x101,
        0x106,
        PaddingKind::NopSled,
    )]);
    cfg.code_anchors.push((0, 2)); // real function starts at offset 2!
    assert!(matches!(
        neutralize_elf_text(&elf_anchored, &cfg),
        Err(NeutralizeError::GenuineForbiddenInstruction(_))
    ));
}

#[test]
fn p0_1_branch_targets_and_terminators_fail_closed() {
    // `EB 03`: JMP +3 jumps from end=2 directly to offset 5 (`0F 01 EF`).
    let jmp_code = [0xEB, 0x03, 0x90, 0x90, 0x90, 0x0F, 0x01, 0xEF, 0xC3];
    let elf_jmp = make_exec_elf(0x401000, &jmp_code);
    let cfg_pad = NeutralizeConfig::with_padding_ranges(vec![PaddingRange::new(
        0x102,
        0x109,
        PaddingKind::NopSled,
    )]);
    assert!(matches!(
        neutralize_plan(&elf_jmp, &cfg_pad),
        Err(NeutralizeError::GenuineForbiddenInstruction(_))
    ));

    // `74 03`: JE +3 jumps to offset 5 (`0F 01 EF`) even though fall-through is valid code.
    let je_target = [0x74, 0x03, 0x90, 0x90, 0x90, 0x0F, 0x01, 0xEF, 0xC3];
    let elf_je = make_exec_elf(0x401000, &je_target);
    assert!(matches!(
        neutralize_plan(&elf_je, &NeutralizeConfig::strict()),
        Err(NeutralizeError::GenuineForbiddenInstruction(_))
    ));

    // `74 01 E8 0F 01 EF 00 C3`: JE +1 jumps to offset 3 (the `0F` INSIDE `E8`'s rel32!).
    // Branch-target boundary MUST dominate the `OperandPayload(Rel32)` hit!
    let overlap_target = [0x74, 0x01, 0xE8, 0x0F, 0x01, 0xEF, 0x00, 0xC3];
    let elf_overlap = make_exec_elf(0x401000, &overlap_target);
    assert!(matches!(
        neutralize_plan(&elf_overlap, &NeutralizeConfig::strict()),
        Err(NeutralizeError::GenuineForbiddenInstruction(_))
    ));

    // `C3 E8 0F 01 EF 00`: `RET` terminates CFG before `E8`; must fail closed unless anchored.
    let after_ret = [0xC3, 0xE8, 0x0F, 0x01, 0xEF, 0x00, 0xC3];
    let elf_after_ret = make_exec_elf(0x401000, &after_ret);
    assert!(matches!(
        neutralize_plan(&elf_after_ret, &NeutralizeConfig::strict()),
        Err(NeutralizeError::GenuineForbiddenInstruction(_))
    ));
    let mut anchored_cfg = NeutralizeConfig::strict();
    anchored_cfg.code_anchors.push((0, 1));
    assert!(neutralize_plan(&elf_after_ret, &anchored_cfg).is_ok());

    // `EB 02 CC CC 0F 01 EF`: jump skips CC CC and lands directly on WRPKRU.
    let skip_cc = [0xEB, 0x02, 0xCC, 0xCC, 0x0F, 0x01, 0xEF, 0xC3];
    let elf_skip_cc = make_exec_elf(0x401000, &skip_cc);
    assert!(matches!(
        neutralize_plan(&elf_skip_cc, &NeutralizeConfig::strict()),
        Err(NeutralizeError::GenuineForbiddenInstruction(_))
    ));

    // `FF E0` (indirect `jmp rax`): terminator, so following `E8 0F 01 EF 00` is unreachable.
    let ind_jmp = [0xFF, 0xE0, 0xE8, 0x0F, 0x01, 0xEF, 0x00, 0xC3];
    let elf_ind_jmp = make_exec_elf(0x401000, &ind_jmp);
    assert!(matches!(
        neutralize_plan(&elf_ind_jmp, &NeutralizeConfig::strict()),
        Err(NeutralizeError::GenuineForbiddenInstruction(_))
    ));
}

#[test]
fn p0_2_conflicting_code_anchor_boundary_dominates_operand_payload() {
    // Anchor 0 decodes `E8 0F 01 EF 00` (operand at offset 1..5).
    // Conflicting anchor 1 explicitly starts at offset 1 (`0F 01 EF`).
    let code = [0xE8, 0x0F, 0x01, 0xEF, 0x00, 0xC3];
    let elf = make_exec_elf(0x401000, &code);
    let mut cfg = NeutralizeConfig::strict();
    cfg.code_anchors.push((0, 1));
    assert!(matches!(
        neutralize_plan(&elf, &cfg),
        Err(NeutralizeError::GenuineForbiddenInstruction(_))
    ));
}

#[test]
fn p1_1_strict_x86_64_decoder_rejects_bad_prefixes_length_and_ud_forms() {
    // `66 E8` (CALL rel16) must NOT be treated as 5-byte rel32!
    let call16 = [0x66, 0xE8, 0x0F, 0x01, 0xEF, 0x00, 0xC3];
    assert!(matches!(
        neutralize_plan(&make_exec_elf(0x401000, &call16), &NeutralizeConfig::strict()),
        Err(NeutralizeError::GenuineForbiddenInstruction(_))
    ));

    // >15-byte instruction (14 `0x66` prefixes + `E8` + rel32 = 19 bytes) -> fail closed!
    let mut over15 = vec![0x66u8; 14];
    over15.extend_from_slice(&[0xB8, 0x0F, 0x01, 0xEF, 0x00, 0xC3]);
    assert!(matches!(
        neutralize_plan(&make_exec_elf(0x401000, &over15), &NeutralizeConfig::strict()),
        Err(NeutralizeError::GenuineForbiddenInstruction(_))
    ));

    // Invalid 64-bit opcode `0x82` before hit -> fail closed!
    let op82 = [0x82, 0xC0, 0x0F, 0x01, 0xEF, 0xC3];
    assert!(matches!(
        neutralize_plan(&make_exec_elf(0x401000, &op82), &NeutralizeConfig::strict()),
        Err(NeutralizeError::GenuineForbiddenInstruction(_))
    ));

    // `#UD` forms: `0xFE /2`, `0xFF /7`, `0x8D mod==3`, `0xF0 E8` (LOCK on branch).
    let ud_cases: [&[u8]; 4] = [
        &[0xFE, 0x10, 0x0F, 0x01, 0xEF, 0xC3],
        &[0xFF, 0x38, 0x0F, 0x01, 0xEF, 0xC3],
        &[0x8D, 0xC0, 0x0F, 0x01, 0xEF, 0xC3],
        &[0xF0, 0xE8, 0x0F, 0x01, 0xEF, 0x00, 0xC3],
    ];
    for case in ud_cases {
        assert!(
            matches!(
                neutralize_plan(&make_exec_elf(0x401000, case), &NeutralizeConfig::strict()),
                Err(NeutralizeError::GenuineForbiddenInstruction(_))
            ),
            "expected fail-closed rejection for {case:02x?}"
        );
    }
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
fn rel32_and_riprel_disp32_hits_produce_accurate_single_pass_shift_plan() {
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
    assert_eq!(shift.insert_before_vaddr, 0x401001);
    assert!((1..=4).contains(&shift.section_align_shift));
    assert!(shift.linker_script_fragment.contains("SEX_SECTION_ALIGN_SHIFT"));
    assert!(shift.linker_script_fragment.contains("SUBALIGN(1)"));
    assert!(shift.linker_script_fragment.contains(".text"));
    assert_eq!(shift.predictions.len(), 1);
    assert!(shift.predictions[0].verified_clean);

    // `neutralize_elf_text` fails closed instead of returning an unshifted dirty ELF.
    assert!(matches!(
        neutralize_elf_text(&elf_call, &NeutralizeConfig::strict()),
        Err(NeutralizeError::RequiresLinkerShift(_))
    ));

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
    assert_eq!(lea_shift.direction, ShiftDirection::Add);
    assert!(lea_shift.linker_script_fragment.contains(".rodata"));
    assert!(lea_shift.linker_script_fragment.contains("SUBALIGN(1)"));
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
fn multi_hit_shift_solver_skips_bad_deltas_and_tracks_min_vaddr() {
    let unreach_code = [0xE8, 0x10, 0x0F, 0xAE, 0x28, 0xC3];
    let elf_unreach = make_exec_elf(0x401000, &unreach_code);
    let mut cfg = NeutralizeConfig::strict();
    cfg.max_shift = 4;
    assert!(matches!(
        neutralize_plan(&elf_unreach, &cfg),
        Err(NeutralizeError::ShiftPlanExhausted { attempts: 4 })
    ));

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
    assert_eq!(multi_shift.direction, ShiftDirection::Sub);
    assert_eq!(multi_shift.insert_before_vaddr, 0x401001);
    assert!(multi_shift.linker_script_fragment.contains(".text-before-caller"));
    assert_eq!(multi_shift.attempts_needed, 1);
    assert_eq!(multi_shift.seed, 0);
    let mut multi_shifted = elf_multi.clone();
    apply_rel32_shift(&mut multi_shifted, &multi_plan).unwrap();
    assert!(scan_elf_or_raw(&multi_shifted).unwrap().is_clean());
}

#[test]
fn non_shiftable_imm8_is_reported_but_never_masks_genuine_wrpkru() {
    // Pure `rol ebx, 0xf; add edi, ebp` => Unneutralizable(Imm8).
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

    // P2: Earlier Imm8 hit followed by a genuine WRPKRU MUST return GenuineForbiddenInstruction!
    let both = [0xC1, 0xC3, 0x0F, 0x01, 0xEF, 0x0F, 0x01, 0xEF, 0xC3];
    let elf_both = make_exec_elf(0x401000, &both);
    assert!(matches!(
        neutralize_plan(&elf_both, &NeutralizeConfig::strict()),
        Err(NeutralizeError::GenuineForbiddenInstruction(_))
    ));
}

#[test]
fn cross_page_boundary_triple_is_detected_and_neutralized() {
    let mut code = vec![0x90u8; 0x1010];
    // Place `RET` terminator before the unreachable padding gap straddling 4094..4097.
    code[4089] = 0xC3;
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
fn p1_2_two_and_three_segment_seams_and_overlaps_are_handled() {
    // 2-segment seam with `RET` terminator before unreachable padding byte `0x0F`.
    let seg0 = [0xC3, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x0F];
    let seg1 = [0x01, 0xEF, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90];

    let discontig = make_multi_seg_elf(&[
        (5, 0x100, 0x401FF8, seg0.len() as u64, &seg0),
        (5, 0x120, 0x402000, seg1.len() as u64, &seg1),
    ]);
    assert!(matches!(
        neutralize_plan(&discontig, &NeutralizeConfig::strict()),
        Err(NeutralizeError::GenuineForbiddenInstruction(_))
    ));

    let contig = make_multi_seg_elf(&[
        (5, 0x100, 0x401FF8, seg0.len() as u64, &seg0),
        (5, 0x108, 0x402000, seg1.len() as u64, &seg1),
    ]);
    let cfg = NeutralizeConfig::with_padding_ranges(vec![PaddingRange::new(
        0x101,
        0x110,
        PaddingKind::NopSled,
    )]);
    let out = neutralize_elf_text(&contig, &cfg).unwrap();
    assert_eq!(out.plan.hits.len(), 1);
    assert!(out.plan.hits[0].crosses_page_boundary);
    assert_eq!(out.plan.hits[0].page_offset, 4095);
    assert_eq!(out.rewrites_applied, 1);
    assert!(neutralize_plan(&out.bytes, &NeutralizeConfig::strict()).unwrap().is_clean());

    // 3-segment 1-byte seam: [0x0F] + [0x01] + [0xEF] MUST be caught!
    let three_seg = make_multi_seg_elf(&[
        (5, 0x100, 0x401FFF, 1, &[0x0F]),
        (5, 0x101, 0x402000, 1, &[0x01]),
        (5, 0x102, 0x402001, 1, &[0xEF]),
    ]);
    let err = neutralize_plan(&three_seg, &NeutralizeConfig::strict()).unwrap_err();
    assert!(matches!(err, NeutralizeError::GenuineForbiddenInstruction(h) if h.vaddr == 0x401FFF));

    // Overlapping VA ranges MUST be rejected with OverlappingSegments.
    let va_overlap = make_multi_seg_elf(&[
        (5, 0x100, 0x401000, 16, &[0x90; 16]),
        (5, 0x120, 0x401008, 16, &[0x90; 16]),
    ]);
    assert_eq!(
        neutralize_plan(&va_overlap, &NeutralizeConfig::strict()),
        Err(NeutralizeError::Scan(ScanError::OverlappingSegments))
    );

    // Overlapping file ranges MUST be rejected with OverlappingSegments.
    let file_overlap = make_multi_seg_elf(&[
        (5, 0x100, 0x401000, 16, &[0x90; 16]),
        (5, 0x108, 0x402000, 16, &[0x90; 16]),
    ]);
    assert_eq!(
        neutralize_plan(&file_overlap, &NeutralizeConfig::strict()),
        Err(NeutralizeError::Scan(ScanError::OverlappingSegments))
    );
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
fn malformed_truncated_and_overflowing_elfs_return_errors() {
    assert_eq!(
        neutralize_elf_text(b"\x7fELF", &NeutralizeConfig::strict()),
        Err(NeutralizeError::TruncatedElfHeader)
    );
    assert_eq!(
        neutralize_plan(b"\x7fELF\x02\x01\x01\x00", &NeutralizeConfig::strict()),
        Err(NeutralizeError::TruncatedElfHeader)
    );

    // PaddingRange overflow check.
    let pad = PaddingRange::new(0, u64::MAX, PaddingKind::NopSled);
    assert!(!pad.contains_triple(u64::MAX - 1));
    assert!(!pad.contains_triple(u64::MAX));

    // Unsupported e_type (ET_CORE = 4).
    let mut core_elf = make_exec_elf(0x401000, &[0x90; 8]);
    core_elf[16..18].copy_from_slice(&4u16.to_le_bytes());
    assert_eq!(
        neutralize_plan(&core_elf, &NeutralizeConfig::strict()),
        Err(NeutralizeError::Scan(ScanError::UnsupportedElfClass))
    );

    // p_filesz > p_memsz.
    let bad_memsz = make_multi_seg_elf(&[(5, 0x100, 0x401000, 4, &[0x90; 16])]);
    assert_eq!(
        neutralize_plan(&bad_memsz, &NeutralizeConfig::strict()),
        Err(NeutralizeError::Scan(ScanError::SegmentOutOfBounds))
    );

    // p_vaddr + p_memsz overflowing u64::MAX.
    let va_ovf = make_multi_seg_elf(&[(5, 0x100, u64::MAX - 4, 16, &[0x90; 8])]);
    assert_eq!(
        neutralize_plan(&va_ovf, &NeutralizeConfig::strict()),
        Err(NeutralizeError::Scan(ScanError::SegmentOutOfBounds))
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
