// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! RDNA 3.5 (`gfx1151`, Wave32) ISA encoding, SPIR-V compilation, and LLVM
//! `llvm-mc --mcpu=gfx1151` disassembly oracle checks.

use sex_bobbin::gfx1151::{
    self, assemble, compute_pgm_rsrc, encode, listing, Cmp, Instr, MemWidth, SReg, Sop1Op, Sop2Op,
    Src, VReg, Vop2Op, WaitCnt,
};
use sex_bobbin::samples::{int_mix, saxpy, udiv_umod, vector_add};
use sex_bobbin::{compile_gfx1151, spirv};

fn llvm_mc_disassemble(bytes: &[u8]) -> Option<Vec<String>> {
    use std::io::Write;
    use std::process::{Command, Stdio};
    let Ok(mut child) = Command::new("llvm-mc")
        .args([
            "-disassemble",
            "-arch=amdgcn",
            "-mcpu=gfx1151",
            "-mattr=+wavefrontsize32,+real-true16",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    else {
        return None;
    };
    {
        let stdin = child.stdin.as_mut().unwrap();
        let hex: Vec<String> = bytes.iter().map(|b| format!("0x{b:02x}")).collect();
        stdin.write_all(hex.join(" ").as_bytes()).unwrap();
    }
    let out = child.wait_with_output().unwrap();
    assert!(
        out.status.success(),
        "llvm-mc rejected gfx1151 bytes:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8(out.stdout).unwrap();
    Some(
        stdout
            .lines()
            .map(|l| l.trim().to_string())
            .filter(|l| !l.is_empty())
            .collect(),
    )
}

fn assert_matches_llvm(name: &str, code: &[Instr], bytes: &[u8]) {
    assert_eq!(bytes.len() % 256, 0, "{name}: must be 256-byte aligned");
    let ours: Vec<String> = listing(code)
        .lines()
        .map(|l| l.trim().to_string())
        .filter(|l| !l.is_empty())
        .collect();
    if let Some(theirs) = llvm_mc_disassemble(bytes) {
        assert_eq!(
            ours.len(),
            theirs.len(),
            "{name}: instruction count mismatch\nours:\n{}\ntheirs:\n{}",
            ours.join("\n"),
            theirs.join("\n")
        );
        for (i, (o, t)) in ours.iter().zip(theirs.iter()).enumerate() {
            assert_eq!(o, t, "{name} instruction #{i} mismatch");
        }
    }
}

#[test]
fn gfx1151_instruction_encodings_match_llvm_mc() {
    let cases: &[(Instr, &[u32])] = &[
        (Instr::Endpgm, &[0xbfb0_0000]),
        (Instr::CodeEnd, &[0xbf9f_0000]),
        (Instr::Barrier, &[0xbfbd_0000]),
        (Instr::WaitCnt(WaitCnt::VMCNT0), &[0xbf89_03f7]),
        (Instr::WaitCnt(WaitCnt::LGKMCNT0), &[0xbf89_fc07]),
        (Instr::WaitCnt(WaitCnt::ALL0), &[0xbf89_0007]),
        (Instr::WaitVsCnt0, &[0xbc7c_0000]),
        (Instr::Branch(1), &[0xbfa0_0001]),
        (Instr::CBranchExecz(-4), &[0xbfa5_fffc]),
        (Instr::Sop1 { op: Sop1Op::MovB32, d: SReg(0), s0: Src::S(SReg(1)) }, &[0xbe80_0001]),
        (
            Instr::Sop1 { op: Sop1Op::MovB32, d: SReg(0), s0: Src::Imm(0x1234_5678) },
            &[0xbe80_00ff, 0x1234_5678],
        ),
        (
            Instr::Sop1 { op: Sop1Op::AndSaveExecB32, d: SReg(2), s0: Src::S(SReg::VCC_LO) },
            &[0xbe82_206a],
        ),
        (
            Instr::Sop2 {
                op: Sop2Op::AndNot1B32,
                d: SReg::EXEC_LO,
                s0: Src::S(SReg::EXEC_LO),
                s1: Src::S(SReg(2)),
            },
            &[0x917e_027e],
        ),
        (
            Instr::SLoad { width: MemWidth::B64, d: SReg(4), sbase: SReg(0), offset: 0x100 },
            &[0xf404_0100, 0xf800_0100],
        ),
        (
            Instr::Vop2 { op: Vop2Op::AndB32, d: VReg(0), s0: Src::Imm(0x3ff), s1: VReg(0) },
            &[0x3600_00ff, 0x0000_03ff],
        ),
        (
            Instr::VBfeU32 { d: VReg(0), s0: Src::V(VReg(0)), offset: Src::Imm(10), width: Src::Imm(10) },
            &[0xd610_0000, 0x0229_1500],
        ),
        (
            Instr::VFmaF32 {
                d: VReg(0),
                s0: Src::V(VReg(1)),
                s1: Src::V(VReg(2)),
                s2: Src::V(VReg(3)),
                neg: [false; 3],
            },
            &[0xd613_0000, 0x040e_0501],
        ),
        (
            Instr::VCmp {
                cmp: Cmp::Ge,
                signed: false,
                float: false,
                d: SReg(2),
                s0: Src::V(VReg(0)),
                s1: Src::S(SReg(0)),
            },
            &[0xd44e_0002, 0x0000_0100],
        ),
        (
            Instr::VMulU32 {
                high: false,
                d: VReg(0),
                s0: Src::S(SReg(2)),
                s1: Src::Imm(0x100),
            },
            &[0xd72c_0000, 0x0001_fe02, 0x0000_0100],
        ),
        (
            Instr::VMbcntLo {
                d: VReg(1),
                s0: Src::Imm(u32::MAX),
                s1: Src::Imm(0),
            },
            &[0xd71f_0001, 0x0001_00c1],
        ),
        (
            Instr::Vop2E64 {
                op: Vop2Op::LshrRevB32,
                d: VReg(1),
                s0: Src::Imm(1),
                s1: Src::S(SReg(5)),
                s2: None,
            },
            &[0xd519_0001, 0x0000_0a81],
        ),
        (
            Instr::Vop2E64 {
                op: Vop2Op::CndMaskB32,
                d: VReg(4),
                s0: Src::V(VReg(4)),
                s1: Src::V(VReg(5)),
                s2: Some(Src::S(SReg(12))),
            },
            &[0xd501_0004, 0x0032_0b04],
        ),
        (
            Instr::CvtF32F16High { d: VReg(5), s0: VReg(1) },
            &[0xd58b_0805, 0x0000_0101],
        ),
        (
            Instr::GlobalLoad {
                width: MemWidth::B32,
                d: VReg(0),
                vaddr: VReg(1),
                saddr: SReg(2),
                offset: 16,
            },
            &[0xdc52_0010, 0x0002_0001],
        ),
        (
            Instr::GlobalStore {
                width: MemWidth::B32,
                vaddr: VReg(1),
                vdata: VReg(0),
                saddr: SReg(2),
                offset: 16,
            },
            &[0xdc6a_0010, 0x0002_0001],
        ),
        (
            Instr::DsLoadB32 { d: VReg(0), vaddr: VReg(1), offset: 16 },
            &[0xd8d8_0010, 0x0000_0001],
        ),
        (
            Instr::DsStoreB32 { vaddr: VReg(1), vdata: VReg(0), offset: 16 },
            &[0xd834_0010, 0x0000_0001],
        ),
        (
            Instr::DsSwizzleSwap { d: VReg(0), vsrc: VReg(1), swap: 1 },
            &[0xd8d4_041f, 0x0000_0001],
        ),
    ];

    let mut all = Vec::new();
    for (ins, want) in cases {
        let (words, n) = encode(ins);
        assert_eq!(&words[..n], *want, "{ins:?} encoding mismatch");
        all.push(*ins);
    }
    let bytes = assemble(&all);
    // Pad to 256-byte boundary for helper check.
    let mut padded = all;
    let mut padded_bytes = bytes;
    while padded_bytes.len() % 256 != 0 {
        padded.push(Instr::CodeEnd);
        padded_bytes.extend_from_slice(&encode(&Instr::CodeEnd).0[0].to_le_bytes());
    }
    assert_matches_llvm("encoding_cases", &padded, &padded_bytes);
}

#[test]
fn compute_pgm_rsrc_matches_llvm_fields() {
    let r = compute_pgm_rsrc(5, 1024, 2, 0b001, 0, true);
    assert_eq!(r[0], 0xe0af_0000);
    // USER_SGPR = 2 (<< 1 = 4), TGID_X_EN = 1 (<< 7 = 0x80), LDS_SIZE = 2 blocks (<< 15 = 0x10000)
    assert_eq!(r[1], 0x0001_0084);
    assert_eq!(r[2], 0);

    let r_8 = compute_pgm_rsrc(8, 0, 2, 0b111, 2, false);
    assert_eq!(r_8[0] & 0x3f, 0);
    let r_9 = compute_pgm_rsrc(9, 0, 2, 0b111, 2, false);
    assert_eq!(r_9[0] & 0x3f, 1);
    assert_eq!(r_9[1], (2 << 1) | (0b111 << 7) | (2 << 11));
}

#[test]
fn sample_kernels_compile_to_gfx1151_and_pass_llvm_oracle() {
    for (name, spv, want_bindings, want_push) in [
        ("vector_add", vector_add(), vec![0, 1, 2], 4),
        ("saxpy", saxpy(), vec![0, 1], 8),
        ("int_mix", int_mix(), vec![0, 1], 0),
        ("udiv_umod", udiv_umod(), vec![0, 1, 2], 0),
    ] {
        let k = compile_gfx1151(&spv).unwrap();
        assert_eq!(k.bindings, want_bindings, "{name}");
        assert_eq!(k.push_bytes, want_push, "{name}");
        assert!(k.wave32);
        assert_eq!(k.user_sgprs, 2);
        assert!(k.code.iter().any(|i| matches!(i, Instr::Endpgm)));
        assert_matches_llvm(name, &k.code, &k.bytes);
    }
}

#[test]
fn zebra_and_regress_kernels_compile_to_gfx1151_and_pass_llvm_oracle() {
    let cases: &[(&str, &[u8])] = &[
        ("zebra_dequant_q4k", include_bytes!("../../sex-satin/tests/zebra/dequant_q4k.spv")),
        ("zebra_rope", include_bytes!("../../sex-satin/tests/zebra/rope.spv")),
        ("zebra_rms_norm", include_bytes!("../../sex-satin/tests/zebra/rms_norm.spv")),
        ("zebra_softmax", include_bytes!("../../sex-satin/tests/zebra/softmax.spv")),
        ("zebra_matvec_q4k", include_bytes!("../../sex-satin/tests/zebra/matvec_q4k.spv")),
        ("pred_copy_in_loop", include_bytes!("../../sex-satin/tests/regress/pred_copy_in_loop.spv")),
        ("unroll_fold_fuse", include_bytes!("../../sex-satin/tests/regress/unroll_fold_fuse.spv")),
    ];
    for (name, raw) in cases {
        let spv = spirv::words_from_bytes(raw).unwrap();
        let k = compile_gfx1151(&spv).unwrap();
        assert_matches_llvm(name, &k.code, &k.bytes);
    }
    let rms = compile_gfx1151(&spirv::words_from_bytes(cases[2].1).unwrap()).unwrap();
    assert_eq!((rms.shared_bytes, rms.barriers), (1024, 1));
    assert!(rms.code.iter().any(|i| matches!(i, Instr::Barrier)));
    let mv = compile_gfx1151(&spirv::words_from_bytes(cases[4].1).unwrap()).unwrap();
    let swizzles = mv
        .code
        .iter()
        .filter(|i| matches!(i, Instr::DsSwizzleSwap { .. }))
        .count();
    assert_eq!(swizzles, 5, "32-lane subgroupAdd needs 5 ds_swizzle_b32 steps");
}

#[test]
fn gfx1151_rejects_invalid_spirv() {
    assert_eq!(compile_gfx1151(&[1, 2, 3, 4, 5]).err(), Some(spirv::Error::BadMagic));
    let mut b = spirv::Builder::new();
    b.head(spirv::op::CAPABILITY, &[1]);
    assert_eq!(compile_gfx1151(&b.finish()).err(), Some(spirv::Error::NoComputeEntry));
    let _ = gfx1151::listing(&[Instr::Endpgm]);
}
