// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! RDNA 3.5 (`gfx1151`, Wave32) ISA encoding, SPIR-V compilation, and LLVM
//! `llvm-mc --mcpu=gfx1151` disassembly oracle checks.

use sex_bobbin::gfx1151::{
    self, assemble, compute_pgm_rsrc, encode, listing, Cmp, DsAtomicOp, ExpTarget, GlobalAtomicOp,
    Instr, MemWidth, SReg, Sop1Op, Sop2Op, Src, VReg, Vop1Op, Vop2Op, WaitCnt,
};
use sex_bobbin::samples::{int_mix, saxpy, udiv_umod, vector_add};
use sex_bobbin::{compile_gfx1151, compile_gfx1151_stage, spirv, ShaderStage};

fn llvm_mc_disassemble(bytes: &[u8]) -> Option<Vec<String>> {
    use std::io::Write;
    use std::process::{Command, Stdio};
    let spawn = |bin: &str| {
        Command::new(bin)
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
    };
    let Ok(mut child) = spawn("llvm-mc").or_else(|_| spawn("/opt/homebrew/bin/llvm-mc")) else {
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

/// LLVM <23 prints `v_dot4_i32_iu8 d, s0, s1, s2 neg_lo:[1,1,0]` and omits the
/// comma after `exp <target>`, whereas LLVM 23+ prints `v_dot4_i32_i8` and
/// `exp <target>, ...` for the identical encodings.
fn normalize_llvm_alias(line: &str) -> String {
    let s = if let Some(rest) = line
        .strip_prefix("v_dot4_i32_iu8 ")
        .and_then(|s| s.strip_suffix(" neg_lo:[1,1,0]"))
    {
        format!("v_dot4_i32_i8 {rest}")
    } else {
        line.to_string()
    };
    if let Some(rest) = s.strip_prefix("exp ") {
        if let Some((target, operands)) = rest.split_once(", ") {
            if !target.contains(' ') {
                return format!("exp {target} {operands}");
            }
        }
    }
    s
}

fn assert_matches_llvm(name: &str, code: &[Instr], bytes: &[u8]) {
    assert_eq!(bytes.len() % 256, 0, "{name}: must be 256-byte aligned");
    let ours: Vec<String> = listing(code)
        .lines()
        .map(|l| normalize_llvm_alias(l.trim()))
        .filter(|l| !l.is_empty())
        .collect();
    if let Some(theirs) = llvm_mc_disassemble(bytes) {
        let theirs: Vec<String> = theirs
            .iter()
            .map(|l| normalize_llvm_alias(l.trim()))
            .collect();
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
        (
            Instr::DsSwizzleQuad { d: VReg(0), vsrc: VReg(1), quad: [1, 0, 3, 2] },
            &[0xd8d4_80b1, 0x0000_0001],
        ),
        (
            Instr::Vop1 { op: Vop1Op::FloorF32, d: VReg(0), s0: Src::V(VReg(1)) },
            &[0x7e00_4901],
        ),
        (
            Instr::VBfeI32 { d: VReg(0), s0: Src::V(VReg(1)), offset: Src::V(VReg(2)), width: Src::V(VReg(3)) },
            &[0xd611_0000, 0x040e_0501],
        ),
        (
            Instr::VBcntU32B32 { d: VReg(0), s0: Src::V(VReg(1)), s1: Src::V(VReg(2)) },
            &[0xd71e_0000, 0x0002_0501],
        ),
        (
            Instr::VCmpF32Special { ordered: false, d: SReg(0), s0: Src::V(VReg(0)), s1: Src::V(VReg(1)) },
            &[0xd418_0000, 0x0002_0300],
        ),
        (
            Instr::VCmpF32Special { ordered: true, d: SReg(0), s0: Src::V(VReg(0)), s1: Src::V(VReg(1)) },
            &[0xd417_0000, 0x0002_0300],
        ),
        (
            Instr::VDot4 { signed_a: true, signed_b: true, d: VReg(0), s0: Src::V(VReg(1)), s1: Src::V(VReg(2)), s2: Src::V(VReg(3)) },
            &[0xcc16_4000, 0x7c0e_0501],
        ),
        (
            Instr::VDot4 { signed_a: false, signed_b: false, d: VReg(0), s0: Src::V(VReg(1)), s1: Src::V(VReg(2)), s2: Src::V(VReg(3)) },
            &[0xcc17_4000, 0x1c0e_0501],
        ),
        (
            Instr::GlobalAtomic { op: GlobalAtomicOp::AddU32, d: VReg(0), vaddr: VReg(1), vdata: VReg(2), saddr: SReg(2), offset: 16 },
            &[0xdcd6_4010, 0x0002_0201],
        ),
        (
            Instr::DsAtomic { op: DsAtomicOp::AddU32, d: VReg(0), vaddr: VReg(1), vdata: VReg(2), vdata2: VReg(0), offset: 16 },
            &[0xd880_0010, 0x0000_0201],
        ),
        (
            Instr::LdsParamLoad { d: VReg(5), attr: 2, chan: 2, wait_vdst: 15 },
            &[0xce0f_0a05],
        ),
        (
            Instr::VInterpP10F32 { d: VReg(5), p: VReg(1), attr: VReg(2), j: VReg(3), wait_exp: 3 },
            &[0xcd00_0305, 0x040e_0501],
        ),
        (
            Instr::VInterpP2F32 { d: VReg(5), p: VReg(1), attr_hi: VReg(2), p10: VReg(3), wait_exp: 3 },
            &[0xcd01_0305, 0x040e_0501],
        ),
        (
            Instr::Exp { target: ExpTarget::Pos(0), chans: [VReg(0), VReg(1), VReg(2), VReg(3)], en: 0xf, done: true },
            &[0xf800_08cf, 0x0302_0100],
        ),
        (
            Instr::Exp { target: ExpTarget::Mrt(0), chans: [VReg(0), VReg(1), VReg(2), VReg(3)], en: 0xf, done: true },
            &[0xf800_080f, 0x0302_0100],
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

#[test]
fn rdna35_extended_ops_and_stages_match_llvm_oracle() {
    use spirv::{builtin, deco, op, storage, Builder, EXEC_MODEL_FRAGMENT, EXEC_MODEL_GL_COMPUTE, EXEC_MODEL_VERTEX, EXEC_MODE_LOCAL_SIZE, EXEC_MODE_ORIGIN_UPPER_LEFT};

    // Compute kernel exercising Switch, SpecConstant*, bit ops, SDiv/SMod/SRem, FMod, IsNan/IsInf, Dot4, Atomics, BDA, Images
    let mut b = Builder::new();
    b.head(op::CAPABILITY, &[1]);
    b.head(op::CAPABILITY, &[5348]);
    b.head(op::MEMORY_MODEL, &[2, 1]);
    let entry = b.id();
    let void = b.ty(op::TYPE_VOID, &[]);
    let fn_ty = b.ty(op::TYPE_FUNCTION, &[void]);
    let bool_ty = b.ty(op::TYPE_BOOL, &[]);
    let u32_ty = b.ty(op::TYPE_INT, &[32, 0]);
    let i32_ty = b.ty(op::TYPE_INT, &[32, 1]);
    let u64_ty = b.ty(op::TYPE_INT, &[64, 0]);
    let f32_ty = b.ty(op::TYPE_FLOAT, &[32]);
    let fvec4 = b.ty(op::TYPE_VECTOR, &[f32_ty, 4]);
    let uvec2 = b.ty(op::TYPE_VECTOR, &[u32_ty, 2]);
    let uvec3 = b.ty(op::TYPE_VECTOR, &[u32_ty, 3]);
    let ptr_gid = b.ty(op::TYPE_POINTER, &[storage::INPUT, uvec3]);
    let gid = b.var(ptr_gid, storage::INPUT);
    b.deco(op::DECORATE, &[gid, deco::BUILT_IN, builtin::GLOBAL_INVOCATION_ID]);
    let rta = b.ty(op::TYPE_RUNTIME_ARRAY, &[u32_ty]);
    b.deco(op::DECORATE, &[rta, deco::ARRAY_STRIDE, 4]);
    let st = b.ty(op::TYPE_STRUCT, &[rta]);
    b.deco(op::DECORATE, &[st, deco::BLOCK]);
    b.deco(op::MEMBER_DECORATE, &[st, 0, deco::OFFSET, 0]);
    let ptr_st = b.ty(op::TYPE_POINTER, &[storage::STORAGE_BUFFER, st]);
    let buf = b.var(ptr_st, storage::STORAGE_BUFFER);
    b.deco(op::DECORATE, &[buf, deco::DESCRIPTOR_SET, 0]);
    b.deco(op::DECORATE, &[buf, deco::BINDING, 0]);
    let ptr_u32 = b.ty(op::TYPE_POINTER, &[storage::STORAGE_BUFFER, u32_ty]);
    let ptr_bda = b.ty(op::TYPE_POINTER, &[storage::PHYSICAL_STORAGE_BUFFER, u32_ty]);
    let img_ty = b.ty(op::TYPE_IMAGE, &[f32_ty, 1, 0, 0, 0, 2, 4]);
    let ptr_img = b.ty(op::TYPE_POINTER, &[storage::UNIFORM_CONSTANT, img_ty]);
    let ivar = b.var(ptr_img, storage::UNIFORM_CONSTANT);
    b.deco(op::DECORATE, &[ivar, deco::DESCRIPTOR_SET, 0]);
    b.deco(op::DECORATE, &[ivar, deco::BINDING, 0]);
    let ptr_wg = b.ty(op::TYPE_POINTER, &[storage::WORKGROUP, u32_ty]);
    let wg = b.var(ptr_wg, storage::WORKGROUP);
    b.entry_point(EXEC_MODEL_GL_COMPUTE, entry, "main", &[gid, buf, ivar, wg]);
    b.execution_mode(entry, EXEC_MODE_LOCAL_SIZE, &[32, 1, 1]);
    let c0 = b.constant(u32_ty, 0);
    let c1 = b.constant(u32_ty, 1);
    let c8 = b.constant(u32_ty, 8);
    let sc = b.val(op::SPEC_CONSTANT, u32_ty, &[5]);
    let f2 = b.constant(f32_ty, 2.0f32.to_bits());
    b.code(op::FUNCTION, &[void, entry, 0, fn_ty]);
    let lbl = b.id();
    b.code(op::LABEL, &[lbl]);
    let g = b.val(op::LOAD, uvec3, &[gid]);
    let lane = b.val(op::COMPOSITE_EXTRACT, u32_ty, &[g, 0]);
    let p0 = b.val(op::ACCESS_CHAIN, ptr_u32, &[buf, c0, c0]);
    let _ga = b.val(op::ATOMIC_I_ADD, u32_ty, &[p0, c1, c0, lane]);
    let _da = b.val(op::ATOMIC_I_ADD, u32_ty, &[wg, c1, c0, lane]);
    let u64v = b.val(op::CONVERT_PTR_TO_U, u64_ty, &[p0]);
    let pbda = b.val(op::CONVERT_U_TO_PTR, ptr_bda, &[u64v]);
    let _bload = b.val(op::LOAD, u32_ty, &[pbda]);
    let bc = b.val(op::BIT_COUNT, u32_ty, &[lane]);
    let br = b.val(op::BIT_REVERSE, u32_ty, &[bc]);
    let bfe = b.val(op::BIT_FIELD_S_EXTRACT, i32_ty, &[br, c0, c8]);
    let bfi = b.val(op::BIT_FIELD_INSERT, u32_ty, &[bfe, sc, c8, c8]);
    let sd = b.val(op::S_DIV, i32_ty, &[bfi, sc]);
    let sm = b.val(op::S_MOD, i32_ty, &[sd, sc]);
    let sr = b.val(op::S_REM, i32_ty, &[sm, sc]);
    let dot = b.val(op::S_DOT, i32_ty, &[sr, c1]);
    let flt = b.val(op::CONVERT_S_TO_F, f32_ty, &[dot]);
    let fm = b.val(op::F_MOD, f32_ty, &[flt, f2]);
    let isn = b.val(op::IS_NAN, bool_ty, &[fm]);
    let isi = b.val(op::IS_INF, bool_ty, &[fm]);
    let cond = b.val(op::LOGICAL_OR, bool_ty, &[isn, isi]);
    let sel = b.val(op::SELECT, u32_ty, &[cond, c1, c0]);
    let im = b.val(op::LOAD, img_ty, &[ivar]);
    let uv = b.val(op::COMPOSITE_CONSTRUCT, uvec2, &[lane, c0]);
    let px = b.val(op::IMAGE_READ, fvec4, &[im, uv]);
    b.code(op::IMAGE_WRITE, &[im, uv, px]);
    let p1 = b.val(op::ACCESS_CHAIN, ptr_u32, &[buf, c0, c1]);
    b.code(op::STORE, &[p1, sel]);
    b.code(op::RETURN, &[]);
    b.code(op::FUNCTION_END, &[]);
    let ck = compile_gfx1151(&b.finish()).unwrap();
    assert_matches_llvm("rdna35_extended_compute", &ck.code, &ck.bytes);

    // Vertex + Fragment stages
    let mut vb = Builder::new();
    vb.head(op::CAPABILITY, &[1]);
    vb.head(op::MEMORY_MODEL, &[0, 1]);
    let ve = vb.id();
    let vv = vb.ty(op::TYPE_VOID, &[]);
    let vfn = vb.ty(op::TYPE_FUNCTION, &[vv]);
    let vu32 = vb.ty(op::TYPE_INT, &[32, 0]);
    let vf32 = vb.ty(op::TYPE_FLOAT, &[32]);
    let vv4 = vb.ty(op::TYPE_VECTOR, &[vf32, 4]);
    let vpin = vb.ty(op::TYPE_POINTER, &[storage::INPUT, vu32]);
    let vid_in = vb.var(vpin, storage::INPUT);
    vb.deco(op::DECORATE, &[vid_in, deco::BUILT_IN, builtin::VERTEX_INDEX]);
    let vpout = vb.ty(op::TYPE_POINTER, &[storage::OUTPUT, vv4]);
    let vpos = vb.var(vpout, storage::OUTPUT);
    vb.deco(op::DECORATE, &[vpos, deco::BUILT_IN, builtin::POSITION]);
    let vloc = vb.var(vpout, storage::OUTPUT);
    vb.deco(op::DECORATE, &[vloc, deco::LOCATION, 0]);
    vb.entry_point(EXEC_MODEL_VERTEX, ve, "vs_main", &[vid_in, vpos, vloc]);
    let vf1 = vb.constant(vf32, 1.0f32.to_bits());
    vb.code(op::FUNCTION, &[vv, ve, 0, vfn]);
    let vl = vb.id();
    vb.code(op::LABEL, &[vl]);
    let idv = vb.val(op::LOAD, vu32, &[vid_in]);
    let idf = vb.val(op::CONVERT_U_TO_F, vf32, &[idv]);
    let pos4 = vb.val(op::COMPOSITE_CONSTRUCT, vv4, &[idf, vf1, vf1, vf1]);
    vb.code(op::STORE, &[vpos, pos4]);
    vb.code(op::STORE, &[vloc, pos4]);
    vb.code(op::RETURN, &[]);
    vb.code(op::FUNCTION_END, &[]);
    let vk = compile_gfx1151_stage(&vb.finish(), Some(ShaderStage::Vertex)).unwrap();
    assert_matches_llvm("rdna35_vertex_stage", &vk.code, &vk.bytes);

    let mut fb = Builder::new();
    fb.head(op::CAPABILITY, &[1]);
    fb.head(op::MEMORY_MODEL, &[0, 1]);
    let fe = fb.id();
    let fv = fb.ty(op::TYPE_VOID, &[]);
    let ffn = fb.ty(op::TYPE_FUNCTION, &[fv]);
    let ff32 = fb.ty(op::TYPE_FLOAT, &[32]);
    let fbool = fb.ty(op::TYPE_BOOL, &[]);
    let fv4 = fb.ty(op::TYPE_VECTOR, &[ff32, 4]);
    let fpin = fb.ty(op::TYPE_POINTER, &[storage::INPUT, fv4]);
    let fin_col = fb.var(fpin, storage::INPUT);
    fb.deco(op::DECORATE, &[fin_col, deco::LOCATION, 0]);
    let fpout = fb.ty(op::TYPE_POINTER, &[storage::OUTPUT, fv4]);
    let fout = fb.var(fpout, storage::OUTPUT);
    fb.deco(op::DECORATE, &[fout, deco::LOCATION, 0]);
    fb.entry_point(EXEC_MODEL_FRAGMENT, fe, "fs_main", &[fin_col, fout]);
    fb.execution_mode(fe, EXEC_MODE_ORIGIN_UPPER_LEFT, &[]);
    let fthr = fb.constant(ff32, 0.1f32.to_bits());
    fb.code(op::FUNCTION, &[fv, fe, 0, ffn]);
    let fl = fb.id();
    let flk = fb.id();
    let flm = fb.id();
    fb.code(op::LABEL, &[fl]);
    let ic = fb.val(op::LOAD, fv4, &[fin_col]);
    let r = fb.val(op::COMPOSITE_EXTRACT, ff32, &[ic, 0]);
    let dy = fb.val(op::D_PDY, ff32, &[r]);
    let kcond = fb.val(op::F_ORD_LESS_THAN, fbool, &[r, fthr]);
    fb.code(op::SELECTION_MERGE, &[flm, 0]);
    fb.code(op::BRANCH_CONDITIONAL, &[kcond, flk, flm]);
    fb.code(op::LABEL, &[flk]);
    fb.code(op::DEMOTE_TO_HELPER_INVOCATION, &[]);
    fb.code(op::LABEL, &[flm]);
    let rsum = fb.val(op::F_ADD, ff32, &[r, dy]);
    let out4 = fb.val(op::COMPOSITE_CONSTRUCT, fv4, &[rsum, dy, dy, r]);
    fb.code(op::STORE, &[fout, out4]);
    fb.code(op::RETURN, &[]);
    fb.code(op::FUNCTION_END, &[]);
    let fk = compile_gfx1151_stage(&fb.finish(), Some(ShaderStage::Fragment)).unwrap();
    assert_matches_llvm("rdna35_fragment_stage", &fk.code, &fk.bytes);
}
