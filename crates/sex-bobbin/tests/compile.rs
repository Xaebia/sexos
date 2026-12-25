// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Whole compute shaders through Bobbin. Each kernel is written as SPIR-V with the
//! crate's builder (what glslang makes from the GLSL in each comment), compiled, and
//! compared with the listing we expect. When `BOBBIN_OUT` is set, the machine code and
//! the listing are written there and the CI gate disassembles them with nvdisasm.
use sex_bobbin::samples::{common, begin, end, int_mix, saxpy, udiv_umod, vector_add};
use sex_bobbin::spirv::{op, Builder, Error};
use sex_bobbin::{compile, sm86};

fn listing_body(k: &sex_bobbin::Kernel) -> String {
    // Drop the shared tail (self-branch and NOP padding).
    let n = k.code.iter().rposition(|i| matches!(i.op, sm86::Op::Exit)).unwrap() + 1;
    sm86::listing(&k.code[..n])
}

fn save(name: &str, k: &sex_bobbin::Kernel) {
    // Every kernel that reaches the oracle also has provably safe control bits.
    if let Err(e) = sex_bobbin::sched::verify(&k.code) {
        panic!("{name}: unsafe schedule: {e}");
    }
    if let Ok(dir) = std::env::var("BOBBIN_OUT") {
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(format!("{dir}/{name}.bin"), &k.bytes).unwrap();
        std::fs::write(format!("{dir}/{name}.sass"), sm86::listing(&k.code)).unwrap();
    }
}


#[test]
fn vector_add_listing() {
    let k = compile(&vector_add()).unwrap();
    assert_eq!(k.local_size, [64, 1, 1]);
    assert_eq!(k.bindings, vec![0, 1, 2]);
    assert_eq!(k.push_bytes, 4);
    assert_eq!(k.regs, 16);
    let want = "\
S2R R0, SR_TID.X
S2R R1, SR_CTAID.X
IMAD R0, R1, 0x40, R0
ISETP.GE.U32.AND P0, PT, R0, c[0x0][0x10], PT
@P0 EXIT
MOV R1, 0x4
IMAD.WIDE.U32 R2, R0, R1, c[0x0][0x100]
IMAD.WIDE.U32 R4, R0, R1, c[0x0][0x108]
IMAD.WIDE.U32 R0, R0, R1, c[0x0][0x110]
LDG.E R2, [R2]
LDG.E R3, [R4]
FADD R2, R2, R3
STG.E [R0], R2
EXIT
";
    assert_eq!(listing_body(&k), want);
    assert_eq!(k.bytes.len() % 128, 0);
    assert_eq!(k.bytes.len(), k.code.len() * 16);
    save("vector_add", &k);
}


#[test]
fn saxpy_listing() {
    let k = compile(&saxpy()).unwrap();
    assert_eq!(k.push_bytes, 8);
    let want = "\
S2R R0, SR_TID.X
S2R R1, SR_CTAID.X
IMAD R0, R1, 0x80, R0
ISETP.GE.U32.AND P0, PT, R0, c[0x0][0x10], PT
@P0 EXIT
MOV R1, 0x4
IMAD.WIDE.U32 R2, R0, R1, c[0x0][0x100]
IMAD.WIDE.U32 R0, R0, R1, c[0x0][0x108]
LDG.E R2, [R2]
LDG.E R3, [R0]
FFMA R2, R2, c[0x0][0x14], R3
STG.E [R0], R2
EXIT
";
    assert_eq!(listing_body(&k), want);
    save("saxpy", &k);
}


/// Ozaki-II residue slice: a real (not unrolled) loop over k with its convergence
/// barrier, an integer multiply-add per trip. Runs on Satin's simulated GPU too.
#[test]
fn residue_gemm_compiles_with_one_loop() {
    let k = compile(&sex_bobbin::samples::residue_gemm()).unwrap();
    let count = |f: fn(&sm86::Op) -> bool| k.code.iter().filter(|i| f(&i.op)).count();
    assert_eq!(count(|o| matches!(o, sm86::Op::Bssy { .. })), 1);
    assert_eq!(count(|o| matches!(o, sm86::Op::Bsync { .. })), 1);
    sex_bobbin::sched::verify(&k.code).unwrap();
    save("residue_gemm", &k);
}

/// The Ozaki slice on the int8 tensor cores: scheduled safely (IMMA waits 24 cycles,
/// stretched over the instructions between), and saved for the nvdisasm oracle.
#[test]
fn residue_gemm_imma_schedules_and_goes_to_the_oracle() {
    let k = sex_bobbin::imma::residue_gemm_imma(4).unwrap();
    sex_bobbin::sched::verify(&k.code).unwrap();
    assert_eq!(k.code.iter().filter(|i| matches!(i.op, sm86::Op::Imma16832 { .. })).count(), 4);
    assert!(sex_bobbin::imma::residue_gemm_imma(0).is_none());
    save("residue_gemm_imma", &k);
}

#[test]
fn int_mix_listing() {
    let k = compile(&int_mix()).unwrap();
    let want = "\
S2R R0, SR_TID.X
S2R R1, SR_CTAID.X
MOV R2, 0x4
IMAD R0, R1, 0x20, R0
IMAD.WIDE.U32 R4, R0, R2, c[0x0][0x100]
IMAD.WIDE.U32 R0, R0, R2, c[0x0][0x108]
LDG.E R2, [R4]
SHF.L.U32 R3, R2, 0x3, RZ
SHF.R.U32.HI R4, RZ, 0x1, R2
IMAD R2, R2, 0x7, RZ
LOP3.LUT R3, R3, R4, RZ, 0x3c, !PT
IADD3 R2, R2, -0x5, RZ
LOP3.LUT R3, R3, 0xff, RZ, 0xc0, !PT
LOP3.LUT R2, R3, R2, RZ, 0xfc, !PT
STG.E [R0], R2
EXIT
";
    assert_eq!(listing_body(&k), want);
    save("int_mix", &k);
}

#[test]
fn scheduling_waits_for_memory() {
    let k = compile(&vector_add()).unwrap();
    // The two loads count on different scoreboards; the FADD waits on both.
    let ldg: Vec<_> = k.code.iter().filter(|i| matches!(i.op, sm86::Op::Ldg { .. })).collect();
    assert_eq!(ldg.len(), 2);
    assert_ne!(ldg[0].ctl.wr, ldg[1].ctl.wr);
    assert!(ldg.iter().all(|i| i.ctl.wr < 4 && i.ctl.rd >= 4 && i.ctl.rd < 6));
    let fadd = k.code.iter().position(|i| matches!(i.op, sm86::Op::Fadd { .. })).unwrap();
    let both = (1 << ldg[0].ctl.wr) | (1 << ldg[1].ctl.wr);
    assert_eq!(k.code[fadd].ctl.wait & both, both);
    // Fixed-latency instructions never set a scoreboard, and most issue back to back
    // instead of stalling 15 cycles each.
    assert!(k.code.iter().filter(|i| !i.op.variable_latency()).all(|i| i.ctl.wr == 7 && i.ctl.rd == 7));
    let body = k.code.iter().rposition(|i| matches!(i.op, sm86::Op::Exit)).unwrap();
    assert!(k.code[..body].iter().all(|i| i.ctl.stall <= 13));
    sex_bobbin::sched::verify(&k.code).unwrap();
}

#[test]
fn the_schedule_checker_catches_short_stalls_and_missing_waits() {
    let k = compile(&saxpy()).unwrap();
    // Find a fixed-latency result read by the very next instruction and cut the stall.
    let mut bad = k.code.clone();
    let n = (0..bad.len() - 1)
        .find(|&n| !bad[n].op.variable_latency() && bad[n].op.writes_reg() && bad[n].ctl.stall >= 4)
        .unwrap();
    bad[n].ctl.stall = 1;
    assert!(sex_bobbin::sched::verify(&bad).is_err());
    // Drop every wait mask.
    let mut bad = k.code.clone();
    for i in bad.iter_mut() {
        i.ctl.wait = 0;
    }
    assert!(sex_bobbin::sched::verify(&bad).is_err());
}

/// The shortest wait each pair needs on Ampere (Mesa NAK sm80_instr_latencies.rs): the
/// checker takes exactly that many cycles and refuses one fewer, and the scheduler
/// gives them. FMUL then SEL is the pair an x17 run caught at 4 cycles.
#[test]
fn waits_match_the_ampere_latency_table() {
    use sm86::{Ctl, Instr, Op, Src};
    let fmul = Op::Fmul { d: 4, a: 5, b: Src::Reg(5) };
    let mov = Op::Mov { d: 4, s: Src::Imm(1) };
    let sel = Op::Sel { d: 6, a: 4, b: Src::Reg(5), p: sm86::PT, not: false };
    let ffma = Op::Ffma { d: 6, a: 5, b: Src::Reg(5), c: 4 };
    let store = Op::Stg { addr: 8, data: 4, off: 0, mem: sm86::Mem::B32 };
    let max = Op::Fmnmx { d: 4, a: 5, b: Src::Reg(5), max: true };
    let mma = Op::Imma16832 { d: 16, a: 4, b: 12, c: 20 };
    for (first, second, cycles) in [
        (fmul, ffma, 4u8), (fmul, sel, 5), (fmul, store, 5), (fmul, mma, 7),
        (max, ffma, 5), (max, sel, 5), (mov, ffma, 5), (mov, store, 5), (mov, mma, 7),
    ] {
        let code = |stall| {
            let ctl = |stall| Ctl { stall, yield_: false, wr: 7, rd: 7, wait: 0, reuse: 0 };
            [Instr { ctl: ctl(stall), ..Instr::new(first) }, Instr { ctl: ctl(2), ..Instr::new(second) }, Instr { ctl: ctl(5), ..Instr::new(Op::Exit) }]
        };
        let name = format!("{} then {}", sm86::text(&code(1)[0], 0), sm86::text(&code(1)[1], 0));
        assert_eq!(sex_bobbin::sched::verify(&code(cycles)), Ok(()), "{name}");
        assert!(sex_bobbin::sched::verify(&code(cycles - 1)).is_err(), "{name}");
        let out = sex_bobbin::sched::schedule(code(1).to_vec());
        assert_eq!(out[0].ctl.stall, cycles, "{name}");
    }
}

#[test]
fn rejects_what_bobbin_cannot_run() {
    // No compute entry point.
    let mut b = Builder::new();
    b.head(op::CAPABILITY, &[1]);
    assert_eq!(compile(&b.finish()).err(), Some(Error::NoComputeEntry));
    // Not SPIR-V.
    assert_eq!(compile(&[1, 2, 3, 4, 5]).err(), Some(Error::BadMagic));
    // A back edge without OpLoopMerge is not structured control flow.
    let mut c = common(1);
    begin(&mut c);
    let l = c.b.id();
    c.b.code(op::BRANCH, &[l]);
    c.b.code(op::LABEL, &[l]);
    c.b.code(op::BRANCH, &[l]);
    let after = c.b.id();
    c.b.code(op::LABEL, &[after]);
    assert!(matches!(compile(&end(c)), Err(Error::Shape(_))));
}

#[test]
fn subgroup_add_needs_every_lane_of_the_warp() {
    // `subgroupAdd(1.0)`: the butterfly reads all 32 lanes, so a 16-lane workgroup would
    // read lanes that do not exist. Bobbin refuses it instead of returning garbage.
    let add = |lx: u32| {
        let mut c = common(lx);
        let (uint, float) = (c.uint, c.float);
        let one = c.b.constant(float, 1.0f32.to_bits());
        let scope = c.b.constant(uint, 3);
        begin(&mut c);
        c.b.val(op::GROUP_NON_UNIFORM_F_ADD, float, &[scope, 0, one]);
        compile(&end(c))
    };
    assert!(matches!(add(16), Err(Error::Shape(_))));
    assert!(add(32).is_ok());
    assert!(add(64).is_ok());
}

#[test]
fn refuses_member_offsets_past_the_displacement() {
    use sex_bobbin::spirv::{deco, storage};
    let mut c = common(1);
    let uint = c.uint;
    let rta = c.b.ty(op::TYPE_RUNTIME_ARRAY, &[uint]);
    c.b.deco(op::DECORATE, &[rta, deco::ARRAY_STRIDE, 4]);
    let st = c.b.ty(op::TYPE_STRUCT, &[uint, rta]);
    c.b.deco(op::DECORATE, &[st, deco::BLOCK]);
    c.b.deco(op::MEMBER_DECORATE, &[st, 0, deco::OFFSET, 0]);
    c.b.deco(op::MEMBER_DECORATE, &[st, 1, deco::OFFSET, 0x100_0000]);
    let ptr = c.b.ty(op::TYPE_POINTER, &[storage::STORAGE_BUFFER, st]);
    let var = c.b.id();
    c.b.global(op::VARIABLE, &[ptr, var, storage::STORAGE_BUFFER]);
    c.b.deco(op::DECORATE, &[var, deco::BINDING, 0]);
    let k1 = c.b.constant(uint, 1);
    begin(&mut c);
    let sb = c.ptr_sb_scalar[0];
    let c0 = c.c0;
    let p = c.b.val(op::ACCESS_CHAIN, sb, &[var, k1, c0]);
    let v = c.b.val(op::LOAD, uint, &[p]);
    c.b.code(op::STORE, &[p, v]);
    assert!(matches!(compile(&end(c)), Err(Error::Shape(_))));
}

/// Zebra's Q4_K dequant kernel as glslang emits it (no optimizer): calls, local
/// variables, if/else, `uint -> float`, `unpackHalf2x16`. Results are checked on Satin's
/// simulated GPU (`sex-satin/tests/sim.rs`); here it only has to compile, and its machine
/// code goes to the nvdisasm oracle.
#[test]
fn zebra_dequant_q4k_compiles() {
    let spv = sex_bobbin::spirv::words_from_bytes(include_bytes!("../../sex-satin/tests/zebra/dequant_q4k.spv")).unwrap();
    let k = compile(&spv).unwrap();
    assert_eq!(k.local_size, [256, 1, 1]);
    assert_eq!(k.bindings, vec![0, 1]);
    assert_eq!(k.push_bytes, 4);
    save("zebra_dequant_q4k", &k);
}

/// Zebra's RoPE kernel: unsigned division, `?:` as if/else, sin and cos (MUFU).
#[test]
fn zebra_rope_compiles() {
    let spv = sex_bobbin::spirv::words_from_bytes(include_bytes!("../../sex-satin/tests/zebra/rope.spv")).unwrap();
    let k = compile(&spv).unwrap();
    assert_eq!(k.local_size, [64, 1, 1]);
    assert_eq!(k.bindings, vec![0, 1]);
    assert_eq!(k.push_bytes, 20);
    // COS, SIN, and the division's reciprocal.
    let mufu: Vec<_> = k.code.iter().filter(|i| matches!(i.op, sm86::Op::Mufu { .. })).collect();
    assert_eq!(mufu.len(), 3);
    save("zebra_rope", &k);
}

#[test]
fn division_by_a_power_of_two_is_a_shift_and_the_rest_a_reciprocal() {
    let k = compile(&udiv_umod()).unwrap();
    // Two divisions the way ptxas does them: a reciprocal estimate, the quotient from
    // its high word, two corrections each.
    let setp = k.code.iter().filter(|i| matches!(i.op, sm86::Op::Isetp { .. })).count();
    assert_eq!(setp, 2 * 2);
    assert_eq!(k.code.iter().filter(|i| matches!(i.op, sm86::Op::I2fRp { .. })).count(), 2);
    assert!(k.code.len() < 80, "{} instructions", k.code.len());
    // The division's own predicates are P4..P6; the shader's conditions keep P0..P3.
    let own = k.code.iter().filter(|i| matches!(i.op, sm86::Op::Isetp { p: 4..=6, .. })).count();
    assert_eq!(own, setp);
    save("udiv_umod", &k);
}

/// Zebra's V2 kernels (xirtus/zebra b921c906): loops, shared memory, barrier() and
/// subgroupAdd. Results are checked on Satin's simulated GPU; here they compile and go
/// to the nvdisasm oracle.
#[test]
fn zebra_v2_kernels_compile() {
    let k = |b: &[u8]| compile(&sex_bobbin::spirv::words_from_bytes(b).unwrap()).unwrap();
    let rms = k(include_bytes!("../../sex-satin/tests/zebra/rms_norm.spv"));
    let soft = k(include_bytes!("../../sex-satin/tests/zebra/softmax.spv"));
    let mv = k(include_bytes!("../../sex-satin/tests/zebra/matvec_q4k.spv"));
    for (name, kern, loops) in [("zebra_rms_norm", &rms, 3), ("zebra_softmax", &soft, 5), ("zebra_matvec_q4k", &mv, 1)] {
        let bssy = kern.code.iter().filter(|i| matches!(i.op, sm86::Op::Bssy { .. })).count();
        let bsync = kern.code.iter().filter(|i| matches!(i.op, sm86::Op::Bsync { .. })).count();
        assert_eq!((bssy, bsync), (loops, loops), "{name}: one convergence barrier per loop");
        save(name, kern);
    }
    assert_eq!((rms.shared_bytes, rms.barriers), (1024, 1));
    assert_eq!((mv.shared_bytes, mv.barriers), (0, 0));
    let shfl = mv.code.iter().filter(|i| matches!(i.op, sm86::Op::ShflBfly { .. })).count();
    assert_eq!(shfl, 5, "subgroupAdd over 32 lanes is five butterfly steps");
    // matvec's inner loop (k < 4) is unrolled: its eight x loads, x[xb .. xb + 8], are
    // two 16-byte loads from one address (xb is a multiple of 8).
    let quads: Vec<(u8, i32)> = mv.code.iter().filter_map(|i| match i.op { sm86::Op::Ldg { addr, off, mem: sm86::Mem::B128, .. } => Some((addr, off)), _ => None }).collect();
    assert_eq!(quads.len(), 2, "{quads:?}");
    assert_eq!(quads[0].0, quads[1].0, "one address");
    let mut offs: Vec<i32> = quads.iter().map(|q| q.1).collect();
    offs.sort();
    assert_eq!(offs, [0, 16]);
}

/// IMAD.WIDE with the buffer base as a constant operand, word for word as ptxas 13.5
/// emits `IMAD.WIDE.U32 R2, R3, R34, c[0x0][0x160]` (control bits aside).
#[test]
fn imad_wide_from_the_constant_bank_matches_ptxas() {
    let i = sm86::Instr::new(sm86::Op::ImadWideCb { d: 2, a: 3, b: 34, off: 0x160, signed: false });
    let ptxas: u128 = 0x000fcc00078e0022 << 64 | 0x0000580003027625;
    let mask = (1u128 << 105) - 1;
    assert_eq!(sm86::encode(&i) & mask, ptxas & mask, "{:#034x}", sm86::encode(&i));
}

/// Stage V4, the shader language: every kernel compiles to a safe schedule, uses the
/// instruction its feature needs, and goes to the nvdisasm oracle.
#[test]
fn shader_language_kernels_compile() {
    use sex_bobbin::samples as s;
    let has = |k: &sex_bobbin::Kernel, f: &dyn Fn(&sm86::Op) -> bool| k.code.iter().any(|i| f(&i.op));
    let all = [
        ("lang_logic_select", s::logic_select()),
        ("lang_int_math", s::int_math()),
        ("lang_float_math", s::float_math()),
        ("lang_control_flow", s::control_flow()),
        ("lang_vectors", s::vectors()),
        ("lang_atomics", s::atomics()),
        ("lang_narrow_ints", s::narrow_ints()),
        ("lang_subgroups", s::subgroups()),
        ("lang_local_arrays", s::local_arrays()),
        ("lang_switches", s::switches()),
        ("lang_int64", s::int64_math()),
        ("lang_descriptor_sets", s::descriptor_sets()),
        ("lang_buffer_addresses", s::buffer_addresses()),
        ("lang_vector_index", s::vector_index()),
        ("lang_function_branches", s::function_branches()),
        ("lang_buffer_vectors", s::buffer_vectors()),
        ("lang_buffer_atomics", s::buffer_atomics()),
        ("lang_pointer_steps", s::pointer_steps()),
        ("image_sample", s::image_sample()),
        ("image_separate", s::image_separate()),
        ("image_store", s::image_store()),
        ("texture_shapes", s::texture_shapes()),
        ("texture_store", s::texture_store()),
        ("texture_atomics", s::texture_atomics()),
        ("texture_gradients", s::texture_gradients()),
        ("ray_queries", s::ray_queries()),
        ("ray_picture", s::ray_picture()),
        ("ray_closest", s::ray_closest()),
        ("ray_speed", s::ray_speed()),
        ("copy_words", s::copy_words()),
        ("texture_speed", s::texture_speed()),
        ("ray_slots", s::ray_slots()),
        ("texture_formats", s::texture_formats()),
    ];
    for (name, spv) in &all {
        let k = compile(spv).unwrap_or_else(|e| panic!("{name}: {e:?}"));
        save(name, &k);
        if matches!(*name, "ray_queries" | "ray_picture" | "ray_closest" | "ray_speed") {
            let how = sex_bobbin::Options { ray_cores: true, ..Default::default() };
            let k = sex_bobbin::compile_with(spv, &how).unwrap_or_else(|e| panic!("{name} on the ray cores: {e:?}"));
            sex_bobbin::sched::verify(&k.code).unwrap_or_else(|e| panic!("{name} on the ray cores: {e}"));
            save(&format!("{name}_cores"), &k);
        }
        match *name {
            "lang_logic_select" => {
                assert!(has(&k, &|o| matches!(o, sm86::Op::Sel { .. })), "OpSelect is SEL");
                assert!(has(&k, &|o| matches!(o, sm86::Op::Plop3 { .. })), "logical ops are PLOP3");
            }
            "lang_int_math" => {
                assert!(has(&k, &|o| matches!(o, sm86::Op::Imnmx { .. })), "min/max is IMNMX");
                assert!(has(&k, &|o| matches!(o, sm86::Op::F2iS32 { .. })), "FToS is F2I.S32");
            }
            "lang_float_math" => assert!(has(&k, &|o| matches!(o, sm86::Op::Frnd { .. })), "floor/ceil is FRND"),
            "lang_function_branches" => assert!(has(&k, &|o| matches!(o, sm86::Op::Break { .. })), "a return out of a loop leaves its barrier"),
            "lang_control_flow" => assert!(k.code.iter().filter(|i| matches!(i.op, sm86::Op::Bssy { .. })).count() >= 1),
            "lang_atomics" => {
                assert!(has(&k, &|o| matches!(o, sm86::Op::Atoms { .. })), "shared atomics are ATOMS");
                assert!(has(&k, &|o| matches!(o, sm86::Op::Red { .. })), "unread global atomics are RED");
                assert!(has(&k, &|o| matches!(o, sm86::Op::AtomgCas { .. })), "compare-exchange is ATOMG.CAS");
            }
            "lang_subgroups" => {
                assert!(has(&k, &|o| matches!(o, sm86::Op::Vote { .. })), "VOTE");
                assert!(has(&k, &|o| matches!(o, sm86::Op::Shfl { mode: 1, .. })), "SHFL.UP");
                assert!(has(&k, &|o| matches!(o, sm86::Op::Popc { .. })), "POPC");
                assert!(has(&k, &|o| matches!(o, sm86::Op::Flo { sh: true, .. })), "FLO.SH");
            }
            "lang_local_arrays" => {
                assert_eq!(k.local_bytes, 4 * (8 + 12 + 5), "t, h and lut in local memory");
                assert!(has(&k, &|o| matches!(o, sm86::Op::Ldl { addr, .. } if *addr != sm86::RZ)), "dynamic LDL");
                assert!(has(&k, &|o| matches!(o, sm86::Op::Stl { addr, .. } if *addr != sm86::RZ)), "dynamic STL");
            }
            "lang_buffer_vectors" => {
                assert!(has(&k, &|o| matches!(o, sm86::Op::Ldg { mem: sm86::Mem::B128, .. })), "an aligned vec4 is one load");
            }
            "lang_buffer_addresses" => {
                assert_eq!(k.push_bytes, 16, "two addresses");
                assert!(has(&k, &|o| matches!(o, sm86::Op::Ldg { mem: sm86::Mem::B64, .. })), "a pointer loaded from memory");
                assert!(has(&k, &|o| matches!(o, sm86::Op::Ldg { off: 4, .. })), "q.v[1] as a displacement");
            }
            "lang_descriptor_sets" => {
                assert_eq!(k.sets, vec![(0, 0, 0), (1, 0, 1), (1, 2, 2), (2, 1, 3)]);
                assert_eq!(k.bindings, vec![0, 1, 2, 3]);
                assert_eq!(k.slot(2, 1), Some(3));
            }
            "lang_int64" => {
                assert!(has(&k, &|o| matches!(o, sm86::Op::ImadX { .. })), "IMAD.X carries");
                assert!(has(&k, &|o| matches!(o, sm86::Op::IsetpEx { .. })), "ISETP.EX compares");
                assert!(has(&k, &|o| matches!(o, sm86::Op::Shf64 { .. })), "64-bit funnel shifts");
                assert!(has(&k, &|o| matches!(o, sm86::Op::Ldg { mem: sm86::Mem::B64, .. })), "LDG.E.64");
            }
            "lang_narrow_ints" => {
                for m in [sm86::Mem::U8, sm86::Mem::S8, sm86::Mem::U16] {
                    assert!(has(&k, &|o| matches!(o, sm86::Op::Ldg { mem, .. } if *mem == m)), "LDG {m:?}");
                }
                assert!(has(&k, &|o| matches!(o, sm86::Op::Stg { mem: sm86::Mem::U8, .. })), "STG.U8");
            }
            _ => {}
        }
    }
}

/// Every stage-V4 encoding in each of its forms, including those the sample kernels do
/// not reach (ATOMS.CAS, LDL/STL, every float compare), word for word through nvdisasm.
#[test]
fn shader_language_encodings_reach_the_oracle() {
    use sm86::{AtomOp, Cmp, Instr, Op, Round, Src};
    let mut ops = vec![
        Op::Sel { d: 1, a: 2, b: Src::Reg(3), p: 1, not: false },
        Op::Sel { d: 1, a: 2, b: Src::Imm(7), p: 2, not: true },
        Op::Plop3 { p: 0, a: (1, false), b: (2, true), c: (sm86::PT, false), lut: 0x80 },
        Op::Plop3 { p: 3, a: (1, true), b: (sm86::PT, false), c: (sm86::PT, false), lut: 0xf0 },
        Op::Imnmx { d: 4, a: 5, b: Src::Reg(6), signed: true, max: false },
        Op::Imnmx { d: 4, a: 5, b: Src::Imm(9), signed: false, max: true },
        Op::F2iS32 { d: 7, s: 8 },
        Op::Frnd { d: 7, s: 8, mode: Round::Floor },
        Op::Frnd { d: 7, s: 8, mode: Round::Ceil },
        Op::Frnd { d: 7, s: 8, mode: Round::Trunc },
        Op::Atomg { d: 2, addr: 4, off: 8, data: 6, op: AtomOp::Add, signed: false },
        Op::Atomg { d: 2, addr: 4, off: 0, data: 6, op: AtomOp::Min, signed: true },
        Op::Atomg { d: 2, addr: 4, off: 0, data: 6, op: AtomOp::Exch, signed: false },
        Op::AtomgCas { d: 2, addr: 4, off: 0x10, cmp: 6, new: 7 },
        Op::Red { addr: 4, data: 6, off: 4, op: AtomOp::Max, signed: true },
        Op::Atoms { d: 2, addr: 3, off: 0x20, data: 6, op: AtomOp::Max, signed: false },
        Op::AtomsCas { d: 2, addr: 3, off: 0, cmp: 6, new: 7 },
        Op::Ldl { d: 9, addr: 255, off: 0x40 },
        Op::Stl { addr: 255, data: 9, off: 0x44 },
        Op::Shfl { d: 4, a: 5, lane: Src::Reg(10), mode: 0, clamp: 0x1f },
        Op::Shfl { d: 4, a: 5, lane: Src::Imm(5), mode: 0, clamp: 0x1f },
        Op::Shfl { d: 4, a: 5, lane: Src::Imm(1), mode: 1, clamp: 0 },
        Op::Shfl { d: 4, a: 5, lane: Src::Imm(2), mode: 2, clamp: 0x1f },
        Op::Shfl { d: 4, a: 5, lane: Src::Reg(10), mode: 3, clamp: 0x1f },
        Op::Vote { d: 255, p: 1, src: (0, false), mode: 1 },
        Op::Vote { d: 255, p: 0, src: (2, true), mode: 0 },
        Op::Vote { d: 7, p: sm86::PT, src: (0, true), mode: 1 },
        Op::Popc { d: 4, s: 0 },
        Op::Brev { d: 5, s: 0 },
        Op::Flo { d: 6, s: 0, sh: false },
        Op::Flo { d: 7, s: 5, sh: true },
    ];
    for cmp in [Cmp::Num, Cmp::Nan, Cmp::Ltu, Cmp::Equ, Cmp::Leu, Cmp::Gtu, Cmp::Neu, Cmp::Geu] {
        ops.push(Op::Fsetp { p: 1, a: 2, b: Src::Reg(3), cmp });
    }
    ops.push(Op::Exit);
    let code: Vec<Instr> = ops.into_iter().map(|op| Instr { ctl: sm86::Ctl { stall: 2, yield_: false, wr: 7, rd: 7, wait: 0, reuse: 0 }, ..Instr::new(op) }).collect();
    if let Ok(dir) = std::env::var("BOBBIN_OUT") {
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(format!("{dir}/lang_encodings.bin"), sm86::assemble(&code)).unwrap();
        std::fs::write(format!("{dir}/lang_encodings.sass"), sm86::listing(&code)).unwrap();
    }
}

/// Half floats: 16-bit loads/stores, HADD2/HMUL2/HFMA2 on low halves, conversions both
/// ways; scheduled safely and saved for the nvdisasm oracle.
#[test]
fn half_math_compiles_and_goes_to_the_oracle() {
    let k = compile(&sex_bobbin::samples::half_math()).unwrap();
    let count = |f: fn(&sm86::Op) -> bool| k.code.iter().filter(|i| f(&i.op)).count();
    assert_eq!(count(|o| matches!(o, sm86::Op::Ldg { mem: sm86::Mem::U16, .. })), 2);
    assert_eq!(count(|o| matches!(o, sm86::Op::Stg { mem: sm86::Mem::U16, .. })), 1);
    assert_eq!(count(|o| matches!(o, sm86::Op::Hop2 { .. })), 4);
    sex_bobbin::sched::verify(&k.code).unwrap();
    save("half_math", &k);
}

/// Register spills: in 16 registers `lang_buffer_vectors` keeps values in local
/// memory, its QMD size covers every slot, and the code goes to the nvdisasm oracle.
/// (`lang_float_math` got tight enough to fit in 16 regs by rematerializing constants.)
#[test]
fn spills_go_to_local_memory() {
    let opts = sex_bobbin::Options { max_regs: 16, ..Default::default() };
    let no_spill = sex_bobbin::compile_with(&sex_bobbin::samples::float_math(), &opts).unwrap();
    assert_eq!(no_spill.regs, 16);
    assert_eq!(no_spill.local_bytes, 0, "float_math fits in 16 regs without spilling");
    let k = sex_bobbin::compile_with(&sex_bobbin::samples::buffer_vectors(), &opts).unwrap();
    save("lang_buffer_vectors_spilled", &k);
    assert_eq!(k.regs, 16);
    let (mut ldl, mut stl, mut top) = (0, 0, 0);
    for i in &k.code {
        match i.op {
            sm86::Op::Ldl { addr, off, .. } => { ldl += 1; assert_eq!(addr, sm86::RZ); top = top.max(off + 4); }
            sm86::Op::Stl { addr, off, .. } => { stl += 1; assert_eq!(addr, sm86::RZ); top = top.max(off + 4); }
            _ => {}
        }
    }
    assert!(ldl > 0 && stl > 0, "spill code");
    assert_eq!(k.local_bytes, top as u32, "local memory covers every slot");
    // The default limit never spills these kernels.
    assert_eq!(compile(&sex_bobbin::samples::buffer_vectors()).unwrap().local_bytes, 0);
}

/// Regression gate for KM-2 register-pressure diet and Ampere's `maxR + 3 <= regs` rule
/// (prevents dead-reg reservations in `imma.rs` and scheduler/hoist bloat in `lower.rs`).
#[test]
fn register_ceilings_and_ampere_padding_hold() {
    use sex_bobbin::imma::{tile_mma, Mma};
    use sex_bobbin::samples as s;
    let check = |name: &str, k: &sex_bobbin::Kernel, max_regs: u32| {
        assert_eq!(k.regs, sex_bobbin::sched::reg_count(&k.code), "{name}: regs drifts from sched::reg_count");
        assert!(k.regs <= max_regs, "{name}: regs={} > ceiling {max_regs}", k.regs);
        let body = k.code.iter().rposition(|i| matches!(i.op, sm86::Op::Exit)).unwrap() + 1;
        let mut max_r = 0u32;
        for ins in &k.code[..body] {
            ins.op.regs(&mut |r, _, w| {
                if r != sm86::RZ {
                    max_r = max_r.max(r as u32 + w as u32 - 1);
                }
            });
        }
        assert!(max_r + 3 <= k.regs, "{name}: maxR={max_r} violates Ampere +2 padding for regs={}", k.regs);
    };
    check("imma_tile_k1", &tile_mma(Mma::S8, 1).unwrap(), 24);
    for k in [2, 4, 8, 16] {
        check("imma_tile", &tile_mma(Mma::S8, k).unwrap(), 32);
    }
    check("hmma_tile_k3", &tile_mma(Mma::F16, 3).unwrap(), 32);
    let spv = |b: &[u8]| sex_bobbin::spirv::words_from_bytes(b).unwrap();
    for (name, words, ceil) in [
        ("lang_logic_select", s::logic_select(), 16),
        ("lang_int_math", s::int_math(), 24),
        ("lang_float_math", s::float_math(), 24),
        ("lang_atomics", s::atomics(), 24),
        ("lang_narrow_ints", s::narrow_ints(), 24),
        ("lang_subgroups", s::subgroups(), 32),
        ("lang_local_arrays", s::local_arrays(), 24),
        ("lang_int64", s::int64_math(), 48),
        ("lang_vector_index", s::vector_index(), 16),
        ("lang_buffer_vectors", s::buffer_vectors(), 48),
        ("image_sample", s::image_sample(), 40),
        ("image_separate", s::image_separate(), 32),
        ("image_store", s::image_store(), 32),
        ("zebra_dequant_q4k", spv(include_bytes!("../../sex-satin/tests/zebra/dequant_q4k.spv")), 32),
        ("zebra_matvec_q4k", spv(include_bytes!("../../sex-satin/tests/zebra/matvec_q4k.spv")), 56),
        ("zebra_matvec_q6k", spv(include_bytes!("../../sex-satin/tests/zebra/matvec_q6k.spv")), 40),
        ("zebra_matvec_a4", spv(include_bytes!("../../sex-satin/tests/zebra/matvec_a4.spv")), 32),
        ("zebra_matvec_affine", spv(include_bytes!("../../sex-satin/tests/zebra/matvec_affine.spv")), 32),
        ("zebra_attention", spv(include_bytes!("../../sex-satin/tests/zebra/attention.spv")), 24),
    ] {
        let k = compile(&words).unwrap_or_else(|e| panic!("{name}: {e:?}"));
        check(name, &k, ceil);
        if name == "lang_vector_index" {
            let body = k.code.iter().rposition(|i| matches!(i.op, sm86::Op::Exit)).unwrap() + 1;
            assert!(body <= 120, "{name}: demote_pred bloat returned ({body} ops)");
        }
    }
}

/// 64-bit integer pieces: each must give ptxas 13.5's own bits (from `add.s64`,
/// `sub.s64`, `neg.s64`, `setp.*.{u64,s64}`, `shl.b64`, `shr.{u64,s64}`), control bits
/// aside, and nvdisasm's text through the oracle.
#[test]
fn int64_encodings_match_ptxas() {
    use sm86::{Cmp, Instr, Op, Src};
    let cases: Vec<(Op, u64)> = vec![
        // IADD3 R8, P3, R4, R16, RZ
        (Op::Iadd3Co { d: 8, co: 3, a: 4, b: Src::Reg(16), neg_b: false }, 0x0000001004087210),
        // IADD3 R6, P4, R4, -R16, RZ
        (Op::Iadd3Co { d: 6, co: 4, a: 4, b: Src::Reg(16), neg_b: true }, 0x8000001004067210),
        // IADD3 R32, P1, RZ, -R4, RZ
        (Op::Iadd3Co { d: 32, co: 1, a: 255, b: Src::Reg(4), neg_b: true }, 0x80000004ff207210),
        // IMAD.X R9, R5, 0x1, R17, P3
        (Op::ImadX { d: 9, a: 5, b: Src::Imm(1), c: 17, not_c: false, ci: 3 }, 0x0000000105097824),
        // IMAD.X R7, R5, 0x1, ~R17, P4
        (Op::ImadX { d: 7, a: 5, b: Src::Imm(1), c: 17, not_c: true, ci: 4 }, 0x0000000105077824),
        // IMAD.X R33, RZ, RZ, ~R5, P1
        (Op::ImadX { d: 33, a: 255, b: Src::Reg(255), c: 5, not_c: true, ci: 1 }, 0x000000ffff217224),
        // ISETP.LT.U32.AND.EX P0, PT, R5, R17, PT, P0
        (Op::IsetpEx { p: 0, a: 5, b: Src::Reg(17), cmp: Cmp::Lt, signed: false, ci: 0 }, 0x000000110500720c),
        // ISETP.GT.AND.EX P1, PT, R5, R17, PT, P1
        (Op::IsetpEx { p: 1, a: 5, b: Src::Reg(17), cmp: Cmp::Gt, signed: true, ci: 1 }, 0x000000110500720c),
        // SHF.L.U64.HI R19, R4, c[0x0][0x170], R5
        (Op::Shf64 { d: 19, lo: 4, s: Src::Cbuf { idx: 0, off: 0x170 }, hi: 5, mode: 0 }, 0x00005c0004137a19),
        // SHF.R.U64 R20, R4, c[0x0][0x170], R5
        (Op::Shf64 { d: 20, lo: 4, s: Src::Cbuf { idx: 0, off: 0x170 }, hi: 5, mode: 1 }, 0x00005c0004147a19),
        // SHF.R.S64 R28, R4, 0x7, R5
        (Op::Shf64 { d: 28, lo: 4, s: Src::Imm(7), hi: 5, mode: 2 }, 0x00000007041c7819),
        // SHF.L.U64.HI R25, R4, 0xd, R5
        (Op::Shf64 { d: 25, lo: 4, s: Src::Imm(13), hi: 5, mode: 0 }, 0x0000000d04197819),
    ];
    // The high words, control bits (41..63 of the high word) masked off.
    let hi: [u64; 12] = [
        0x0007f7e0ff, 0x0007f9e0ff, 0x0007f3e0ff, 0x00018e0611, 0x00020e0e11, 0x00008e0e05,
        0x0003f01100, 0x0003f24310, 0x0000010205, 0x0000001205, 0x0000001005, 0x0000010205,
    ];
    let mut code = Vec::new();
    for ((op, lo), h) in cases.into_iter().zip(hi) {
        let i = Instr { ctl: sm86::Ctl { stall: 2, yield_: false, wr: 7, rd: 7, wait: 0, reuse: 0 }, ..Instr::new(op) };
        let w = sm86::encode(&i);
        assert_eq!(w as u64, lo, "{}: low word", sm86::text(&i, 0));
        assert_eq!((w >> 64) as u64 & ((1u64 << 41) - 1), h, "{}: high word", sm86::text(&i, 0));
        code.push(i);
    }
    code.push(Instr { ctl: sm86::Ctl { stall: 2, yield_: false, wr: 7, rd: 7, wait: 0, reuse: 0 }, ..Instr::new(Op::Exit) });
    if let Ok(dir) = std::env::var("BOBBIN_OUT") {
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(format!("{dir}/int64_encodings.bin"), sm86::assemble(&code)).unwrap();
        std::fs::write(format!("{dir}/int64_encodings.sass"), sm86::listing(&code)).unwrap();
    }
}

/// Texture, image and fence instructions: ptxas 13.5's own bits (from `tld4`, `tex.level`,
/// `txq`, `sust.p`, `suld.p` and `fence.acq_rel`), control bits aside.
#[test]
fn image_encodings_match_ptxas() {
    use sm86::{AtomOp, Fence, Instr, Op, TexDim, TexOp};
    let tex = |d, d2, a, b, op| Op::Tex { d, d2, a, b, cb: 0x168, op, dim: TexDim::D2, offset: false };
    let shaped = |a, b, op, dim, offset| Op::Tex { d: 4, d2: 6, a, b, cb: 0x168, op, dim, offset };
    // (instruction, low word, high word without control bits)
    let cases = [
        // TEX.SCR.LL R6, R4, R4, R6, 0x0, 0x5a, 2D
        (tex(4, 6, 4, 6, TexOp::SampleLod), 0x30005a0604047b60, 0x019e0f06),
        // TLD.SCR.LZ R6, R4, R5, R4, 0x0, 0x5a, 2D
        (tex(4, 6, 5, 4, TexOp::Fetch), 0x30005a0405047b66, 0x009e0f06),
        // TLD.SCR.LL.CL R6, R4, R5, R4, 0x0, 0x5a, 2D
        (tex(4, 6, 5, 4, TexOp::FetchLod), 0x30005a0405047b66, 0x019e2f06),
        // TLD4.SCR.R / .G / .A R6, R4, R4, R5, 0x0, 0x5a, 2D
        (tex(4, 6, 4, 5, TexOp::Gather(0)), 0x30005a0504047b63, 0x001e0f06),
        (tex(4, 6, 4, 5, TexOp::Gather(1)), 0x30005a0504047b63, 0x009e0f06),
        (tex(4, 6, 4, 5, TexOp::Gather(3)), 0x30005a0504047b63, 0x019e0f06),
        // TXQ RZ, R5, R5, TEX_HEADER_DIMENSION, 0x0, 0x5a, 0x1
        (Op::Txq { d: 5, lod: 5, cb: 0x168, comp: 0 }, 0x00005a0005057b6f, 0x000001ff),
        // SUST.P.2D.RGBA.IGN [R4], R4, 0x0, 0x5e
        (Op::Sust { addr: 4, data: 4, cb: 0x178, dim: TexDim::D2 }, 0x60005e0404007b9b, 0x0010af00),
        // SULD.P.2D.RGBA.IGN R4, [R4], 0x0, 0x5e
        (Op::Suld { d: 4, addr: 4, cb: 0x178, dim: TexDim::D2 }, 0x60005e0004047b97, 0x001eaf00),
        // SUST.P of the other shapes
        (Op::Sust { addr: 4, data: 4, cb: 0x178, dim: TexDim::D1 }, 0x00005e0404007b9b, 0x0010af00),
        (Op::Sust { addr: 8, data: 4, cb: 0x178, dim: TexDim::D1Array }, 0x40005e0408007b9b, 0x0010af00),
        (Op::Sust { addr: 8, data: 4, cb: 0x178, dim: TexDim::D2Array }, 0x80005e0408007b9b, 0x0010af00),
        (Op::Sust { addr: 4, data: 4, cb: 0x178, dim: TexDim::D3 }, 0xa0005e0404007b9b, 0x0010af00),
        // SUATOM (texels as numbers, .STRONG.GPU, .IGN). ptxas has only the form without a
        // result; nvdisasm reads these as SUATOM.D.2D.ADD.STRONG.GPU.IGN R4, [R2], R0...
        (Op::Suatom { d: 4, addr: 2, data: 0, handle: 6, dim: TexDim::D2, op: AtomOp::Add, signed: false, cas: false }, 0x6000000002047394, 0x001ee006),
        (Op::Suatom { d: 4, addr: 4, data: 0, handle: 6, dim: TexDim::D3, op: AtomOp::Min, signed: true, cas: false }, 0xa000000004047394, 0x009ee206),
        (Op::Suatom { d: 4, addr: 2, data: 8, handle: 6, dim: TexDim::D1, op: AtomOp::Exch, signed: false, cas: false }, 0x0000000802047394, 0x041ee006),
        (Op::Suatom { d: 4, addr: 2, data: 8, handle: 6, dim: TexDim::D2, op: AtomOp::Exch, signed: false, cas: true }, 0x6000000802047396, 0x001ee006),
        // TEX.SCR.LL R6, R4, R4, R6 of 3D, ARRAY_1D, ARRAY_2D, CUBE; .LZ of ARRAY_CUBE
        (shaped(4, 6, TexOp::SampleLod, TexDim::D3, false), 0x50005a0604047b60, 0x019e0f06),
        (shaped(4, 6, TexOp::SampleLod, TexDim::D1Array, false), 0x90005a0604047b60, 0x019e0f06),
        (shaped(4, 6, TexOp::SampleLod, TexDim::D2Array, false), 0xb0005a0604047b60, 0x019e0f06),
        (shaped(4, 6, TexOp::SampleLod, TexDim::Cube, false), 0x70005a0604047b60, 0x019e0f06),
        (shaped(4, 6, TexOp::Sample, TexDim::CubeArray, false), 0xf0005a0604047b60, 0x009e0f06),
        // Five values: TEX.LL ARRAY_CUBE, TEX.LL.AOFFI 3D and ARRAY_2D
        (shaped(4, 8, TexOp::SampleLod, TexDim::CubeArray, false), 0xe0005a0804047b60, 0x019e0f06),
        (shaped(4, 8, TexOp::SampleLod, TexDim::D3, true), 0x40005a0804047b60, 0x019e1f06),
        (shaped(4, 8, TexOp::SampleLod, TexDim::D2Array, true), 0xa0005a0804047b60, 0x019e1f06),
        // TEX.SCR.LZ.AOFFI 2D, TEX.SCR.LL.AOFFI 2D
        (shaped(4, 6, TexOp::Sample, TexDim::D2, true), 0x30005a0604047b60, 0x009e1f06),
        (shaped(4, 6, TexOp::SampleLod, TexDim::D2, true), 0x30005a0604047b60, 0x019e1f06),
        // TLD.SCR.LZ 1D (no second operand) and 3D, TLD.SCR.LZ.CL ARRAY_1D and ARRAY_2D
        (shaped(4, sm86::RZ, TexOp::Fetch, TexDim::D1, false), 0x10005aff04047b66, 0x009e0f06),
        (shaped(4, 6, TexOp::Fetch, TexDim::D3, false), 0x50005a0604047b66, 0x009e0f06),
        (shaped(4, 5, TexOp::Fetch, TexDim::D1Array, false), 0x90005a0504047b66, 0x009e2f06),
        (shaped(4, 6, TexOp::Fetch, TexDim::D2Array, false), 0xb0005a0604047b66, 0x009e2f06),
        // TLD.SCR.LL.CL 1D and 3D
        (shaped(4, 5, TexOp::FetchLod, TexDim::D1, false), 0x10005a0504047b66, 0x019e2f06),
        (shaped(4, 6, TexOp::FetchLod, TexDim::D3, false), 0x50005a0604047b66, 0x019e2f06),
        // TLD4.SCR.G CUBE, TLD4.SCR.B.AOFFI 2D, TLD4.SCR.B ARRAY_CUBE
        (shaped(4, 6, TexOp::Gather(1), TexDim::Cube, false), 0x70005a0604047b63, 0x009e0f06),
        (shaped(4, 6, TexOp::Gather(2), TexDim::D2, true), 0x30005a0604047b63, 0x011e1f06),
        (shaped(4, 6, TexOp::Gather(2), TexDim::CubeArray, false), 0xf0005a0604047b63, 0x011e0f06),
        // TXD 2D, ARRAY_2D, ARRAY_1D
        (shaped(4, 8, TexOp::Grad, TexDim::D2, false), 0x20005a0804047b6c, 0x001e0f06),
        (shaped(4, 8, TexOp::Grad, TexDim::D2Array, false), 0xa0005a0804047b6c, 0x001e0f06),
        (shaped(4, 6, TexOp::Grad, TexDim::D1Array, false), 0x80005a0604047b6c, 0x001e0f06),
        // MEMBAR.ALL.CTA, MEMBAR.ALL.GPU
        (Op::Membar { scope: Fence::Workgroup }, 0x0000000000007992, 0x00008000),
        (Op::Membar { scope: Fence::Gpu }, 0x0000000000007992, 0x0000a000),
        (Op::Membar { scope: Fence::System }, 0x0000000000007992, 0x0000b000),
        // CCTL.IVALL
        (Op::CctlIvall, 0x00000000ff00798f, 0x02000000),
    ];
    for (op, lo, hi) in cases {
        let i = Instr::new(op);
        let w = sm86::encode(&i);
        assert_eq!(w as u64, lo, "{}: low word {:#018x}", sm86::text(&i, 0), w as u64);
        let got = (w >> 64) as u64 & ((1u64 << 41) - 1);
        assert_eq!(got, hi, "{}: high word {got:#012x}", sm86::text(&i, 0));
    }
    assert_eq!(sm86::encode(&Instr::new(Op::Errbar)) as u64, 0x79ab);
}
