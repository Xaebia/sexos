// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Lowering & tensor-core correctness, determinism, adversarial hardening, and
//! `--release` compile-latency benchmark suite for `sex-bobbin`.

use sex_bobbin::spirv::{self, deco, op, storage, words_from_bytes, Builder, Error};
use sex_bobbin::tensor::{
    dequant_q4k, emit_hmma_tile_kernel, gqa_attention_score_spv, hmma_16x8x16_emulate,
    pack_hmma_a_tile, pack_hmma_b_tile, plan_sm86_tile, quantize_q4k, swiglu_spv,
    unpack_hmma_d_tile, ModelSpec, PagedKvConfig, PagedKvLayout, QuantFormat, Sm86Limits,
    KvQuant, QK_K,
};
use sex_bobbin::{
    compile, compile_gfx1151, compile_graphics, compile_pair, compile_with, samples, sched,
    Kernel, Options,
};
use std::hint::black_box;
use std::time::Instant;

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn kernel_digest(k: &Kernel) -> u64 {
    let mut h = fnv1a64(&k.bytes);
    for v in [
        k.regs,
        k.local_bytes,
        k.shared_bytes,
        k.barriers,
        k.push_bytes,
        k.code.len() as u32,
    ] {
        for b in v.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

fn stats_us(mut samples: Vec<f64>) -> (f64, f64, f64) {
    samples.sort_by(|a, b| a.total_cmp(b));
    let n = samples.len();
    let min = samples[0];
    let p50 = samples[n / 2];
    let p99 = samples[(n * 99) / 100];
    (min, p50, p99)
}

fn bench_us<F: FnMut()>(warmup: usize, runs: usize, mut f: F) -> (f64, f64, f64) {
    for _ in 0..warmup {
        f();
    }
    let mut times = Vec::with_capacity(runs);
    for _ in 0..runs {
        let t0 = Instant::now();
        f();
        times.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    stats_us(times)
}

fn spv_words(bytes: &[u8]) -> Vec<u32> {
    words_from_bytes(bytes).expect("SPV bytes must be 4-byte aligned")
}

/// Builds a realistic large multi-block SPIR-V compute shader with a loop, conditional
/// branches, repeated address/math expressions (CSE), dead temporaries (DCE), copy
/// chains, FMA fusion opportunities, and IADD3 chains.
fn synthetic_large_compute_spv(unroll_blocks: u32, extra_dead: u32) -> Vec<u32> {
    let mut b = Builder::new();
    let glsl = b.id();
    b.head(op::CAPABILITY, &[1]); // Shader
    b.head(op::EXT_INST_IMPORT, &{
        let mut v = vec![glsl];
        v.extend(spirv::string_words("GLSL.std.450"));
        v
    });
    b.head(op::MEMORY_MODEL, &[0, 1]); // Logical GLSL450

    let void = b.ty(op::TYPE_VOID, &[]);
    let bool_ty = b.ty(op::TYPE_BOOL, &[]);
    let uint = b.ty(op::TYPE_INT, &[32, 0]);
    let float = b.ty(op::TYPE_FLOAT, &[32]);
    let uvec3 = b.ty(op::TYPE_VECTOR, &[uint, 3]);
    let fn_void = b.ty(op::TYPE_FUNCTION, &[void]);

    let ptr_in_uvec3 = b.ty(op::TYPE_POINTER, &[storage::INPUT, uvec3]);
    let ptr_in_uint = b.ty(op::TYPE_POINTER, &[storage::INPUT, uint]);
    let gid = b.id();
    b.global(op::VARIABLE, &[ptr_in_uvec3, gid, storage::INPUT]);
    b.deco(op::DECORATE, &[gid, deco::BUILT_IN, spirv::builtin::GLOBAL_INVOCATION_ID]);

    let rta_f = b.ty(op::TYPE_RUNTIME_ARRAY, &[float]);
    b.deco(op::DECORATE, &[rta_f, deco::ARRAY_STRIDE, 4]);
    let st_buf = b.ty(op::TYPE_STRUCT, &[rta_f]);
    b.deco(op::DECORATE, &[st_buf, deco::BLOCK]);
    b.deco(op::MEMBER_DECORATE, &[st_buf, 0, deco::OFFSET, 0]);
    let ptr_sb_st = b.ty(op::TYPE_POINTER, &[storage::STORAGE_BUFFER, st_buf]);
    let ptr_sb_f = b.ty(op::TYPE_POINTER, &[storage::STORAGE_BUFFER, float]);

    let buf_a = b.id();
    b.global(op::VARIABLE, &[ptr_sb_st, buf_a, storage::STORAGE_BUFFER]);
    b.deco(op::DECORATE, &[buf_a, deco::DESCRIPTOR_SET, 0]);
    b.deco(op::DECORATE, &[buf_a, deco::BINDING, 0]);

    let buf_b = b.id();
    b.global(op::VARIABLE, &[ptr_sb_st, buf_b, storage::STORAGE_BUFFER]);
    b.deco(op::DECORATE, &[buf_b, deco::DESCRIPTOR_SET, 0]);
    b.deco(op::DECORATE, &[buf_b, deco::BINDING, 1]);

    let buf_c = b.id();
    b.global(op::VARIABLE, &[ptr_sb_st, buf_c, storage::STORAGE_BUFFER]);
    b.deco(op::DECORATE, &[buf_c, deco::DESCRIPTOR_SET, 0]);
    b.deco(op::DECORATE, &[buf_c, deco::BINDING, 2]);

    let st_pc = b.ty(op::TYPE_STRUCT, &[uint, uint]);
    b.deco(op::DECORATE, &[st_pc, deco::BLOCK]);
    b.deco(op::MEMBER_DECORATE, &[st_pc, 0, deco::OFFSET, 0]);
    b.deco(op::MEMBER_DECORATE, &[st_pc, 1, deco::OFFSET, 4]);
    let ptr_pc_st = b.ty(op::TYPE_POINTER, &[storage::PUSH_CONSTANT, st_pc]);
    let ptr_pc_u = b.ty(op::TYPE_POINTER, &[storage::PUSH_CONSTANT, uint]);
    let pc = b.id();
    b.global(op::VARIABLE, &[ptr_pc_st, pc, storage::PUSH_CONSTANT]);

    let ptr_fn_f = b.ty(op::TYPE_POINTER, &[storage::FUNCTION, float]);
    let ptr_fn_u = b.ty(op::TYPE_POINTER, &[storage::FUNCTION, uint]);

    let c0 = b.constant(uint, 0);
    let c1 = b.constant(uint, 1);
    let c4 = b.constant(uint, 4);
    let f0 = b.constant(float, 0.0f32.to_bits());
    let f_scale = b.constant(float, 0.125f32.to_bits());
    let f_bias = b.constant(float, 0.25f32.to_bits());
    let f_half = b.constant(float, 0.5f32.to_bits());

    let main = b.id();
    let mut ep = vec![spirv::EXEC_MODEL_GL_COMPUTE, main];
    ep.extend(spirv::string_words("main"));
    ep.extend([gid, buf_a, buf_b, buf_c, pc]);
    b.head(op::ENTRY_POINT, &ep);
    b.head(op::EXECUTION_MODE, &[main, spirv::EXEC_MODE_LOCAL_SIZE, 64, 1, 1]);

    b.code(op::FUNCTION, &[void, main, 0, fn_void]);
    let entry_lbl = b.id();
    b.code(op::LABEL, &[entry_lbl]);

    let acc_var = b.id();
    b.code(op::VARIABLE, &[ptr_fn_f, acc_var, storage::FUNCTION]);
    let iter_var = b.id();
    b.code(op::VARIABLE, &[ptr_fn_u, iter_var, storage::FUNCTION]);
    b.code(op::STORE, &[acc_var, f0]);
    b.code(op::STORE, &[iter_var, c0]);

    let p_gid = b.val(op::ACCESS_CHAIN, ptr_in_uint, &[gid, c0]);
    let idx = b.val(op::LOAD, uint, &[p_gid]);
    let p_n = b.val(op::ACCESS_CHAIN, ptr_pc_u, &[pc, c0]);
    let n = b.val(op::LOAD, uint, &[p_n]);
    let p_k = b.val(op::ACCESS_CHAIN, ptr_pc_u, &[pc, c1]);
    let k_lim = b.val(op::LOAD, uint, &[p_k]);

    // Dead arithmetic chains to exercise DCE/CSE/copy propagation.
    for s in 0..extra_dead {
        let ks = b.constant(uint, s + 3);
        let t1 = b.val(op::I_ADD, uint, &[idx, ks]);
        let t2 = b.val(op::I_ADD, uint, &[t1, c4]);
        let _t3 = b.val(op::I_MUL, uint, &[t2, c4]);
    }

    let loop_hdr = b.id();
    let loop_body = b.id();
    let loop_cont = b.id();
    let loop_end = b.id();
    b.code(op::BRANCH, &[loop_hdr]);

    b.code(op::LABEL, &[loop_hdr]);
    b.code(op::LOOP_MERGE, &[loop_end, loop_cont, 0]);
    let cur_k = b.val(op::LOAD, uint, &[iter_var]);
    let cond = b.val(op::U_LESS_THAN, bool_ty, &[cur_k, k_lim]);
    b.code(op::BRANCH_CONDITIONAL, &[cond, loop_body, loop_end]);

    b.code(op::LABEL, &[loop_body]);
    let mut running = b.val(op::LOAD, float, &[acc_var]);
    // Loop-invariant expressions (exercise hoisting + CSE).
    let inv_a = b.val(op::I_ADD, uint, &[n, c1]);
    let inv_b = b.val(op::I_ADD, uint, &[n, c1]);
    let inv_m = b.val(op::I_MUL, uint, &[inv_a, c4]);
    let inv_m2 = b.val(op::I_MUL, uint, &[inv_b, c4]);
    let base_off = b.val(op::I_ADD, uint, &[idx, cur_k]);
    for u in 0..unroll_blocks {
        let ku = b.constant(uint, u);
        let off1 = b.val(op::I_ADD, uint, &[base_off, ku]);
        let off2 = b.val(op::I_ADD, uint, &[off1, inv_m]);
        let off2_dup = b.val(op::I_ADD, uint, &[off1, inv_m2]);
        let pa = b.val(op::ACCESS_CHAIN, ptr_sb_f, &[buf_a, c0, off2]);
        let pb = b.val(op::ACCESS_CHAIN, ptr_sb_f, &[buf_b, c0, off2_dup]);
        let va = b.val(op::LOAD, float, &[pa]);
        let vb = b.val(op::LOAD, float, &[pb]);
        let cpy_a = b.val(op::COPY_OBJECT, float, &[va]);
        let prod1 = b.val(op::F_MUL, float, &[cpy_a, vb]);
        let scaled = b.val(op::F_MUL, float, &[prod1, f_scale]);
        let biased = b.val(op::F_ADD, float, &[scaled, f_bias]);
        let sum1 = b.val(op::F_ADD, float, &[running, biased]);
        let is_pos = b.val(op::F_ORD_GREATER_THAN, bool_ty, &[sum1, f0]);
        let then_lbl = b.id();
        let else_lbl = b.id();
        let merge_lbl = b.id();
        b.code(op::SELECTION_MERGE, &[merge_lbl, 0]);
        b.code(op::BRANCH_CONDITIONAL, &[is_pos, then_lbl, else_lbl]);
        b.code(op::LABEL, &[then_lbl]);
        let t_val = b.val(op::F_MUL, float, &[sum1, f_half]);
        let t_add = b.val(op::F_ADD, float, &[t_val, f_bias]);
        b.code(op::STORE, &[acc_var, t_add]);
        b.code(op::BRANCH, &[merge_lbl]);
        b.code(op::LABEL, &[else_lbl]);
        let e_val = b.val(op::F_SUB, float, &[sum1, f_bias]);
        b.code(op::STORE, &[acc_var, e_val]);
        b.code(op::BRANCH, &[merge_lbl]);
        b.code(op::LABEL, &[merge_lbl]);
        running = b.val(op::LOAD, float, &[acc_var]);
    }
    b.code(op::BRANCH, &[loop_cont]);

    b.code(op::LABEL, &[loop_cont]);
    let next_k = b.val(op::I_ADD, uint, &[cur_k, c1]);
    b.code(op::STORE, &[iter_var, next_k]);
    b.code(op::BRANCH, &[loop_hdr]);

    b.code(op::LABEL, &[loop_end]);
    let final_acc = b.val(op::LOAD, float, &[acc_var]);
    let oob = b.val(op::U_GREATER_THAN_EQUAL, bool_ty, &[idx, n]);
    let ret_lbl = b.id();
    let st_lbl = b.id();
    b.code(op::SELECTION_MERGE, &[st_lbl, 0]);
    b.code(op::BRANCH_CONDITIONAL, &[oob, ret_lbl, st_lbl]);
    b.code(op::LABEL, &[ret_lbl]);
    b.code(op::RETURN, &[]);
    b.code(op::LABEL, &[st_lbl]);
    let pc_out = b.val(op::ACCESS_CHAIN, ptr_sb_f, &[buf_c, c0, idx]);
    b.code(op::STORE, &[pc_out, final_acc]);
    b.code(op::RETURN, &[]);
    b.code(op::FUNCTION_END, &[]);
    b.finish()
}

macro_rules! zebra_corpus {
    () => {
        [
            ("zebra/embed_row", include_bytes!("../../sex-satin/tests/zebra/embed_row.spv").as_slice()),
            ("zebra/attention", include_bytes!("../../sex-satin/tests/zebra/attention.spv").as_slice()),
            ("zebra/matvec_q4k", include_bytes!("../../sex-satin/tests/zebra/matvec_q4k.spv").as_slice()),
            ("zebra/matvec_q6k", include_bytes!("../../sex-satin/tests/zebra/matvec_q6k.spv").as_slice()),
            ("zebra/matvec_affine", include_bytes!("../../sex-satin/tests/zebra/matvec_affine.spv").as_slice()),
            ("zebra/matvec_a4", include_bytes!("../../sex-satin/tests/zebra/matvec_a4.spv").as_slice()),
            ("zebra/dequant_q4k", include_bytes!("../../sex-satin/tests/zebra/dequant_q4k.spv").as_slice()),
            ("zebra/argmax", include_bytes!("../../sex-satin/tests/zebra/argmax.spv").as_slice()),
            ("zebra/softmax", include_bytes!("../../sex-satin/tests/zebra/softmax.spv").as_slice()),
            ("zebra/rms_norm", include_bytes!("../../sex-satin/tests/zebra/rms_norm.spv").as_slice()),
            ("zebra/rope", include_bytes!("../../sex-satin/tests/zebra/rope.spv").as_slice()),
            ("zebra/kv_store", include_bytes!("../../sex-satin/tests/zebra/kv_store.spv").as_slice()),
            ("zebra/silu_mul", include_bytes!("../../sex-satin/tests/zebra/silu_mul.spv").as_slice()),
            ("zebra/add", include_bytes!("../../sex-satin/tests/zebra/add.spv").as_slice()),
        ]
    };
}

macro_rules! shader_corpus {
    () => {
        [
            ("shader/function_branches", include_bytes!("../shaders/function_branches.spv").as_slice()),
            ("shader/math", include_bytes!("../shaders/math.spv").as_slice()),
            ("shader/matrices", include_bytes!("../shaders/matrices.spv").as_slice()),
            ("shader/ray_picture", include_bytes!("../shaders/ray_picture.spv").as_slice()),
            ("shader/ray_queries", include_bytes!("../shaders/ray_queries.spv").as_slice()),
            ("shader/requests", include_bytes!("../shaders/requests.spv").as_slice()),
            ("shader/texture_atomics", include_bytes!("../shaders/texture_atomics.spv").as_slice()),
            ("shader/texture_store", include_bytes!("../shaders/texture_store.spv").as_slice()),
            ("shader/buffer_vectors", include_bytes!("../shaders/buffer_vectors.spv").as_slice()),
            ("shader/buffer_atomics", include_bytes!("../shaders/buffer_atomics.spv").as_slice()),
        ]
    };
}

#[test]
fn zebra_and_shader_corpus_deterministic_and_verified() {
    for (name, bytes) in zebra_corpus!() {
        let words = spv_words(bytes);
        let k1 = compile(&words).unwrap_or_else(|e| panic!("{name}: {e:?}"));
        let k2 = compile(&words).unwrap_or_else(|e| panic!("{name} second compile: {e:?}"));
        sched::verify(&k1.code).unwrap_or_else(|e| panic!("{name}: unsafe schedule: {e}"));
        assert_eq!(k1.bytes, k2.bytes, "{name}: non-deterministic SM86 codegen");
        assert_eq!(k1.regs, k2.regs, "{name}: non-deterministic regs");
        assert_eq!(k1.local_bytes, k2.local_bytes, "{name}: non-deterministic local_bytes");
        assert_eq!(k1.shared_bytes, k2.shared_bytes, "{name}: non-deterministic shared_bytes");
    }
    for (name, bytes) in shader_corpus!() {
        let words = spv_words(bytes);
        let k1 = compile(&words).unwrap_or_else(|e| panic!("{name}: {e:?}"));
        let k2 = compile(&words).unwrap_or_else(|e| panic!("{name} second compile: {e:?}"));
        sched::verify(&k1.code).unwrap_or_else(|e| panic!("{name}: unsafe schedule: {e}"));
        assert_eq!(k1.bytes, k2.bytes, "{name}: non-deterministic SM86 codegen");
    }
    let vert = samples::scene_vert();
    let frag = samples::scene_frag();
    let (vk, fk) = compile_pair(&vert, &frag, &Options::default()).unwrap();
    sched::verify(&vk.code).unwrap();
    sched::verify(&fk.code).unwrap();
    let (vk2, fk2) = compile_pair(&vert, &frag, &Options::default()).unwrap();
    assert_eq!(vk.bytes, vk2.bytes);
    assert_eq!(fk.bytes, fk2.bytes);

    let tex_frag = compile_graphics(&samples::textured_frag(), &Options::default()).unwrap();
    sched::verify(&tex_frag.code).unwrap();

    // Verify RDNA 3.5 compilation remains intact on a representative Zebra kernel.
    let add_words = spv_words(include_bytes!("../../sex-satin/tests/zebra/add.spv"));
    let rk = compile_gfx1151(&add_words).expect("rdna35 compile add");
    assert!(!rk.bytes.is_empty());
}

#[test]
fn tensor_kernels_and_hmma_tile_deterministic_and_verified() {
    let swiglu = swiglu_spv(128);
    let k1 = compile(&swiglu).expect("compile swiglu");
    let k2 = compile(&swiglu).expect("compile swiglu 2");
    sched::verify(&k1.code).expect("verify swiglu");
    assert_eq!(k1.bytes, k2.bytes);

    let gqa = gqa_attention_score_spv();
    let g1 = compile(&gqa).expect("compile gqa");
    let g2 = compile(&gqa).expect("compile gqa 2");
    sched::verify(&g1.code).expect("verify gqa");
    assert_eq!(g1.bytes, g2.bytes);

    let limits = Sm86Limits::rtx_3070_laptop();
    for (m, n, k) in [(1, 4096, 4096), (16, 4096, 4096), (512, 14336, 4096)] {
        let plan = plan_sm86_tile(m, n, k, QuantFormat::Q4K, &limits);
        let tk1 = emit_hmma_tile_kernel(&plan);
        let tk2 = emit_hmma_tile_kernel(&plan);
        sched::verify(&tk1.code).expect("verify hmma tile");
        assert_eq!(tk1.bytes, tk2.bytes);
    }

    // Round-trip quantize/dequant and HMMA tile smoke check.
    let mut src = [0.0f32; QK_K];
    for (i, v) in src.iter_mut().enumerate() {
        *v = ((i as f32) - 128.0) * 0.01;
    }
    let blk = quantize_q4k(&src);
    let dq = dequant_q4k(&blk);
    assert!(dq.iter().all(|v| v.is_finite()));

    let mut a = [0.0f32; 16 * 16];
    let mut b = [0.0f32; 16 * 8];
    for i in 0..16 {
        a[i * 16 + i] = 1.0;
        if i < 8 {
            b[i * 8 + i] = (i + 1) as f32;
        }
    }
    let d = hmma_16x8x16_emulate(&pack_hmma_a_tile(&a), &pack_hmma_b_tile(&b), &[[0.0; 4]; 32]);
    let out = unpack_hmma_d_tile(&d);
    for i in 0..8 {
        assert!((out[i * 8 + i] - (i + 1) as f32).abs() < 1e-3);
    }
}

#[test]
fn synthetic_large_compute_compiles_and_verifies() {
    let spv = synthetic_large_compute_spv(16, 40);
    let k1 = compile(&spv).expect("compile synthetic large compute");
    let k2 = compile(&spv).expect("compile synthetic large compute 2");
    sched::verify(&k1.code).expect("verify synthetic large compute");
    assert_eq!(k1.bytes, k2.bytes);
    assert!(!k1.bytes.is_empty());

    let k_spill = compile_with(&spv, &Options { max_regs: 24, ..Options::default() })
        .expect("compile synthetic under tight reg limit");
    sched::verify(&k_spill.code).expect("verify synthetic tight reg limit");
    assert!(!k_spill.bytes.is_empty());
}

#[test]
fn adversarial_malformed_spirv_and_oom_bounds_never_panic() {
    // Empty and short headers.
    assert_eq!(compile(&[]).err(), Some(Error::Truncated));
    assert_eq!(compile(&[spirv::MAGIC, 0x0001_0300, 0]).err(), Some(Error::Truncated));
    // Bad magic.
    assert_eq!(compile(&[0xdead_beef, 0x0001_0300, 0, 16, 0]).err(), Some(Error::BadMagic));
    // Zero-length instruction word.
    assert_eq!(
        compile(&[spirv::MAGIC, 0x0001_0300, 0, 16, 0, op::TYPE_VOID as u32]).err(),
        Some(Error::Truncated)
    );
    // Instruction length overflowing module.
    assert_eq!(
        compile(&[spirv::MAGIC, 0x0001_0300, 0, 16, 0, (100u32 << 16) | op::TYPE_VOID as u32]).err(),
        Some(Error::Truncated)
    );

    // Huge `bound` OOM attacks: must fail fast with zero huge allocations.
    for huge_bound in [10_000_000u32, 0x4000_0000, u32::MAX] {
        let m = [spirv::MAGIC, 0x0001_0300, 0, huge_bound, 0];
        assert!(compile(&m).is_err());

        // Header with a huge bound plus truncated instructions and out-of-range IDs.
        let mut crafted = vec![spirv::MAGIC, 0x0001_0300, 0, huge_bound, 0];
        crafted.push((2u32 << 16) | op::TYPE_VOID as u32);
        crafted.push(huge_bound.wrapping_sub(1));
        crafted.push((3u32 << 16) | op::DECORATE as u32);
        crafted.push(huge_bound.wrapping_sub(2));
        crafted.push(deco::BINDING);
        assert!(compile(&crafted).is_err());
    }

    // Valid module with huge bound and sparse IDs in declarations must not OOM or panic.
    let mut sparse = vec![spirv::MAGIC, 0x0001_0300, 0, 0x7fff_0000, 0];
    let inst = |dst: &mut Vec<u32>, opc: u16, args: &[u32]| {
        dst.push((((args.len() + 1) as u32) << 16) | opc as u32);
        dst.extend_from_slice(args);
    };
    let void_id = 0x5000_0001u32;
    let fn_ty = 0x5000_0002u32;
    let main_id = 0x5000_0003u32;
    let lbl_id = 0x5000_0004u32;
    inst(&mut sparse, op::ENTRY_POINT, &[spirv::EXEC_MODEL_GL_COMPUTE, main_id, 0x006e_6961]);
    inst(&mut sparse, op::EXECUTION_MODE, &[main_id, spirv::EXEC_MODE_LOCAL_SIZE, 1, 1, 1]);
    inst(&mut sparse, op::TYPE_VOID, &[void_id]);
    inst(&mut sparse, op::TYPE_FUNCTION, &[fn_ty, void_id]);
    inst(&mut sparse, op::FUNCTION, &[void_id, main_id, 0, fn_ty]);
    inst(&mut sparse, op::LABEL, &[lbl_id]);
    inst(&mut sparse, op::RETURN, &[]);
    inst(&mut sparse, op::FUNCTION_END, &[]);
    let sk = compile(&sparse).expect("sparse high-ID valid shader should compile without OOM");
    sched::verify(&sk.code).expect("sparse shader schedule verify");

    // Truncated individual instructions.
    for opc in [
        op::ENTRY_POINT,
        op::EXECUTION_MODE,
        op::DECORATE,
        op::MEMBER_DECORATE,
        op::TYPE_INT,
        op::TYPE_FLOAT,
        op::TYPE_VECTOR,
        op::TYPE_ARRAY,
        op::TYPE_POINTER,
        op::TYPE_IMAGE,
        op::CONSTANT,
        op::CONSTANT_NULL,
        op::VARIABLE,
        op::FUNCTION,
    ] {
        let m = [spirv::MAGIC, 0x0001_0300, 0, 16, 0, (1u32 << 16) | opc as u32];
        assert!(compile(&m).is_err(), "truncated op {opc} must error");
    }

    // Dangling entry point / missing function body.
    let mut bad_ep = vec![spirv::MAGIC, 0x0001_0300, 0, 16, 0];
    inst(&mut bad_ep, op::ENTRY_POINT, &[spirv::EXEC_MODEL_GL_COMPUTE, 99, 0x006e_6961]);
    assert_eq!(compile(&bad_ep).err(), Some(Error::NoComputeEntry));

    // Extreme tensor shapes / degenerate hardware limits must never panic.
    let tiny = Sm86Limits {
        vram_bytes: 0,
        sm_count: 1,
        max_smem_per_sm: 0,
        regs_per_sm: 256,
        max_warps_per_sm: 1,
        max_threads_per_sm: 0,
        max_ctas_per_sm: 1,
    };
    let degenerate_plan = plan_sm86_tile(0, 0, 0, QuantFormat::Q4K, &tiny);
    assert!(degenerate_plan.threads_per_cta > 0);
    assert!(degenerate_plan.bm > 0 && degenerate_plan.bn > 0 && degenerate_plan.bk > 0);

    let zero_model = ModelSpec {
        n_layers: 0,
        hidden: 0,
        intermediate: 0,
        n_heads: 0,
        n_kv_heads: 0,
        head_dim: 0,
        vocab: 0,
        tied_embeddings: true,
    };
    assert_eq!(zero_model.gqa_group_size(), 0);
    let zero_kv = PagedKvLayout::compute(
        &zero_model,
        &PagedKvConfig { block_tokens: 0, context_tokens: 0, kv_quant: KvQuant::Fp16 },
    );
    assert_eq!(zero_kv.block_offset(&zero_model, 0, false, 0), 0);

    // Out-of-range ID in OpLoad / OpAccessChain must return Err, never panic.
    let mut bad_ref = vec![spirv::MAGIC, 0x0001_0300, 0, 16, 0];
    inst(&mut bad_ref, op::ENTRY_POINT, &[spirv::EXEC_MODEL_GL_COMPUTE, 3, 0x006e_6961]);
    inst(&mut bad_ref, op::EXECUTION_MODE, &[3, spirv::EXEC_MODE_LOCAL_SIZE, 1, 1, 1]);
    inst(&mut bad_ref, op::TYPE_VOID, &[1]);
    inst(&mut bad_ref, op::TYPE_FUNCTION, &[2, 1]);
    inst(&mut bad_ref, op::FUNCTION, &[1, 3, 0, 2]);
    inst(&mut bad_ref, op::LABEL, &[4]);
    inst(&mut bad_ref, op::LOAD, &[1, 5, 9999]);
    inst(&mut bad_ref, op::RETURN, &[]);
    inst(&mut bad_ref, op::FUNCTION_END, &[]);
    assert!(compile(&bad_ref).is_err());

    // Function end without matching function must return Err.
    let mut stray_end = vec![spirv::MAGIC, 0x0001_0300, 0, 16, 0];
    inst(&mut stray_end, op::FUNCTION_END, &[]);
    assert!(compile(&stray_end).is_err());

    // Graphics pair rejects compute shader.
    assert!(compile_pair(&samples::vector_add(), &samples::scene_frag(), &Options::default()).is_err());

    // Scan edge case: empty ranges.
    let (phys, high) = sex_bobbin::lower::scan(&[], &|_| 1, 16, 0).expect("empty scan");
    assert!(phys.is_empty());
    assert_eq!(high, 0);
}

#[test]
#[ignore]
fn bench_lower_and_tensor_release() {
    let dump_dir = std::env::var("BOBBIN_DIGEST_DUMP").ok();
    let mut report = String::new();

    println!("{:<30} {:>10} {:>10} {:>10}  {:>18} {:>6} {:>6} {:>5}",
        "benchmark", "min_us", "p50_us", "p99_us", "digest", "bytes", "code", "regs");

    let mut run_compile = |name: &str, words: &[u32], is_gfx: bool, runs: usize| {
        let k = if is_gfx {
            compile_graphics(words, &Options::default()).expect("gfx compile")
        } else {
            compile(words).expect("compute compile")
        };
        let dig = kernel_digest(&k);
        if dump_dir.is_some() {
            report.push_str(&format!("{name} {dig:016x} {} {} {} {} {}\n",
                k.bytes.len(), k.code.len(), k.regs, k.local_bytes, k.shared_bytes));
        }
        let (min, p50, p99) = bench_us(5, runs, || {
            let res = if is_gfx {
                compile_graphics(black_box(words), &Options::default()).unwrap()
            } else {
                compile(black_box(words)).unwrap()
            };
            black_box(res.bytes.len());
        });
        println!("{name:<30} {min:>10.2} {p50:>10.2} {p99:>10.2}  {dig:016x} {:>6} {:>6} {:>5}",
            k.bytes.len(), k.code.len(), k.regs);
    };

    for (name, bytes) in zebra_corpus!() {
        let words = spv_words(bytes);
        run_compile(name, &words, false, 30);
    }
    for (name, bytes) in shader_corpus!() {
        let words = spv_words(bytes);
        run_compile(name, &words, false, 20);
    }

    let vert = samples::scene_vert();
    run_compile("gfx/scene_vert", &vert, true, 30);
    let frag = samples::textured_frag();
    run_compile("gfx/textured_frag", &frag, true, 30);

    let swiglu = swiglu_spv(128);
    run_compile("tensor/swiglu_compile", &swiglu, false, 40);
    let gqa = gqa_attention_score_spv();
    run_compile("tensor/gqa_attn_compile", &gqa, false, 40);

    let syn16 = synthetic_large_compute_spv(16, 40);
    run_compile("synth/large_16u_40d", &syn16, false, 20);
    let syn32 = synthetic_large_compute_spv(32, 80);
    run_compile("synth/large_32u_80d", &syn32, false, 15);
    let syn64 = synthetic_large_compute_spv(64, 160);
    run_compile("synth/large_64u_160d", &syn64, false, 10);

    // Tensor tile planner + HMMA kernel emit.
    let limits = Sm86Limits::rtx_3070_laptop();
    let plan = plan_sm86_tile(512, 14336, 4096, QuantFormat::Q4K, &limits);
    let tk = emit_hmma_tile_kernel(&plan);
    let tdig = kernel_digest(&tk);
    if dump_dir.is_some() {
        report.push_str(&format!("tensor/emit_hmma_tile {tdig:016x} {} {} {} {} {}\n",
            tk.bytes.len(), tk.code.len(), tk.regs, tk.local_bytes, tk.shared_bytes));
    }
    let (min, p50, p99) = bench_us(10, 100, || {
        let p = plan_sm86_tile(black_box(512), black_box(14336), black_box(4096), QuantFormat::Q4K, &limits);
        black_box(emit_hmma_tile_kernel(&p).bytes.len());
    });
    println!("{:<30} {min:>10.2} {p50:>10.2} {p99:>10.2}  {tdig:016x} {:>6} {:>6} {:>5}",
        "tensor/emit_hmma_tile", tk.bytes.len(), tk.code.len(), tk.regs);

    // Tight register limit (exercises pressure reorder / demote_pred / spill_reg).
    let k_tight = compile_with(&syn16, &Options { max_regs: 24, ..Options::default() }).unwrap();
    let ktdig = kernel_digest(&k_tight);
    if dump_dir.is_some() {
        report.push_str(&format!("synth/large_16u_maxr24 {ktdig:016x} {} {} {} {} {}\n",
            k_tight.bytes.len(), k_tight.code.len(), k_tight.regs, k_tight.local_bytes, k_tight.shared_bytes));
    }
    let (min, p50, p99) = bench_us(2, 10, || {
        let r = compile_with(black_box(&syn16), &Options { max_regs: 24, ..Options::default() }).unwrap();
        black_box(r.bytes.len());
    });
    println!("{:<30} {min:>10.2} {p50:>10.2} {p99:>10.2}  {ktdig:016x} {:>6} {:>6} {:>5}",
        "synth/large_16u_maxr24", k_tight.bytes.len(), k_tight.code.len(), k_tight.regs);

    if let Some(dir) = dump_dir {
        std::fs::write(dir, report).expect("write digest dump");
    }
}
