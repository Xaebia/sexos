// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! M2 / L54 Zebra 8B tensor-core verification tests:
//! - SM86 `HMMA.16816.F32` & `F2FP.F16.F32.PACK_AB` encoding, disassembly, and scheduling
//! - 8B model + paged KV-cache VRAM planning within the RTX 3070 Laptop 8 GiB budget
//! - SM86 CTA tile scheduling and kernel lowering across all Zebra-8B GEMM shapes
//! - Numerical accuracy of Q8_0 / Q4_K dequant + `HMMA.16816.F32` GEMM vs f32 reference
//! - Fused SwiGLU & GQA attention score SPIR-V shaders compiled through Bobbin

use sex_bobbin::compile;
use sex_bobbin::sched;
use sex_bobbin::sm86::{self, Instr, Op};
use sex_bobbin::tensor::{
    dequant_q4k, dequant_q8_0, emit_hmma_tile_kernel, f16_to_f32, f32_to_f16, gemm_f32_ref,
    gemm_hmma_emulate, gemm_q4k_hmma_emulate, gemm_q8_0_hmma_emulate, gqa_attention_score_spv,
    hmma_16x8x16_emulate, pack_hmma_a_tile, pack_hmma_b_tile, plan_sm86_tile, q4k_scale_min,
    quantize_q4k, quantize_q8_0, swiglu_spv, unpack_hmma_d_tile, BlockQ4K, BlockQ8_0, KvQuant,
    ModelSpec, PagedKvConfig, PagedKvLayout, QuantFormat, Sm86Limits, VramPlan, Q4K_BLOCK_BYTES,
    Q8_0_BLOCK_BYTES, QK8_0, QK_K,
};

fn lcg_f32(seed: &mut u64) -> f32 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    let u = ((*seed >> 40) as u32) as f32 / ((1u32 << 24) as f32);
    u * 2.0 - 1.0
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
    }
    dot / (na.sqrt() * nb.sqrt())
}

fn rel_l2_err(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len());
    let (mut num, mut den) = (0.0f64, 0.0f64);
    for (&g, &w) in got.iter().zip(want.iter()) {
        let d = (g as f64) - (w as f64);
        num += d * d;
        den += (w as f64) * (w as f64);
    }
    (num / den).sqrt()
}

#[test]
fn sm86_hmma_and_f2fp_encoding_and_disassembly() {
    let f2fp = Instr::new(Op::F2fpF16 { d: 4, lo: 16, hi: 17 });
    let w_f2fp = sm86::encode(&f2fp);
    assert_eq!(w_f2fp as u64 & 0xfff, 0x23e);
    assert_eq!((w_f2fp >> 16) as u8, 4);
    assert_eq!((w_f2fp >> 24) as u8, 17);
    assert_eq!((w_f2fp >> 32) as u8, 16);
    assert_eq!((w_f2fp >> 72) & 1, 1);
    assert_eq!(sm86::text(&f2fp, 0), "F2FP.F16.F32.PACK_AB R4, R17, R16");

    let hmma = Instr::new(Op::Hmma16816 { d: 0, a: 4, b: 8, c: 0 });
    let w_hmma = sm86::encode(&hmma);
    assert_eq!(w_hmma as u64 & 0xfff, 0x23c);
    assert_eq!((w_hmma >> 16) as u8, 0);
    assert_eq!((w_hmma >> 24) as u8, 4);
    assert_eq!((w_hmma >> 32) as u8, 8);
    assert_eq!((w_hmma >> 64) as u8, 0);
    assert_eq!((w_hmma >> 72) as u8, 0x18); // ptxas 13.5 modifier byte
    assert_eq!(sm86::text(&hmma, 0), "HMMA.16816.F32 R0, R4, R8, R0");
}

#[test]
fn sm86_hmma_scheduling_and_hazard_verification() {
    let raw = vec![
        Instr::new(Op::Mov { d: 0, s: sm86::Src::Imm(0) }),
        Instr::new(Op::Mov { d: 1, s: sm86::Src::Imm(0) }),
        Instr::new(Op::Mov { d: 2, s: sm86::Src::Imm(0) }),
        Instr::new(Op::Mov { d: 3, s: sm86::Src::Imm(0) }),
        Instr::new(Op::F2fpF16 { d: 4, lo: 16, hi: 17 }),
        Instr::new(Op::F2fpF16 { d: 5, lo: 16, hi: 17 }),
        Instr::new(Op::F2fpF16 { d: 6, lo: 16, hi: 17 }),
        Instr::new(Op::F2fpF16 { d: 7, lo: 16, hi: 17 }),
        Instr::new(Op::F2fpF16 { d: 8, lo: 18, hi: 19 }),
        Instr::new(Op::F2fpF16 { d: 9, lo: 18, hi: 19 }),
        Instr::new(Op::Hmma16816 { d: 0, a: 4, b: 8, c: 0 }),
        Instr::new(Op::Fadd { d: 20, a: 3, b: sm86::Src::Reg(0), neg_b: false }),
        Instr::new(Op::Exit),
    ];
    let scheduled = sched::schedule(raw);
    sched::verify(&scheduled).unwrap();

    // HMMA is fixed latency (24 cycles, no scoreboard, as ptxas): the scheduler
    // stretches the stalls before the FADD that reads its result.
    let hmma_idx = scheduled.iter().position(|i| matches!(i.op, Op::Hmma16816 { .. })).unwrap();
    assert_eq!(scheduled[hmma_idx].ctl.wr, 7, "no scoreboard, as ptxas");
    // Cutting the stall on the last F2FP before HMMA must also fail sched::verify.
    let mut broken_stall = scheduled.clone();
    broken_stall[hmma_idx - 1].ctl.stall = 1;
    assert!(sched::verify(&broken_stall).is_err());
}

#[test]
fn zebra_8b_vram_budget_fits_in_rtx_3070_8gib() {
    let limits = Sm86Limits::rtx_3070_laptop();
    let model = ModelSpec::zebra_8b();

    // Llama-3 / Zebra 8B exact parameter count: 8,030,261,248.
    assert_eq!(model.total_params(), 8_030_261_248);
    assert_eq!(model.gqa_group_size(), 4);

    // Q4_K weights + 8192-token FP16 paged KV cache + 512-token prefill scratch + 512 MiB driver reserve.
    let kv_8k_fp16 = PagedKvConfig {
        block_tokens: 16,
        context_tokens: 8192,
        kv_quant: KvQuant::Fp16,
    };
    let plan_q4k = VramPlan::plan(&model, QuantFormat::Q4K, &kv_8k_fp16, 512, 512 * 1024 * 1024, &limits);
    assert!(plan_q4k.fits, "Zebra 8B Q4_K + 8K FP16 KV must fit in 8 GiB: {plan_q4k:?}");
    assert!(plan_q4k.headroom_bytes > 1024 * 1024 * 1024, "expected >1 GiB headroom");
    // GQA 4:1 makes FP16 KV 128 KiB/token (32 layers * 2 * 8 kv_heads * 128 head_dim * 2 bytes).
    assert_eq!(plan_q4k.kv_layout.bytes_per_token, 128 * 1024);
    assert_eq!(plan_q4k.kv_layout.num_blocks, 512);
    assert_eq!(plan_q4k.kv_layout.total_bytes, 1024 * 1024 * 1024);
    assert!(plan_q4k.max_context_tokens >= 16_384, "should fit >= 16K FP16 context");

    // Paged Q8_0 KV cache roughly doubles max context inside 8 GiB.
    let kv_16k_q8 = PagedKvConfig {
        block_tokens: 16,
        context_tokens: 16_384,
        kv_quant: KvQuant::Q8_0,
    };
    let plan_q4k_q8kv = VramPlan::plan(&model, QuantFormat::Q4K, &kv_16k_q8, 512, 512 * 1024 * 1024, &limits);
    assert!(plan_q4k_q8kv.fits);
    assert!(plan_q4k_q8kv.max_context_tokens >= 32_768);

    // Pure Q8_0 8B weights (~8.5 GiB) must accurately report exceeding 8 GiB VRAM.
    let plan_q8 = VramPlan::plan(&model, QuantFormat::Q8_0, &kv_8k_fp16, 512, 512 * 1024 * 1024, &limits);
    assert!(!plan_q8.fits, "8B Q8_0 weights exceed 8 GiB VRAM");
    assert!(plan_q8.headroom_bytes < 0);
    assert_eq!(plan_q8.max_context_tokens, 0);

    // Verify paged KV block offsets are strictly non-overlapping and monotonically ordered.
    let layout = PagedKvLayout::compute(&model, &kv_8k_fp16);
    let mut prev = 0u64;
    for blk in 0..4u32 {
        for layer in 0..model.n_layers {
            let k_off = layout.block_offset(&model, layer, false, blk);
            let v_off = layout.block_offset(&model, layer, true, blk);
            assert!(k_off >= prev);
            assert!(v_off > k_off);
            prev = v_off;
        }
    }
    assert!(prev < layout.total_bytes);
}

#[test]
fn sm86_tile_schedules_and_kernel_lowering_for_zebra_8b_shapes() {
    let limits = Sm86Limits::rtx_3070_laptop();
    let shapes = [
        ("q_proj_decode", 1, 4096, 4096, QuantFormat::Q4K),
        ("kv_proj_decode", 1, 1024, 4096, QuantFormat::Q4K),
        ("gate_up_decode", 16, 14_336, 4096, QuantFormat::Q4K),
        ("down_prefill", 256, 4096, 14_336, QuantFormat::Q4K),
        ("q_proj_prefill", 512, 4096, 4096, QuantFormat::Q8_0),
        ("lm_head_decode", 1, 128_256, 4096, QuantFormat::Q4K),
    ];

    for (name, m, n, k, quant) in shapes {
        let plan = plan_sm86_tile(m, n, k, quant, &limits);
        assert!(plan.smem_bytes <= limits.max_smem_per_sm, "{name}: SMEM overflow");
        assert!(plan.threads_per_cta % 32 == 0 && plan.threads_per_cta <= limits.max_threads_per_sm);
        assert!(plan.resident_warps >= 16, "{name}: low occupancy {}", plan.resident_warps);
        assert!(plan.grid[0] * plan.bn >= n);
        assert!(plan.grid[1] * plan.bm >= m);
        assert!(plan.k_tiles * plan.bk >= k);
        assert!(plan.hmma_per_warp_per_ktile >= 1);

        let kern = emit_hmma_tile_kernel(&plan);
        sched::verify(&kern.code).unwrap_or_else(|e| panic!("{name}: unsafe schedule: {e}"));
        assert_eq!(kern.regs, 24, "{name}: expected 24 regs");
        assert_eq!(kern.regs, sched::reg_count(&kern.code), "{name}: regs drifts from sched::reg_count");
        let mut max_r = 0u32;
        for ins in &kern.code {
            ins.op.regs(&mut |r, _, w| {
                if r != sm86::RZ {
                    max_r = max_r.max(r as u32 + w as u32 - 1);
                }
            });
        }
        assert!(max_r + 3 <= kern.regs, "{name}: maxR={max_r} violates Ampere +2 padding for regs={}", kern.regs);
        assert_eq!(kern.bytes.len() % 128, 0);
        assert_eq!(kern.bytes.len(), kern.code.len() * 16);
        assert!(kern.code.iter().any(|i| matches!(i.op, Op::Hmma16816 { .. })));
        assert!(kern.code.iter().any(|i| matches!(i.op, Op::F2fpF16 { .. })));
        assert!(kern.code.iter().any(|i| matches!(i.op, Op::Ldg { mem: sm86::Mem::B128, .. })));
        assert!(kern.code.iter().any(|i| matches!(i.op, Op::BarSync)));
    }
}

#[test]
fn ieee_f16_and_quant_block_roundtrip_accuracy() {
    // Exact values in f16.
    for x in [0.0f32, -0.0, 1.0, -1.0, 0.5, 2.0, -42.5, 65504.0, f32::INFINITY, f32::NEG_INFINITY] {
        let h = f32_to_f16(x);
        let r = f16_to_f32(h);
        assert_eq!(r.to_bits(), x.to_bits(), "exact f16 roundtrip failed for {x}");
    }
    assert!(f16_to_f32(f32_to_f16(f32::NAN)).is_nan());
    // Subnormal f16 roundtrip.
    let sub = f16_to_f32(0x0001);
    assert!((sub - 5.960_464_5e-8).abs() < 1e-12);
    assert_eq!(f32_to_f16(sub), 0x0001);

    // Q8_0 roundtrip & wire serialization.
    let mut seed = 0x1234_5678_9abc_def0u64;
    let mut v8 = [0.0f32; QK8_0];
    for x in v8.iter_mut() {
        *x = lcg_f32(&mut seed);
    }
    let b8 = quantize_q8_0(&v8);
    let raw8 = b8.to_bytes();
    assert_eq!(raw8.len(), Q8_0_BLOCK_BYTES);
    assert_eq!(BlockQ8_0::from_bytes(&raw8), b8);
    let d8 = dequant_q8_0(&b8);
    for (a, b) in v8.iter().zip(d8.iter()) {
        assert!((a - b).abs() < 0.01, "Q8_0 error too large: {a} vs {b}");
    }

    // Q4_K roundtrip, scale/min unpacking, & wire serialization.
    let mut v4 = [0.0f32; QK_K];
    for x in v4.iter_mut() {
        *x = lcg_f32(&mut seed);
    }
    let b4 = quantize_q4k(&v4);
    let raw4 = b4.to_bytes();
    assert_eq!(raw4.len(), Q4K_BLOCK_BYTES);
    assert_eq!(BlockQ4K::from_bytes(&raw4), b4);
    for j in 0..8 {
        let (sc, mn) = q4k_scale_min(&b4.scales, j);
        assert!(sc <= 63 && mn <= 63);
    }
    let d4 = dequant_q4k(&b4);
    let cos = cosine_sim(&v4, &d4);
    assert!(cos > 0.99, "Q4_K dequant cosine similarity {cos}");
}

#[test]
fn hmma_16x8x16_and_quantized_gemm_numerical_accuracy_vs_f32() {
    // 1. Exact check on integer-valued (FP16-exact) 16x16 * 16x8 tile.
    let mut a_tile = [0.0f32; 16 * 16];
    let mut b_tile = [0.0f32; 16 * 8];
    for r in 0..16 {
        for k in 0..16 {
            a_tile[r * 16 + k] = ((r as i32 - 7) + (k as i32 - 8)) as f32 * 0.25;
        }
    }
    for k in 0..16 {
        for c in 0..8 {
            b_tile[k * 8 + c] = ((k as i32 - 5) - (c as i32 - 3)) as f32 * 0.5;
        }
    }
    let af = pack_hmma_a_tile(&a_tile);
    let bf = pack_hmma_b_tile(&b_tile);
    let c0 = [[0.0f32; 4]; 32];
    let df = hmma_16x8x16_emulate(&af, &bf, &c0);
    let d_got = unpack_hmma_d_tile(&df);
    for r in 0..16 {
        for c in 0..8 {
            let mut want = 0.0f32;
            for k in 0..16 {
                want += a_tile[r * 16 + k] * b_tile[k * 8 + c];
            }
            assert_eq!(d_got[r * 8 + c], want, "exact HMMA mismatch at ({r},{c})");
        }
    }

    // 2. Q8_0 quantized GEMM with non-multiple edge dimensions (m=20, n=12, k=64).
    let mut seed = 0xdead_beef_cafe_0001u64;
    let (m, n, k) = (20usize, 12usize, 64usize);
    let a: Vec<f32> = (0..m * k).map(|_| lcg_f32(&mut seed)).collect();
    let b: Vec<f32> = (0..n * k).map(|_| lcg_f32(&mut seed)).collect();
    let ref_c = gemm_f32_ref(&a, &b, m, n, k);
    let fp16_c = gemm_hmma_emulate(&a, &b, m, n, k);
    assert!(rel_l2_err(&fp16_c, &ref_c) < 1e-3);

    let mut b_q8 = Vec::with_capacity(n * (k / QK8_0));
    for chunk in b.chunks_exact(QK8_0) {
        let mut arr = [0.0f32; QK8_0];
        arr.copy_from_slice(chunk);
        b_q8.push(quantize_q8_0(&arr));
    }
    let q8_c = gemm_q8_0_hmma_emulate(&a, &b_q8, m, n, k);
    assert!(cosine_sim(&q8_c, &ref_c) > 0.9999);
    assert!(rel_l2_err(&q8_c, &ref_c) < 0.01);

    // 3. Q4_K quantized GEMM (m=16, n=16, k=256) matching Zebra's super-block size.
    let (m4, n4, k4) = (16usize, 16usize, 256usize);
    let a4: Vec<f32> = (0..m4 * k4).map(|_| lcg_f32(&mut seed)).collect();
    let b4: Vec<f32> = (0..n4 * k4).map(|_| lcg_f32(&mut seed)).collect();
    let ref4 = gemm_f32_ref(&a4, &b4, m4, n4, k4);
    let mut b_q4k = Vec::with_capacity(n4 * (k4 / QK_K));
    for chunk in b4.chunks_exact(QK_K) {
        let mut arr = [0.0f32; QK_K];
        arr.copy_from_slice(chunk);
        b_q4k.push(quantize_q4k(&arr));
    }
    let q4k_c = gemm_q4k_hmma_emulate(&a4, &b_q4k, m4, n4, k4);
    assert!(cosine_sim(&q4k_c, &ref4) > 0.995, "Q4_K GEMM cosine {}", cosine_sim(&q4k_c, &ref4));
    assert!(rel_l2_err(&q4k_c, &ref4) < 0.08, "Q4_K GEMM rel_l2 {}", rel_l2_err(&q4k_c, &ref4));
}

#[test]
fn fused_swiglu_and_gqa_attention_spirv_compile_and_verify() {
    let swiglu = compile(&swiglu_spv(128)).unwrap();
    sched::verify(&swiglu.code).unwrap();
    assert_eq!(swiglu.local_size, [128, 1, 1]);
    assert_eq!(swiglu.bindings, vec![0, 1, 2]);
    assert_eq!(swiglu.push_bytes, 4);
    assert!(swiglu.code.iter().any(|i| matches!(i.op, Op::Mufu { f: sm86::Mufu::Ex2, .. })));
    assert!(swiglu.code.iter().any(|i| matches!(i.op, Op::Mufu { f: sm86::Mufu::Rcp, .. })));

    let gqa = compile(&gqa_attention_score_spv()).unwrap();
    sched::verify(&gqa.code).unwrap();
    assert_eq!(gqa.local_size, [32, 1, 1]);
    assert_eq!(gqa.bindings, vec![0, 1, 2]);
    assert_eq!(gqa.push_bytes, 8);
    let shfl_count = gqa.code.iter().filter(|i| matches!(i.op, Op::ShflBfly { .. })).count();
    assert_eq!(shfl_count, 5, "32-lane warp butterfly reduction uses 5 SHFL.BFLY steps");
    assert!(gqa.code.iter().any(|i| matches!(i.op, Op::Ffma { .. })));
}

/// IMMA.16832.S8.S8 and IDP.4A.S8.S8 against ptxas 13.5 / nvdisasm words for
/// `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` and `dp4a.s32.s32` on sm_86
/// (control bits aside), and HMMA.16816.F32 likewise.
#[test]
fn sm86_tensor_and_dot_encodings_match_ptxas() {
    let low = |op: Op| { let w = sm86::encode(&Instr::new(op)); (w as u64, ((w >> 64) as u64) & 0x1ff_ffff_ffff) };
    assert_eq!(low(Op::Hmma16816 { d: 16, a: 16, b: 20, c: 24 }), (0x000000141010723c, 0x004fe20000001818 & 0x1ff_ffff_ffff));
    assert_eq!(low(Op::Imma16832 { d: 4, a: 4, b: 22, c: 8 }), (0x0000001604047237, 0x008fe20000405c08 & 0x1ff_ffff_ffff));
    assert_eq!(low(Op::Idp4a { d: 13, a: 12, b: 13, c: 14 }), (0x0000000d0c0d7226, 0x010fca000000060e & 0x1ff_ffff_ffff));
    assert_eq!(sm86::text(&Instr::new(Op::Imma16832 { d: 4, a: 4, b: 22, c: 8 }), 0), "IMMA.16832.S8.S8 R4, R4.ROW, R22.COL, R8");
    assert_eq!(sm86::text(&Instr::new(Op::Idp4a { d: 13, a: 12, b: 13, c: 14 }), 0), "IDP.4A.S8.S8 R13, R12, R13, R14");
    // Fixed latency, no scoreboards (ptxas waits 24 cycles for HMMA/IMMA, 5 for IDP).
    for op in [Op::Hmma16816 { d: 0, a: 4, b: 8, c: 0 }, Op::Imma16832 { d: 0, a: 4, b: 8, c: 0 }, Op::Idp4a { d: 0, a: 1, b: 2, c: 3 }] {
        assert!(!op.variable_latency());
    }
    assert_eq!(sched::latency(&Op::Imma16832 { d: 0, a: 4, b: 8, c: 0 }), 24);
    assert_eq!(sched::latency(&Op::Idp4a { d: 0, a: 1, b: 2, c: 3 }), 5);
}

/// Packed and scalar half math against ptxas 13.5 (`add/mul/fma.rn.f16x2` and `.f16`).
#[test]
fn sm86_half_math_encodings_match_ptxas() {
    use sex_bobbin::sm86::{H2, H0_H0, H1_H0, H1_H1};
    let low = |op: Op| { let w = sm86::encode(&Instr::new(op)); (w as u64, ((w >> 64) as u64) & 0x1ff_ffff_ffff) };
    let m = 0x1ff_ffff_ffff;
    let p = [H1_H0; 3];
    assert_eq!(low(Op::Hop2 { d: 6, a: 0, b: 5, c: 0, op: H2::Add, sw: p }), (0x0000000500067230, 0x004fc80000000000 & m));
    assert_eq!(low(Op::Hop2 { d: 6, a: 6, b: 4, c: 6, op: H2::Mul, sw: p }), (0x0000000406067232, 0x008fc80000000000 & m));
    assert_eq!(low(Op::Hop2 { d: 6, a: 6, b: 0, c: 5, op: H2::Fma, sw: p }), (0x0000000006067231, 0x000fc80000000005 & m));
    assert_eq!(low(Op::Hop2 { d: 0, a: 6, b: 6, c: 6, op: H2::Add, sw: [H0_H0, H1_H1, 0] }), (0x3000000606007230, 0x000fc80000000800 & m));
    assert_eq!(low(Op::Hop2 { d: 4, a: 0, b: 6, c: 0, op: H2::Mul, sw: [H0_H0, H0_H0, 0] }), (0x2000000600047232, 0x000fc80000000800 & m));
    let fma = Op::Hop2 { d: 4, a: 4, b: 6, c: 0, op: H2::Fma, sw: [H0_H0, H1_H1, H0_H0] };
    assert_eq!(low(fma), (0x3000000604047231, 0x000fca0000040800 & m));
    assert_eq!(sm86::text(&Instr::new(fma), 0), "HFMA2 R4, R4.H0_H0, R6.H1_H1, R0.H0_H0");
    assert!(!fma.variable_latency());
}
