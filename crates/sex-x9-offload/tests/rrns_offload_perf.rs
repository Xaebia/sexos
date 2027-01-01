// SPDX-License-Identifier: GPL-3.0-only
//! Parity tests, adversarial edge-case tests, and paired `--release` microbenchmarks
//! for `sex_x9_offload::rrns_offload`.
//!
//! Embeds verbatim `origin/master` baseline kernels (`e98c95ec3`) for exact bit-for-bit
//! parity verification and paired median-of-trials timing without brittle CI speedup asserts.

use sex_x9_offload::rrns_offload::{
    center_mod_i128, center_mod_i8, compute_col_shifts_f64_bits, compute_row_shifts_f64_bits,
    encode_f64_bits_col_scaled_shard, encode_f64_bits_row_scaled_shard, encode_i128_all,
    f64_bits_to_scaled_i128, int8_mod_gemm_shard, u256_to_f64_bits, DropReason,
    PrecisionTarget, RrnsDispatchConfig, RrnsError, RrnsOffloadPlan, RrnsShardScheduler,
    FP32_MANTISSA_BITS, FP64_MANTISSA_BITS, MAX_CHECK_MODULI, MAX_MODULI, U256,
};
use sex_x9_offload::{ComputeWorkload, LocalNodeProfile, OffloadPolicy, X9OffloadScheduler};
use std::hint::black_box;
use std::time::Instant;

// ---------------------------------------------------------------------------
// Deterministic PRNG (SplitMix64)
// ---------------------------------------------------------------------------

fn next_u64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

// ---------------------------------------------------------------------------
// Verbatim `origin/master` (e98c95ec3) Baseline Helpers
// ---------------------------------------------------------------------------

mod baseline {
    use super::*;

    #[derive(Clone, Copy)]
    struct ModU8Info {
        magic64: u64,
        magic32: u32,
        pow32: [u8; 7],
    }

    const fn build_mod_u8_table() -> [ModU8Info; 256] {
        let mut table = [ModU8Info {
            magic64: 0,
            magic32: 0,
            pow32: [0; 7],
        }; 256];
        let mut m = 2usize;
        while m < 256 {
            let m128 = m as u128;
            let magic64 = (((1u128 << 64) + m128 - 1) / m128) as u64;
            let magic32 = (((1u64 << 32) + (m as u64) - 1) / (m as u64)) as u32;
            let p32 = ((1u64 << 32) % (m as u64)) as u64;
            let mut pow32 = [0u8; 7];
            let mut cur = p32;
            let mut k = 0usize;
            while k < 7 {
                pow32[k] = cur as u8;
                cur = (cur * p32) % (m as u64);
                k += 1;
            }
            table[m] = ModU8Info {
                magic64,
                magic32,
                pow32,
            };
            m += 1;
        }
        table
    }

    const MOD_U8_TABLE: [ModU8Info; 256] = build_mod_u8_table();

    #[inline(always)]
    fn fast_rem_u56_u8(x: u64, m: u8, magic64: u64) -> u64 {
        let q = ((x as u128 * magic64 as u128) >> 64) as u64;
        x - q * (m as u64)
    }

    #[inline(always)]
    fn fast_rem_u32_precomp(x: u32, m: u32, magic32: u64) -> u32 {
        let q = ((x as u64 * magic32) >> 32) as u32;
        x - q * m
    }

    #[inline(always)]
    fn fast_rem_u128_precomp(x: u128, m64: u64, magic64: u64, p1: u64, p2: u64, p3: u64) -> u64 {
        let lo = x as u64;
        let hi = (x >> 64) as u64;
        let sum = ((lo as u32) as u64)
            + (lo >> 32) * p1
            + ((hi as u32) as u64) * p2
            + (hi >> 32) * p3;
        let q = ((sum as u128 * magic64 as u128) >> 64) as u64;
        sum - q * m64
    }

    #[inline(always)]
    fn i8_rem_euclid_ge128(val: i8, m64: u64) -> u64 {
        let v = val as i64;
        if v < 0 {
            (v + (m64 as i64)) as u64
        } else {
            v as u64
        }
    }

    #[inline(always)]
    fn i8_rem_euclid_u8(val: i8, m: u8) -> u64 {
        let v = val as i32;
        let mi = m as i32;
        if v >= 0 && v < mi {
            return v as u64;
        }
        if v < 0 && v >= -mi {
            return (v + mi) as u64;
        }
        let u = (v + 256 * mi) as u32;
        let magic32 = MOD_U8_TABLE[m as usize].magic32 as u64;
        let q = ((u as u64 * magic32) >> 32) as u32;
        (u - q * (m as u32)) as u64
    }

    #[inline(always)]
    fn center_mod_i8_precomp(val: i32, m_i64: i64, half_i64: i64, magic32_i64: i64) -> i8 {
        let v = val as i64;
        let q = (v * magic32_i64) >> 32;
        let mut r = v - q * m_i64;
        if r > half_i64 {
            r -= m_i64;
        }
        r as i8
    }

    #[inline(always)]
    fn center_mod_i128_precomp(
        val: i128,
        m64: u64,
        half: u64,
        magic64: u128,
        p1: u64,
        p2: u64,
        p3: u64,
    ) -> i8 {
        let neg = val < 0;
        let abs_v = val.unsigned_abs();
        let lo = abs_v as u64;
        let hi = (abs_v >> 64) as u64;
        let sum = ((lo as u32) as u64)
            + (lo >> 32) * p1
            + ((hi as u32) as u64) * p2
            + (hi >> 32) * p3;
        let q = ((sum as u128 * magic64) >> 64) as u64;
        let r_abs = sum - q * m64;
        let r = if neg && r_abs != 0 {
            m64 - r_abs
        } else {
            r_abs
        };
        let centered = if r > half {
            (r as i64) - (m64 as i64)
        } else {
            r as i64
        };
        centered as i8
    }

    #[inline(always)]
    fn rem_u8_3limb(x: U256, m: u8) -> u64 {
        let info = &MOD_U8_TABLE[m as usize];
        let l0 = x.limbs[0];
        let l1 = x.limbs[1];
        let l2 = x.limbs[2];
        let p = info.pow32;
        let s0 = ((l0 as u32) as u64)
            + (l0 >> 32) * (p[0] as u64)
            + ((l1 as u32) as u64) * (p[1] as u64);
        let s1 = (l1 >> 32) * (p[2] as u64)
            + ((l2 as u32) as u64) * (p[3] as u64)
            + (l2 >> 32) * (p[4] as u64);
        let sum = s0 + s1;
        let q = ((sum as u128 * info.magic64 as u128) >> 64) as u64;
        sum - q * (m as u64)
    }

    #[inline(always)]
    fn add_mul_u64_3limb(x: U256, rhs: U256, v: u64) -> U256 {
        let v128 = v as u128;
        let p0 = (x.limbs[0] as u128) + (rhs.limbs[0] as u128) * v128;
        let p1 = (x.limbs[1] as u128) + (rhs.limbs[1] as u128) * v128 + (p0 >> 64);
        let p2 = (x.limbs[2] as u128) + (rhs.limbs[2] as u128) * v128 + (p1 >> 64);
        U256 {
            limbs: [p0 as u64, p1 as u64, p2 as u64, (p2 >> 64) as u64],
        }
    }

    fn mod_inverse_u64(a: u64, m: u64) -> u64 {
        let m32 = m as i32;
        let mut t: i32 = 0;
        let mut new_t: i32 = 1;
        let mut r: i32 = m32;
        let mut new_r: i32 = (a % m) as i32;
        while new_r != 0 {
            let q = r / new_r;
            let tmp_t = t - q * new_t;
            t = new_t;
            new_t = tmp_t;
            let tmp_r = r - q * new_r;
            r = new_r;
            new_r = tmp_r;
        }
        assert_eq!(r, 1);
        if t < 0 {
            t += m32;
        }
        t as u64
    }

    // Verbatim baseline `gemm_dot_4x4`, `gemm_dot_2x4`, `gemm_dot_1x4`, `int8_mod_gemm_shard`
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn gemm_dot_4x4(
        a0: &[i8],
        a1: &[i8],
        a2: &[i8],
        a3: &[i8],
        b0: &[i8],
        b1: &[i8],
        b2: &[i8],
        b3: &[i8],
        c0: &mut [i32],
        c1: &mut [i32],
        c2: &mut [i32],
        c3: &mut [i32],
    ) {
        let len = a0.len();
        let a0 = &a0[..len];
        let a1 = &a1[..len];
        let a2 = &a2[..len];
        let a3 = &a3[..len];
        let b0 = &b0[..len];
        let b1 = &b1[..len];
        let b2 = &b2[..len];
        let b3 = &b3[..len];
        let (mut c00, mut c01, mut c02, mut c03) = (0i32, 0i32, 0i32, 0i32);
        let (mut c10, mut c11, mut c12, mut c13) = (0i32, 0i32, 0i32, 0i32);
        let (mut c20, mut c21, mut c22, mut c23) = (0i32, 0i32, 0i32, 0i32);
        let (mut c30, mut c31, mut c32, mut c33) = (0i32, 0i32, 0i32, 0i32);
        for t in 0..len {
            let x0 = a0[t] as i32;
            let x1 = a1[t] as i32;
            let x2 = a2[t] as i32;
            let x3 = a3[t] as i32;
            let y0 = b0[t] as i32;
            let y1 = b1[t] as i32;
            let y2 = b2[t] as i32;
            let y3 = b3[t] as i32;
            c00 = c00.wrapping_add(x0.wrapping_mul(y0));
            c01 = c01.wrapping_add(x0.wrapping_mul(y1));
            c02 = c02.wrapping_add(x0.wrapping_mul(y2));
            c03 = c03.wrapping_add(x0.wrapping_mul(y3));
            c10 = c10.wrapping_add(x1.wrapping_mul(y0));
            c11 = c11.wrapping_add(x1.wrapping_mul(y1));
            c12 = c12.wrapping_add(x1.wrapping_mul(y2));
            c13 = c13.wrapping_add(x1.wrapping_mul(y3));
            c20 = c20.wrapping_add(x2.wrapping_mul(y0));
            c21 = c21.wrapping_add(x2.wrapping_mul(y1));
            c22 = c22.wrapping_add(x2.wrapping_mul(y2));
            c23 = c23.wrapping_add(x2.wrapping_mul(y3));
            c30 = c30.wrapping_add(x3.wrapping_mul(y0));
            c31 = c31.wrapping_add(x3.wrapping_mul(y1));
            c32 = c32.wrapping_add(x3.wrapping_mul(y2));
            c33 = c33.wrapping_add(x3.wrapping_mul(y3));
        }
        c0[0] = c0[0].wrapping_add(c00);
        c0[1] = c0[1].wrapping_add(c01);
        c0[2] = c0[2].wrapping_add(c02);
        c0[3] = c0[3].wrapping_add(c03);
        c1[0] = c1[0].wrapping_add(c10);
        c1[1] = c1[1].wrapping_add(c11);
        c1[2] = c1[2].wrapping_add(c12);
        c1[3] = c1[3].wrapping_add(c13);
        c2[0] = c2[0].wrapping_add(c20);
        c2[1] = c2[1].wrapping_add(c21);
        c2[2] = c2[2].wrapping_add(c22);
        c2[3] = c2[3].wrapping_add(c23);
        c3[0] = c3[0].wrapping_add(c30);
        c3[1] = c3[1].wrapping_add(c31);
        c3[2] = c3[2].wrapping_add(c32);
        c3[3] = c3[3].wrapping_add(c33);
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn gemm_dot_2x4(
        a0: &[i8],
        a1: &[i8],
        b0: &[i8],
        b1: &[i8],
        b2: &[i8],
        b3: &[i8],
        c0: &mut [i32],
        c1: &mut [i32],
    ) {
        let len = a0.len();
        let a0 = &a0[..len];
        let a1 = &a1[..len];
        let b0 = &b0[..len];
        let b1 = &b1[..len];
        let b2 = &b2[..len];
        let b3 = &b3[..len];
        let (mut c00, mut c01, mut c02, mut c03) = (0i32, 0i32, 0i32, 0i32);
        let (mut c10, mut c11, mut c12, mut c13) = (0i32, 0i32, 0i32, 0i32);
        for t in 0..len {
            let x0 = a0[t] as i32;
            let x1 = a1[t] as i32;
            let y0 = b0[t] as i32;
            let y1 = b1[t] as i32;
            let y2 = b2[t] as i32;
            let y3 = b3[t] as i32;
            c00 = c00.wrapping_add(x0.wrapping_mul(y0));
            c01 = c01.wrapping_add(x0.wrapping_mul(y1));
            c02 = c02.wrapping_add(x0.wrapping_mul(y2));
            c03 = c03.wrapping_add(x0.wrapping_mul(y3));
            c10 = c10.wrapping_add(x1.wrapping_mul(y0));
            c11 = c11.wrapping_add(x1.wrapping_mul(y1));
            c12 = c12.wrapping_add(x1.wrapping_mul(y2));
            c13 = c13.wrapping_add(x1.wrapping_mul(y3));
        }
        c0[0] = c0[0].wrapping_add(c00);
        c0[1] = c0[1].wrapping_add(c01);
        c0[2] = c0[2].wrapping_add(c02);
        c0[3] = c0[3].wrapping_add(c03);
        c1[0] = c1[0].wrapping_add(c10);
        c1[1] = c1[1].wrapping_add(c11);
        c1[2] = c1[2].wrapping_add(c12);
        c1[3] = c1[3].wrapping_add(c13);
    }

    #[inline(always)]
    fn gemm_dot_1x4(a0: &[i8], b0: &[i8], b1: &[i8], b2: &[i8], b3: &[i8], c0: &mut [i32]) {
        let len = a0.len();
        let (mut c00, mut c01, mut c02, mut c03) = (0i32, 0i32, 0i32, 0i32);
        for t in 0..len {
            let x0 = a0[t] as i32;
            c00 = c00.wrapping_add(x0.wrapping_mul(b0[t] as i32));
            c01 = c01.wrapping_add(x0.wrapping_mul(b1[t] as i32));
            c02 = c02.wrapping_add(x0.wrapping_mul(b2[t] as i32));
            c03 = c03.wrapping_add(x0.wrapping_mul(b3[t] as i32));
        }
        c0[0] = c0[0].wrapping_add(c00);
        c0[1] = c0[1].wrapping_add(c01);
        c0[2] = c0[2].wrapping_add(c02);
        c0[3] = c0[3].wrapping_add(c03);
    }

    pub fn int8_mod_gemm_shard(
        modulus: u8,
        m: usize,
        n: usize,
        k: usize,
        a_shard: &[i8],
        b_shard: &[i8],
        c_out: &mut [i8],
    ) {
        let m_i64 = modulus as i64;
        let half_i64 = (modulus >> 1) as i64;
        let magic32_i64 = MOD_U8_TABLE[modulus as usize].magic32 as i64;
        const MC: usize = 64;
        const NC: usize = 16;
        const KC: usize = 256;
        let mut c_acc = [[0i32; NC]; MC];
        let mut b_pack = [[0i8; KC]; NC];
        let mut i0 = 0usize;
        while i0 < m {
            let mc = (m - i0).min(MC);
            let mut j0 = 0usize;
            while j0 < n {
                let nc = (n - j0).min(NC);
                let nc_pad = (nc + 3) & !3;
                for row in &mut c_acc[..mc] {
                    row[..nc_pad].fill(0);
                }
                let mut k0 = 0usize;
                while k0 < k {
                    let kc = (k - k0).min(KC);
                    if nc == NC {
                        for t in 0..kc {
                            let b_src = &b_shard[(k0 + t) * n + j0..(k0 + t) * n + j0 + NC];
                            for jj in 0..NC {
                                b_pack[jj][t] = b_src[jj];
                            }
                        }
                    } else {
                        for t in 0..kc {
                            let b_src = &b_shard[(k0 + t) * n + j0..(k0 + t) * n + j0 + nc];
                            for jj in 0..nc {
                                b_pack[jj][t] = b_src[jj];
                            }
                        }
                        for b_col in &mut b_pack[nc..nc_pad] {
                            b_col[..kc].fill(0);
                        }
                    }
                    let mut ii = 0usize;
                    while ii + 4 <= mc {
                        let a0 = &a_shard[(i0 + ii) * k + k0..(i0 + ii) * k + k0 + kc];
                        let a1 = &a_shard[(i0 + ii + 1) * k + k0..(i0 + ii + 1) * k + k0 + kc];
                        let a2 = &a_shard[(i0 + ii + 2) * k + k0..(i0 + ii + 2) * k + k0 + kc];
                        let a3 = &a_shard[(i0 + ii + 3) * k + k0..(i0 + ii + 3) * k + k0 + kc];
                        let (r0, rest) = c_acc[ii..ii + 4].split_at_mut(1);
                        let (r1, rest) = rest.split_at_mut(1);
                        let (r2, r3) = rest.split_at_mut(1);
                        let mut jj = 0usize;
                        while jj < nc_pad {
                            gemm_dot_4x4(
                                a0,
                                a1,
                                a2,
                                a3,
                                &b_pack[jj][..kc],
                                &b_pack[jj + 1][..kc],
                                &b_pack[jj + 2][..kc],
                                &b_pack[jj + 3][..kc],
                                &mut r0[0][jj..jj + 4],
                                &mut r1[0][jj..jj + 4],
                                &mut r2[0][jj..jj + 4],
                                &mut r3[0][jj..jj + 4],
                            );
                            jj += 4;
                        }
                        ii += 4;
                    }
                    while ii + 2 <= mc {
                        let a0 = &a_shard[(i0 + ii) * k + k0..(i0 + ii) * k + k0 + kc];
                        let a1 = &a_shard[(i0 + ii + 1) * k + k0..(i0 + ii + 1) * k + k0 + kc];
                        let (r0, r1) = c_acc[ii..ii + 2].split_at_mut(1);
                        let mut jj = 0usize;
                        while jj < nc_pad {
                            gemm_dot_2x4(
                                a0,
                                a1,
                                &b_pack[jj][..kc],
                                &b_pack[jj + 1][..kc],
                                &b_pack[jj + 2][..kc],
                                &b_pack[jj + 3][..kc],
                                &mut r0[0][jj..jj + 4],
                                &mut r1[0][jj..jj + 4],
                            );
                            jj += 4;
                        }
                        ii += 2;
                    }
                    if ii < mc {
                        let a0 = &a_shard[(i0 + ii) * k + k0..(i0 + ii) * k + k0 + kc];
                        let mut jj = 0usize;
                        while jj < nc_pad {
                            gemm_dot_1x4(
                                a0,
                                &b_pack[jj][..kc],
                                &b_pack[jj + 1][..kc],
                                &b_pack[jj + 2][..kc],
                                &b_pack[jj + 3][..kc],
                                &mut c_acc[ii][jj..jj + 4],
                            );
                            jj += 4;
                        }
                    }
                    k0 += kc;
                }
                for (ii, acc_row) in c_acc.iter().enumerate().take(mc) {
                    let c_row = &mut c_out[(i0 + ii) * n + j0..(i0 + ii) * n + j0 + nc];
                    for (dst, &val) in c_row.iter_mut().zip(acc_row[..nc].iter()) {
                        *dst = center_mod_i8_precomp(val, m_i64, half_i64, magic32_i64);
                    }
                }
                j0 += nc;
            }
            i0 += mc;
        }
    }

    // Verbatim baseline `SubsetGarnerTable` for clean matrix reconstruction benchmarking
    pub struct GarnerTable {
        pub count: usize,
        pub all_ge_128: bool,
        pub indices: [usize; MAX_MODULI],
        pub moduli: [u8; MAX_MODULI],
        pub garner_inv: [u8; MAX_MODULI],
        pub magic64: [u64; MAX_MODULI],
        pub magic32: [u32; MAX_MODULI],
        pub pow32: [[u8; 5]; MAX_MODULI],
        pub prefix_u64: [u64; 8],
        pub prefix_u128: [u128; 16],
        pub prefix_u256: [U256; MAX_MODULI],
        pub total_prod: U256,
        pub half_prod: U256,
    }

    impl GarnerTable {
        pub fn from_info(plan: &RrnsOffloadPlan) -> Self {
            let r = plan.redundant_count();
            let k_info = plan.k_info();
            let mut t = Self {
                count: k_info,
                all_ge_128: true,
                indices: [0; MAX_MODULI],
                moduli: [0; MAX_MODULI],
                garner_inv: [0; MAX_MODULI],
                magic64: [0; MAX_MODULI],
                magic32: [0; MAX_MODULI],
                pow32: [[0; 5]; MAX_MODULI],
                prefix_u64: [0; 8],
                prefix_u128: [0; 16],
                prefix_u256: [U256::ZERO; MAX_MODULI],
                total_prod: plan.info_product(),
                half_prod: plan.info_product().shr(1),
            };
            let mut run = U256::ONE;
            for step in 0..k_info {
                let i = r + step;
                let m = plan.moduli()[i];
                if m < 128 {
                    t.all_ge_128 = false;
                }
                let info = &MOD_U8_TABLE[m as usize];
                let m64 = m as u64;
                t.indices[step] = i;
                t.moduli[step] = m;
                t.magic64[step] = info.magic64;
                t.magic32[step] = info.magic32;
                t.pow32[step] = [
                    info.pow32[0],
                    info.pow32[1],
                    info.pow32[2],
                    info.pow32[3],
                    info.pow32[4],
                ];
                if step == 0 {
                    t.garner_inv[0] = 1;
                    t.prefix_u64[0] = m64;
                    t.prefix_u128[0] = m64 as u128;
                    t.prefix_u256[0] = U256::from_u64(m64);
                } else {
                    let rem = rem_u8_3limb(run, m);
                    t.garner_inv[step] = mod_inverse_u64(rem, m64) as u8;
                    if step < 8 {
                        let p = t.prefix_u64[step - 1] * m64;
                        t.prefix_u64[step] = p;
                        t.prefix_u128[step] = p as u128;
                        t.prefix_u256[step] = U256::from_u64(p);
                    } else if step < 16 {
                        let p = t.prefix_u128[step - 1] * (m64 as u128);
                        t.prefix_u128[step] = p;
                        t.prefix_u256[step] = U256::from_u128(p);
                    } else {
                        t.prefix_u256[step] = t.prefix_u256[step - 1].checked_mul_u64(m64).unwrap();
                    }
                }
                run = run.checked_mul_u64(m64).unwrap();
            }
            t
        }

        #[inline(always)]
        fn step_res(&self, slices: &[&[i8]; MAX_MODULI], elem_idx: usize, step: usize, m: u8) -> u64 {
            let raw = slices[step][elem_idx];
            if self.all_ge_128 {
                i8_rem_euclid_ge128(raw, m as u64)
            } else {
                i8_rem_euclid_u8(raw, m)
            }
        }

        #[inline(always)]
        pub fn eval_u64(&self, slices: &[&[i8]; MAX_MODULI], elem_idx: usize) -> (bool, u64) {
            let mut x64 = self.step_res(slices, elem_idx, 0, self.moduli[0]);
            for step in 1..self.count {
                let m = self.moduli[step];
                let m64 = m as u64;
                let r = self.step_res(slices, elem_idx, step, m);
                let x_mod = fast_rem_u56_u8(x64, m, self.magic64[step]);
                let diff = if r >= x_mod { r - x_mod } else { r + m64 - x_mod };
                let v = fast_rem_u32_precomp(
                    (diff as u32) * (self.garner_inv[step] as u32),
                    m as u32,
                    self.magic32[step] as u64,
                ) as u64;
                x64 += self.prefix_u64[step - 1] * v;
            }
            let prod64 = self.total_prod.limbs[0];
            if x64 > (prod64 >> 1) {
                (true, prod64 - x64)
            } else {
                (false, x64)
            }
        }

        #[inline(always)]
        pub fn eval_u128(&self, slices: &[&[i8]; MAX_MODULI], elem_idx: usize) -> (bool, u128) {
            let mut x64 = self.step_res(slices, elem_idx, 0, self.moduli[0]);
            for step in 1..8 {
                let m = self.moduli[step];
                let m64 = m as u64;
                let r = self.step_res(slices, elem_idx, step, m);
                let x_mod = fast_rem_u56_u8(x64, m, self.magic64[step]);
                let diff = if r >= x_mod { r - x_mod } else { r + m64 - x_mod };
                let v = fast_rem_u32_precomp(
                    (diff as u32) * (self.garner_inv[step] as u32),
                    m as u32,
                    self.magic32[step] as u64,
                ) as u64;
                x64 += self.prefix_u64[step - 1] * v;
            }
            let mut x128 = x64 as u128;
            for step in 8..self.count {
                let m = self.moduli[step];
                let m64 = m as u64;
                let r = self.step_res(slices, elem_idx, step, m);
                let p = self.pow32[step];
                let x_mod = fast_rem_u128_precomp(
                    x128,
                    m64,
                    self.magic64[step],
                    p[0] as u64,
                    p[1] as u64,
                    p[2] as u64,
                );
                let diff = if r >= x_mod { r - x_mod } else { r + m64 - x_mod };
                let v = fast_rem_u32_precomp(
                    (diff as u32) * (self.garner_inv[step] as u32),
                    m as u32,
                    self.magic32[step] as u64,
                ) as u128;
                x128 += self.prefix_u128[step - 1] * v;
            }
            let prod128 = (self.total_prod.limbs[0] as u128)
                | ((self.total_prod.limbs[1] as u128) << 64);
            if x128 > (prod128 >> 1) {
                (true, prod128 - x128)
            } else {
                (false, x128)
            }
        }

        #[inline(always)]
        pub fn eval_u256(&self, slices: &[&[i8]; MAX_MODULI], elem_idx: usize) -> (bool, U256) {
            let mut x64 = self.step_res(slices, elem_idx, 0, self.moduli[0]);
            for step in 1..8 {
                let m = self.moduli[step];
                let m64 = m as u64;
                let r = self.step_res(slices, elem_idx, step, m);
                let x_mod = fast_rem_u56_u8(x64, m, self.magic64[step]);
                let diff = if r >= x_mod { r - x_mod } else { r + m64 - x_mod };
                let v = fast_rem_u32_precomp(
                    (diff as u32) * (self.garner_inv[step] as u32),
                    m as u32,
                    self.magic32[step] as u64,
                ) as u64;
                x64 += self.prefix_u64[step - 1] * v;
            }
            let mut x128 = x64 as u128;
            for step in 8..16 {
                let m = self.moduli[step];
                let m64 = m as u64;
                let r = self.step_res(slices, elem_idx, step, m);
                let p = self.pow32[step];
                let x_mod = fast_rem_u128_precomp(
                    x128,
                    m64,
                    self.magic64[step],
                    p[0] as u64,
                    p[1] as u64,
                    p[2] as u64,
                );
                let diff = if r >= x_mod { r - x_mod } else { r + m64 - x_mod };
                let v = fast_rem_u32_precomp(
                    (diff as u32) * (self.garner_inv[step] as u32),
                    m as u32,
                    self.magic32[step] as u64,
                ) as u128;
                x128 += self.prefix_u128[step - 1] * v;
            }
            let mut x = U256::from_u128(x128);
            for step in 16..self.count {
                let m = self.moduli[step];
                let m64 = m as u64;
                let r = self.step_res(slices, elem_idx, step, m);
                let l0 = x.limbs[0];
                let l1 = x.limbs[1];
                let l2 = x.limbs[2];
                let p = self.pow32[step];
                let s0 = ((l0 as u32) as u64)
                    + (l0 >> 32) * (p[0] as u64)
                    + ((l1 as u32) as u64) * (p[1] as u64);
                let s1 = (l1 >> 32) * (p[2] as u64)
                    + ((l2 as u32) as u64) * (p[3] as u64)
                    + (l2 >> 32) * (p[4] as u64);
                let x_mod = fast_rem_u56_u8(s0 + s1, m, self.magic64[step]);
                let diff = if r >= x_mod { r - x_mod } else { r + m64 - x_mod };
                let v = fast_rem_u32_precomp(
                    (diff as u32) * (self.garner_inv[step] as u32),
                    m as u32,
                    self.magic32[step] as u64,
                ) as u64;
                x = add_mul_u64_3limb(x, self.prefix_u256[step - 1], v);
            }
            if x > self.half_prod {
                (true, self.total_prod.checked_sub(x).unwrap_or(U256::ZERO))
            } else {
                (false, x)
            }
        }
    }

    pub fn reconstruct_clean_i128(
        plan: &RrnsOffloadPlan,
        shard_outputs: &[Option<&[i8]>],
        out: &mut [i128],
    ) {
        let r = plan.redundant_count();
        let k_info = plan.k_info();
        let table = GarnerTable::from_info(plan);
        let mut info_ordered = [&[][..]; MAX_MODULI];
        for step in 0..k_info {
            info_ordered[step] = shard_outputs[table.indices[step]].unwrap();
        }
        let mut chk_m = [0u8; MAX_CHECK_MODULI];
        let mut chk_magic64 = [0u64; MAX_CHECK_MODULI];
        let mut chk_p1 = [0u64; MAX_CHECK_MODULI];
        let mut chk_p2 = [0u64; MAX_CHECK_MODULI];
        let mut chk_p3 = [0u64; MAX_CHECK_MODULI];
        let mut chk_slices = [&[][..]; MAX_CHECK_MODULI];
        for c in 0..r {
            let m = plan.moduli()[c];
            let info = &MOD_U8_TABLE[m as usize];
            chk_m[c] = m;
            chk_magic64[c] = info.magic64;
            chk_p1[c] = info.pow32[0] as u64;
            chk_p2[c] = info.pow32[1] as u64;
            chk_p3[c] = info.pow32[2] as u64;
            chk_slices[c] = shard_outputs[c].unwrap();
        }
        let elems = out.len();
        if k_info <= 8 {
            for idx in 0..elems {
                let (x_neg, x_u64) = table.eval_u64(&info_ordered, idx);
                let lo = (x_u64 as u32) as u64;
                let hi = x_u64 >> 32;
                for c in 0..r {
                    let m_u8 = chk_m[c];
                    let m64 = m_u8 as u64;
                    let r_u = i8_rem_euclid_ge128(chk_slices[c][idx], m64);
                    let sum = lo + hi * chk_p1[c];
                    let abs_mod = fast_rem_u56_u8(sum, m_u8, chk_magic64[c]);
                    let x_mod = if x_neg && abs_mod != 0 {
                        m64 - abs_mod
                    } else {
                        abs_mod
                    };
                    assert_eq!(r_u, x_mod);
                }
                out[idx] = if x_neg {
                    -(x_u64 as i128)
                } else {
                    x_u64 as i128
                };
            }
        } else if k_info <= 16 {
            for idx in 0..elems {
                let (x_neg, x_u128) = table.eval_u128(&info_ordered, idx);
                let lo = x_u128 as u64;
                let hi = (x_u128 >> 64) as u64;
                let c0 = (lo as u32) as u64;
                let c1 = lo >> 32;
                let c2 = (hi as u32) as u64;
                let c3 = hi >> 32;
                for c in 0..r {
                    let m_u8 = chk_m[c];
                    let m64 = m_u8 as u64;
                    let r_u = i8_rem_euclid_ge128(chk_slices[c][idx], m64);
                    let sum = c0 + c1 * chk_p1[c] + c2 * chk_p2[c] + c3 * chk_p3[c];
                    let abs_mod = fast_rem_u56_u8(sum, m_u8, chk_magic64[c]);
                    let x_mod = if x_neg && abs_mod != 0 {
                        m64 - abs_mod
                    } else {
                        abs_mod
                    };
                    assert_eq!(r_u, x_mod);
                }
                out[idx] = if x_neg {
                    -(x_u128 as i128)
                } else {
                    x_u128 as i128
                };
            }
        } else {
            for idx in 0..elems {
                let (x_neg, x_u256) = table.eval_u256(&info_ordered, idx);
                for c in 0..r {
                    let m_u8 = chk_m[c];
                    let m64 = m_u8 as u64;
                    let r_u = i8_rem_euclid_ge128(chk_slices[c][idx], m64);
                    let abs_mod = rem_u8_3limb(x_u256, m_u8);
                    let x_mod = if x_neg && abs_mod != 0 {
                        m64 - abs_mod
                    } else {
                        abs_mod
                    };
                    assert_eq!(r_u, x_mod);
                }
                let mag = x_u256.to_u128().unwrap();
                out[idx] = if x_neg { -(mag as i128) } else { mag as i128 };
            }
        }
    }

    pub fn encode_f64_bits_row_scaled_shard(
        modulus: u8,
        a_bits: &[u64],
        m: usize,
        k: usize,
        row_shifts: &[i32],
        out_shard: &mut [i8],
    ) {
        let info = &MOD_U8_TABLE[modulus as usize];
        let m64 = modulus as u64;
        let half = m64 >> 1;
        let magic64 = info.magic64 as u128;
        let p1 = info.pow32[0] as u64;
        let p2 = info.pow32[1] as u64;
        let p3 = info.pow32[2] as u64;
        for i in 0..m {
            let sh = row_shifts[i];
            let a_row = &a_bits[i * k..(i + 1) * k];
            let out_row = &mut out_shard[i * k..(i + 1) * k];
            for (dst, &bits) in out_row.iter_mut().zip(a_row.iter()) {
                let scaled = f64_bits_to_scaled_i128(bits, sh).unwrap();
                *dst = center_mod_i128_precomp(scaled, m64, half, magic64, p1, p2, p3);
            }
        }
    }

    pub fn encode_f64_bits_col_scaled_shard(
        modulus: u8,
        b_bits: &[u64],
        k: usize,
        n: usize,
        col_shifts: &[i32],
        out_shard: &mut [i8],
    ) {
        let info = &MOD_U8_TABLE[modulus as usize];
        let m64 = modulus as u64;
        let half = m64 >> 1;
        let magic64 = info.magic64 as u128;
        let p1 = info.pow32[0] as u64;
        let p2 = info.pow32[1] as u64;
        let p3 = info.pow32[2] as u64;
        let shifts = &col_shifts[..n];
        for t in 0..k {
            let b_row = &b_bits[t * n..(t + 1) * n];
            let out_row = &mut out_shard[t * n..(t + 1) * n];
            for ((dst, &bits), &sh) in out_row.iter_mut().zip(b_row.iter()).zip(shifts.iter()) {
                let scaled = f64_bits_to_scaled_i128(bits, sh).unwrap();
                *dst = center_mod_i128_precomp(scaled, m64, half, magic64, p1, p2, p3);
            }
        }
    }

    #[inline(always)]
    fn extract_f64_exp(bits: u64) -> Result<Option<i32>, RrnsError> {
        let biased_exp = ((bits >> 52) & 0x7ff) as u32;
        if biased_exp == 0x7ff {
            return Err(RrnsError::NonFiniteFloatBits);
        }
        if biased_exp == 0 {
            let frac = bits & ((1u64 << 52) - 1);
            if frac == 0 {
                return Ok(None);
            }
            let lz = frac.leading_zeros() - 11;
            return Ok(Some(-1022 - (lz as i32)));
        }
        Ok(Some((biased_exp as i32) - 1023))
    }

    pub fn compute_col_shifts_f64_bits(
        b_bits: &[u64],
        k: usize,
        n: usize,
        precision_bits: u32,
        shifts_out: &mut [i32],
    ) {
        let p_target = (precision_bits as i32) - 1;
        let out = &mut shifts_out[..n];
        out.fill(i32::MIN);
        for t in 0..k {
            let row = &b_bits[t * n..(t + 1) * n];
            for (max_slot, &bits) in out.iter_mut().zip(row.iter()) {
                if let Some(exp) = extract_f64_exp(bits).unwrap() {
                    if exp > *max_slot {
                        *max_slot = exp;
                    }
                }
            }
        }
        for slot in out.iter_mut() {
            *slot = if *slot == i32::MIN {
                0
            } else {
                p_target - *slot
            };
        }
    }

    pub fn compute_row_shifts_f64_bits(
        a_bits: &[u64],
        m: usize,
        k: usize,
        precision_bits: u32,
        shifts_out: &mut [i32],
    ) {
        let p_target = (precision_bits as i32) - 1;
        for (row_idx, out_slot) in shifts_out.iter_mut().enumerate().take(m) {
            let row = &a_bits[row_idx * k..(row_idx + 1) * k];
            let mut max_exp = i32::MIN;
            for &bits in row {
                if let Some(exp) = extract_f64_exp(bits).unwrap() {
                    if exp > max_exp {
                        max_exp = exp;
                    }
                }
            }
            *out_slot = if max_exp == i32::MIN {
                0
            } else {
                p_target - max_exp
            };
        }
    }
}

// ---------------------------------------------------------------------------
// Parity & Adversarial Edge-Case Tests
// ---------------------------------------------------------------------------

#[test]
fn parity_gemm_against_baseline_and_edge_shapes() {
    let mut rng = 0x1234_5678_9ABC_DEF0u64;
    let shapes: &[(usize, usize, usize)] = if cfg!(debug_assertions) {
        &[
            (0, 0, 0),
            (0, 7, 5),
            (7, 0, 5),
            (7, 5, 0),
            (1, 1, 1),
            (1, 33, 65),
            (17, 1, 65),
            (3, 5, 7),
            (65, 19, 259),
            (71, 37, 130),
        ]
    } else {
        &[
            (0, 0, 0),
            (0, 7, 5),
            (7, 0, 5),
            (7, 5, 0),
            (1, 1, 1),
            (1, 33, 65),
            (17, 1, 65),
            (3, 5, 7),
            (64, 16, 256),
            (65, 19, 259),
            (131, 97, 261),
            (256, 35, 129),
        ]
    };
    let moduli = [2u8, 3, 17, 127, 128, 241, 251, 253, 254, 255];

    for (si, &(m, n, k)) in shapes.iter().enumerate() {
        let modulus = moduli[si % moduli.len()];
        let half = (modulus / 2) as i32;
        let a: Vec<i8> = (0..m * k)
            .map(|_| ((next_u64(&mut rng) % (modulus as u64)) as i32 - half) as i8)
            .collect();
        let b: Vec<i8> = (0..k * n)
            .map(|_| ((next_u64(&mut rng) % (modulus as u64)) as i32 - half) as i8)
            .collect();
        let mut c_opt = vec![0x5Au8 as i8; m * n];
        let mut c_base = vec![0x5Au8 as i8; m * n];
        int8_mod_gemm_shard(modulus, m, n, k, &a, &b, &mut c_opt).unwrap();
        if m > 0 && n > 0 {
            if k == 0 {
                c_base.fill(0);
            } else {
                baseline::int8_mod_gemm_shard(modulus, m, n, k, &a, &b, &mut c_base);
            }
        }
        assert_eq!(c_opt, c_base, "GEMM parity mismatch {m}x{n}x{k} mod {modulus}");
    }
}

#[test]
fn parity_reconstruction_and_kawamura_crt_boundaries() {
    let plan_small = RrnsOffloadPlan::from_moduli(&[113, 109, 107, 103, 101, 97], 64, 2).unwrap();
    let plan_k7 = RrnsOffloadPlan::from_moduli(&[255, 253, 251, 247, 241, 239, 233, 229, 227], 64, 2).unwrap();
    let plan_fp32 = RrnsOffloadPlan::for_mantissa(FP32_MANTISSA_BITS, 1024, 2).unwrap();
    let plan_fp64 = RrnsOffloadPlan::for_mantissa(FP64_MANTISSA_BITS, 4096, 2).unwrap();
    let plan_k18 = RrnsOffloadPlan::plan(PrecisionTarget::DynamicRangeBits(136), 64, 2).unwrap();

    let mut rng = 0xCAFE_BABE_1234_5678u64;
    let elems = if cfg!(debug_assertions) { 128 } else { 1024 };

    for plan in [&plan_small, &plan_k7, &plan_fp32, &plan_fp64, &plan_k18] {
        let n = plan.len();
        let max_bits = plan.info_signed_bits().min(120);
        let mut vals = Vec::with_capacity(elems);
        // Include exact boundary values around 0, ±1, ±small, and near ±(M_info/2 - 1)
        vals.push(0i128);
        vals.push(1i128);
        vals.push(-1i128);
        vals.push(-2i128);
        vals.push(-4096i128);
        vals.push(4096i128);
        if max_bits < 127 {
            let edge = (1i128 << max_bits) - 1;
            vals.push(edge);
            vals.push(-edge);
        }
        while vals.len() < elems {
            let raw = ((next_u64(&mut rng) as u128) | ((next_u64(&mut rng) as u128) << 64))
                & ((1u128 << max_bits) - 1);
            let v = if (next_u64(&mut rng) & 1) == 0 {
                raw as i128
            } else {
                -(raw as i128)
            };
            vals.push(v);
        }
        let mut shards = vec![0i8; n * elems];
        encode_i128_all(plan, &vals, &mut shards).unwrap();
        let outs: Vec<Option<&[i8]>> = (0..n)
            .map(|s| Some(&shards[s * elems..(s + 1) * elems]))
            .collect();

        let mut out_opt = vec![0i128; elems];
        let mut out_base = vec![0i128; elems];
        let mut x9 = X9OffloadScheduler::new(LocalNodeProfile::thin_client(), OffloadPolicy::LocalOnly);
        let mut rrns = RrnsShardScheduler::new();
        let cfg = RrnsDispatchConfig::new(
            ComputeWorkload::ZebraLlmInference {
                vram_mb: 256,
                tokens: 512,
            },
            0,
            10_000_000,
        );
        let mut batch = rrns.dispatch(&mut x9, plan, &cfg).unwrap();
        let rep = rrns
            .reconstruct_with_recovery(&mut x9, &mut batch, &outs, &mut out_opt)
            .unwrap();
        assert!(rep.exact_recovery);
        assert_eq!(rep.fault_shard_mask, 0);
        assert_eq!(out_opt, vals, "reconstruct != ground truth for len={n}");

        baseline::reconstruct_clean_i128(plan, &outs, &mut out_base);
        assert_eq!(out_opt, out_base, "reconstruct != baseline for len={n}");

        // Check erasure path (check 0 dropped)
        let mut outs_chk = outs.clone();
        outs_chk[0] = None;
        let mut batch2 = rrns.dispatch(&mut x9, plan, &cfg).unwrap();
        let mut out_chk = vec![0i128; elems];
        let rep2 = rrns
            .reconstruct_with_recovery(&mut x9, &mut batch2, &outs_chk, &mut out_chk)
            .unwrap();
        assert!(rep2.exact_recovery);
        assert_eq!(rep2.erased_shards, 1);
        assert_eq!(out_chk, vals, "check-erasure mismatch for len={n}");

        // Info erasure path (info 0 dropped)
        let r = plan.redundant_count();
        let mut outs_inf = outs.clone();
        outs_inf[r] = None;
        let mut batch3 = rrns.dispatch(&mut x9, plan, &cfg).unwrap();
        let mut out_inf = vec![0i128; elems];
        let rep3 = rrns
            .reconstruct_with_recovery(&mut x9, &mut batch3, &outs_inf, &mut out_inf)
            .unwrap();
        assert!(rep3.exact_recovery);
        assert_eq!(rep3.erased_shards, 1);
        assert_eq!(out_inf, vals, "info-erasure mismatch for len={n}");

        // Single corrupted info shard -> exact recovery!
        let mut bad_shards = shards.clone();
        for idx in (0..elems).step_by(7) {
            bad_shards[r * elems + idx] = center_mod_i8(
                bad_shards[r * elems + idx] as i32 + 13,
                plan.moduli()[r],
            );
        }
        let outs_bad: Vec<Option<&[i8]>> = (0..n)
            .map(|s| Some(&bad_shards[s * elems..(s + 1) * elems]))
            .collect();
        let mut batch4 = rrns.dispatch(&mut x9, plan, &cfg).unwrap();
        let mut out_bad = vec![0i128; elems];
        let rep4 = rrns
            .reconstruct_with_recovery(&mut x9, &mut batch4, &outs_bad, &mut out_bad)
            .unwrap();
        assert!(rep4.exact_recovery);
        assert_eq!(rep4.fault_shard_mask, 1u32 << r);
        assert_eq!(out_bad, vals, "single-fault recovery mismatch for len={n}");

        // Degraded path (> r erasures)
        let mut outs_deg = outs.clone();
        for slot in outs_deg.iter_mut().take(r + 1) {
            *slot = None;
        }
        let mut batch5 = rrns.dispatch(&mut x9, plan, &cfg).unwrap();
        let mut out_deg = vec![0i128; elems];
        let rep5 = rrns
            .reconstruct_with_recovery(&mut x9, &mut batch5, &outs_deg, &mut out_deg)
            .unwrap();
        assert!(!rep5.exact_recovery);
        assert!(rep5.degraded.is_some());
    }

    // Single corrupted check shard (index 0) and r=3 general Kawamura CRT path + negative
    // values near -1..-4096 (exercises `q == q_true + 1` wraparound branch!).
    let plan_r3 = RrnsOffloadPlan::for_mantissa(FP32_MANTISSA_BITS, 64, 3).unwrap();
    let plan_r2_fp64 = RrnsOffloadPlan::for_mantissa(FP64_MANTISSA_BITS, 4096, 2).unwrap();
    for plan in [&plan_r3, &plan_r2_fp64] {
        let n = plan.len();
        let vals: Vec<i128> = (-128..128).collect();
        let elems = vals.len();
        let mut shards = vec![0i8; n * elems];
        encode_i128_all(plan, &vals, &mut shards).unwrap();
        let mut bad_chk = shards.clone();
        for idx in (0..elems).step_by(5) {
            bad_chk[idx] = center_mod_i8(bad_chk[idx] as i32 + 17, plan.moduli()[0]);
        }
        let outs_chk_bad: Vec<Option<&[i8]>> = (0..n)
            .map(|s| Some(&bad_chk[s * elems..(s + 1) * elems]))
            .collect();
        let mut x9 = X9OffloadScheduler::new(LocalNodeProfile::thin_client(), OffloadPolicy::LocalOnly);
        let mut rrns = RrnsShardScheduler::new();
        let cfg = RrnsDispatchConfig::new(
            ComputeWorkload::ZebraLlmInference { vram_mb: 256, tokens: 512 },
            0,
            10_000_000,
        );
        let mut batch = rrns.dispatch(&mut x9, plan, &cfg).unwrap();
        let mut out = vec![0i128; elems];
        let rep = rrns
            .reconstruct_with_recovery(&mut x9, &mut batch, &outs_chk_bad, &mut out)
            .unwrap();
        assert!(rep.exact_recovery);
        assert_eq!(rep.fault_shard_mask, 1u32 << 0);
        assert_eq!(out, vals);
    }
}

#[test]
fn adversarial_edges_shifts_and_overflow_safety() {
    // U256::checked_shl extreme shift amounts (must never overflow-panic)
    assert_eq!(U256::ONE.checked_shl(255), Some(U256 { limbs: [0, 0, 0, 1u64 << 63] }));
    assert_eq!(U256::ONE.checked_shl(256), None);
    assert_eq!(U256::ONE.checked_shl(u32::MAX), None);
    assert_eq!(U256::ZERO.checked_shl(u32::MAX), Some(U256::ZERO));

    // u256_to_f64_bits extreme shifts (must never overflow-panic)
    let inf_bits = u256_to_f64_bits(false, U256::ONE, i32::MIN);
    assert_eq!(inf_bits, f64::INFINITY.to_bits());
    let neg_inf_bits = u256_to_f64_bits(true, U256::ONE, i32::MIN);
    assert_eq!(neg_inf_bits, f64::NEG_INFINITY.to_bits());
    assert_eq!(u256_to_f64_bits(false, U256::ONE, i32::MAX), 0);
    assert_eq!(u256_to_f64_bits(true, U256::ONE, i32::MAX), 1u64 << 63);

    // Exhaustive center_mod_i8 near i32::MIN, i32::MAX, 0 for all m in 2..=255
    for m in 2u8..=255 {
        let mi = m as i32;
        let half = mi / 2;
        let probes = [
            i32::MIN,
            i32::MIN + 1,
            i32::MIN + mi,
            -mi - 1,
            -mi,
            -half - 1,
            -half,
            -1,
            0,
            1,
            half,
            half + 1,
            mi,
            mi + 1,
            i32::MAX - mi,
            i32::MAX - 1,
            i32::MAX,
        ];
        for &v in &probes {
            let got = center_mod_i8(v, m) as i32;
            let mut r = v.rem_euclid(mi);
            if r > half {
                r -= mi;
            }
            assert_eq!(got, r, "center_mod_i8 mismatch v={v} m={m}");
        }
    }

    // center_mod_i128 extremes
    for m in [2u8, 3, 127, 128, 251, 254, 255] {
        let mi = m as i128;
        let half = mi / 2;
        for &v in &[i128::MIN, i128::MIN + 1, -1, 0, 1, i128::MAX - 1, i128::MAX] {
            let got = center_mod_i128(v, m) as i128;
            let mut r = v.rem_euclid(mi);
            if r > half {
                r -= mi;
            }
            assert_eq!(got, r, "center_mod_i128 mismatch v={v} m={m}");
        }
    }

    // Shifts & encoding parity with subnormals, zeros, and wide exponent ranges
    let mut rng = 0xDEAD_BEEF_CAFE_BABEu64;
    let m = 37usize;
    let k = 41usize;
    let n = 43usize;
    let mut a_bits = Vec::with_capacity(m * k);
    for idx in 0..m * k {
        let bits = match idx % 11 {
            0 => 0.0f64.to_bits(),
            1 => (-0.0f64).to_bits(),
            2 => 1u64, // smallest positive subnormal
            3 => (1u64 << 63) | ((next_u64(&mut rng) & ((1u64 << 52) - 1)) | 1),
            _ => {
                let exp = ((next_u64(&mut rng) % 40) as i32) - 20;
                let mant = 1.0 + ((next_u64(&mut rng) & ((1u64 << 20) - 1)) as f64) / ((1u64 << 20) as f64);
                let val = mant * (2.0f64).powi(exp);
                let signed = if (idx & 1) == 0 { val } else { -val };
                signed.to_bits()
            }
        };
        a_bits.push(bits);
    }
    let mut rsh_opt = vec![0i32; m];
    let mut rsh_base = vec![0i32; m];
    compute_row_shifts_f64_bits(&a_bits, m, k, FP32_MANTISSA_BITS, &mut rsh_opt).unwrap();
    baseline::compute_row_shifts_f64_bits(&a_bits, m, k, FP32_MANTISSA_BITS, &mut rsh_base);
    assert_eq!(rsh_opt, rsh_base);

    let mut b_bits = a_bits.clone();
    b_bits.resize(k * n, 0);
    // Make one column all-zero and one column subnormal-only
    for t in 0..k {
        b_bits[t * n + 3] = 0.0f64.to_bits();
        b_bits[t * n + 5] = (t as u64) + 1;
    }
    let mut csh_opt = vec![0i32; n];
    let mut csh_base = vec![0i32; n];
    compute_col_shifts_f64_bits(&b_bits, k, n, FP64_MANTISSA_BITS, &mut csh_opt).unwrap();
    baseline::compute_col_shifts_f64_bits(&b_bits, k, n, FP64_MANTISSA_BITS, &mut csh_base);
    assert_eq!(csh_opt, csh_base);

    for &modulus in &[2u8, 17, 127, 251, 254, 255] {
        let mut row_opt = vec![0i8; m * k];
        let mut row_base = vec![0i8; m * k];
        encode_f64_bits_row_scaled_shard(modulus, &a_bits, m, k, &rsh_opt, &mut row_opt).unwrap();
        baseline::encode_f64_bits_row_scaled_shard(modulus, &a_bits, m, k, &rsh_base, &mut row_base);
        assert_eq!(row_opt, row_base, "row encode mismatch mod {modulus}");

        let mut col_opt = vec![0i8; k * n];
        let mut col_base = vec![0i8; k * n];
        encode_f64_bits_col_scaled_shard(modulus, &b_bits, k, n, &csh_opt, &mut col_opt).unwrap();
        baseline::encode_f64_bits_col_scaled_shard(modulus, &b_bits, k, n, &csh_base, &mut col_base);
        assert_eq!(col_opt, col_base, "col encode mismatch mod {modulus}");
    }

    // Extreme shift_sum in reconstruct_f64_bits_with_recovery (must not overflow-panic)
    let plan = RrnsOffloadPlan::for_mantissa(FP32_MANTISSA_BITS, 64, 2).unwrap();
    let n_s = plan.len();
    let vals = [1i128, -1i128, 0i128, 42i128];
    let mut shards = vec![0i8; n_s * 4];
    encode_i128_all(&plan, &vals, &mut shards).unwrap();
    let outs: Vec<Option<&[i8]>> = (0..n_s).map(|s| Some(&shards[s * 4..(s + 1) * 4])).collect();
    let mut x9 = X9OffloadScheduler::new(LocalNodeProfile::thin_client(), OffloadPolicy::LocalOnly);
    let mut rrns = RrnsShardScheduler::new();
    let cfg = RrnsDispatchConfig::new(
        ComputeWorkload::ZebraLlmInference { vram_mb: 128, tokens: 64 },
        0,
        1_000_000,
    );
    let mut batch = rrns.dispatch(&mut x9, &plan, &cfg).unwrap();
    let mut out_bits = [0u64; 4];
    rrns.reconstruct_f64_bits_with_recovery(
        &mut x9,
        &mut batch,
        &outs,
        2,
        2,
        &[i32::MAX, i32::MIN],
        &[i32::MAX, i32::MIN],
        &mut out_bits,
    )
    .unwrap();
    let _ = batch.drop_shard(0, DropReason::ExplicitDrop);
}

// ---------------------------------------------------------------------------
// Paired Microbenchmarks (no brittle CI assertions)
// ---------------------------------------------------------------------------

fn median_ns(samples: &mut [u128]) -> u128 {
    samples.sort_unstable();
    samples[samples.len() / 2]
}

fn bench_pair<F1: FnMut(), F2: FnMut()>(label: &str, trials: usize, mut base_fn: F1, mut opt_fn: F2) {
    // Warmup
    base_fn();
    opt_fn();
    let mut b_ns = Vec::with_capacity(trials);
    let mut o_ns = Vec::with_capacity(trials);
    for t in 0..trials {
        if t % 2 == 0 {
            let t0 = Instant::now();
            base_fn();
            b_ns.push(t0.elapsed().as_nanos());
            let t1 = Instant::now();
            opt_fn();
            o_ns.push(t1.elapsed().as_nanos());
        } else {
            let t1 = Instant::now();
            opt_fn();
            o_ns.push(t1.elapsed().as_nanos());
            let t0 = Instant::now();
            base_fn();
            b_ns.push(t0.elapsed().as_nanos());
        }
    }
    let bm = median_ns(&mut b_ns).max(1);
    let om = median_ns(&mut o_ns).max(1);
    println!(
        "{:<44} base={:>9.2} us  opt={:>9.2} us  speedup={:>5.2}x",
        label,
        bm as f64 / 1000.0,
        om as f64 / 1000.0,
        bm as f64 / om as f64
    );
}

#[test]
fn paired_benchmarks_rrns_offload() {
    if cfg!(debug_assertions) {
        println!("(skipping timing print in debug build)");
        return;
    }

    let trials = 9usize;
    let mut rng = 0x517C_C1B7_2722_0A95u64;

    println!("\n=== sex-x9-offload / rrns_offload paired release benchmarks (median of {trials}) ===");

    // 1. int8_mod_gemm_shard
    for &(m, n, k, modulus) in &[
        (128usize, 128usize, 256usize, 251u8),
        (256, 256, 512, 251),
        (131, 97, 261, 253),
        (512, 19, 256, 255),
    ] {
        let half = (modulus / 2) as i32;
        let a: Vec<i8> = (0..m * k)
            .map(|_| ((next_u64(&mut rng) % (modulus as u64)) as i32 - half) as i8)
            .collect();
        let b: Vec<i8> = (0..k * n)
            .map(|_| ((next_u64(&mut rng) % (modulus as u64)) as i32 - half) as i8)
            .collect();
        let mut c_base = vec![0i8; m * n];
        let mut c_opt = vec![0i8; m * n];
        let label = format!("gemm {m}x{n}x{k} mod {modulus}");
        bench_pair(
            &label,
            trials,
            || {
                baseline::int8_mod_gemm_shard(modulus, m, n, k, &a, &b, &mut c_base);
                black_box(&c_base);
            },
            || {
                int8_mod_gemm_shard(modulus, m, n, k, &a, &b, &mut c_opt).unwrap();
                black_box(&c_opt);
            },
        );
        assert_eq!(c_opt, c_base);
    }

    // 2. reconstruct_with_recovery (clean, FP32 k_info=8, FP64 k_info=16, 20-mod k_info=18)
    let plans = [
        ("reconstruct fp32 k8 (16k elems)", RrnsOffloadPlan::for_mantissa(FP32_MANTISSA_BITS, 1024, 2).unwrap(), 16_384usize),
        ("reconstruct fp64 k16 (16k elems)", RrnsOffloadPlan::for_mantissa(FP64_MANTISSA_BITS, 4096, 2).unwrap(), 16_384usize),
        ("reconstruct u256 k18 (8k elems)", RrnsOffloadPlan::plan(PrecisionTarget::DynamicRangeBits(136), 64, 2).unwrap(), 8_192usize),
    ];
    for (label, plan, elems) in plans {
        let n = plan.len();
        let max_bits = plan.info_signed_bits().min(120);
        let vals: Vec<i128> = (0..elems)
            .map(|_| {
                let raw = ((next_u64(&mut rng) as u128) | ((next_u64(&mut rng) as u128) << 64))
                    & ((1u128 << max_bits) - 1);
                if (next_u64(&mut rng) & 1) == 0 {
                    raw as i128
                } else {
                    -(raw as i128)
                }
            })
            .collect();
        let mut shards = vec![0i8; n * elems];
        encode_i128_all(&plan, &vals, &mut shards).unwrap();
        let outs: Vec<Option<&[i8]>> = (0..n)
            .map(|s| Some(&shards[s * elems..(s + 1) * elems]))
            .collect();
        let mut out_base = vec![0i128; elems];
        let mut out_opt = vec![0i128; elems];
        let mut x9 = X9OffloadScheduler::new(LocalNodeProfile::thin_client(), OffloadPolicy::LocalOnly);
        let mut rrns = RrnsShardScheduler::new();
        let cfg = RrnsDispatchConfig::new(
            ComputeWorkload::ZebraLlmInference { vram_mb: 256, tokens: 512 },
            0,
            10_000_000,
        );
        let mut batch = rrns.dispatch(&mut x9, &plan, &cfg).unwrap();
        bench_pair(
            label,
            trials,
            || {
                baseline::reconstruct_clean_i128(&plan, &outs, &mut out_base);
                black_box(&out_base);
            },
            || {
                rrns.reconstruct_with_recovery(&mut x9, &mut batch, &outs, &mut out_opt)
                    .unwrap();
                black_box(&out_opt);
            },
        );
        assert_eq!(out_opt, out_base);
    }

    // 3. compute_row_shifts / compute_col_shifts / encode_f64_bits_*
    let m = 128usize;
    let k = 256usize;
    let n = 128usize;
    let a_bits: Vec<u64> = (0..m * k)
        .map(|i| {
            let exp = ((next_u64(&mut rng) % 24) as i32) - 12;
            let val = (1.0 + ((next_u64(&mut rng) & 0xFFFFF) as f64) / ((1u64 << 20) as f64))
                * (2.0f64).powi(exp);
            (if i & 1 == 0 { val } else { -val }).to_bits()
        })
        .collect();
    let b_bits: Vec<u64> = (0..k * n)
        .map(|i| {
            let exp = ((next_u64(&mut rng) % 24) as i32) - 12;
            let val = (1.0 + ((next_u64(&mut rng) & 0xFFFFF) as f64) / ((1u64 << 20) as f64))
                * (2.0f64).powi(exp);
            (if i & 1 == 0 { val } else { -val }).to_bits()
        })
        .collect();
    let mut rsh_b = vec![0i32; m];
    let mut rsh_o = vec![0i32; m];
    bench_pair(
        "compute_row_shifts 128x256 fp64",
        trials,
        || {
            baseline::compute_row_shifts_f64_bits(&a_bits, m, k, FP64_MANTISSA_BITS, &mut rsh_b);
            black_box(&rsh_b);
        },
        || {
            compute_row_shifts_f64_bits(&a_bits, m, k, FP64_MANTISSA_BITS, &mut rsh_o).unwrap();
            black_box(&rsh_o);
        },
    );
    assert_eq!(rsh_o, rsh_b);

    let mut csh_b = vec![0i32; n];
    let mut csh_o = vec![0i32; n];
    bench_pair(
        "compute_col_shifts 256x128 fp64",
        trials,
        || {
            baseline::compute_col_shifts_f64_bits(&b_bits, k, n, FP64_MANTISSA_BITS, &mut csh_b);
            black_box(&csh_b);
        },
        || {
            compute_col_shifts_f64_bits(&b_bits, k, n, FP64_MANTISSA_BITS, &mut csh_o).unwrap();
            black_box(&csh_o);
        },
    );
    assert_eq!(csh_o, csh_b);

    let mut enc_b = vec![0i8; m * k];
    let mut enc_o = vec![0i8; m * k];
    bench_pair(
        "encode_row_f64 128x256 fp64 mod 251",
        trials,
        || {
            baseline::encode_f64_bits_row_scaled_shard(251, &a_bits, m, k, &rsh_b, &mut enc_b);
            black_box(&enc_b);
        },
        || {
            encode_f64_bits_row_scaled_shard(251, &a_bits, m, k, &rsh_o, &mut enc_o).unwrap();
            black_box(&enc_o);
        },
    );
    assert_eq!(enc_o, enc_b);

    let mut col_b = vec![0i8; k * n];
    let mut col_o = vec![0i8; k * n];
    bench_pair(
        "encode_col_f64 256x128 fp64 mod 251",
        trials,
        || {
            baseline::encode_f64_bits_col_scaled_shard(251, &b_bits, k, n, &csh_b, &mut col_b);
            black_box(&col_b);
        },
        || {
            encode_f64_bits_col_scaled_shard(251, &b_bits, k, n, &csh_o, &mut col_o).unwrap();
            black_box(&col_o);
        },
    );
    assert_eq!(col_o, col_b);

    // FP32 encode bench
    compute_row_shifts_f64_bits(&a_bits, m, k, FP32_MANTISSA_BITS, &mut rsh_o).unwrap();
    bench_pair(
        "encode_row_f64 128x256 fp32 mod 251",
        trials,
        || {
            baseline::encode_f64_bits_row_scaled_shard(251, &a_bits, m, k, &rsh_o, &mut enc_b);
            black_box(&enc_b);
        },
        || {
            encode_f64_bits_row_scaled_shard(251, &a_bits, m, k, &rsh_o, &mut enc_o).unwrap();
            black_box(&enc_o);
        },
    );
    assert_eq!(enc_o, enc_b);
}
