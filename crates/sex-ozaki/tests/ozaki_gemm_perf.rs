// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
use std::hint::black_box;
use std::time::Instant;

use sex_ozaki::{
    center_mod_i128, center_mod_i8, compute_col_shifts_f64, compute_global_shift_f64,
    compute_row_shifts_f64, crt_reconstruct_f64, crt_reconstruct_f64_matrix, crt_reconstruct_i128,
    encode_f64_col_scaled_slices, encode_f64_global_scaled_slices, encode_f64_row_scaled_slices,
    encode_i128_slices, f64_to_scaled_i128, int8_mod_gemm, int8_mod_gemm_slice,
    rrns_reconstruct_f64, rrns_reconstruct_f64_matrix, rrns_reconstruct_i128,
    rrns_reconstruct_with_erasure_i128, solve_int8_schedule, solve_int8_schedule_rrns,
    u256_to_f64_scaled, Error, OzakiSchedule, RrnsFaultStatus, FP32_MANTISSA_BITS,
    FP64_MANTISSA_BITS, MAX_MODULI, U256,
};

// ---------------------------------------------------------------------------
// Independent textbook scalar + verbatim origin/master baseline implementations
// ---------------------------------------------------------------------------

fn ref_center_mod_i8(val: i32, modulus: u8) -> i8 {
    let m = modulus as i32;
    let mut r = val.rem_euclid(m);
    if r > m / 2 {
        r -= m;
    }
    r as i8
}

fn ref_center_mod_i128(val: i128, modulus: u8) -> i8 {
    let m = modulus as i128;
    let mut r = val.rem_euclid(m);
    if r > m / 2 {
        r -= m;
    }
    r as i8
}

fn ref_int8_mod_gemm_slice(
    modulus: u8,
    m: usize,
    n: usize,
    k: usize,
    a_slice: &[i8],
    b_slice: &[i8],
    c_slice_out: &mut [i8],
) -> Result<(), Error> {
    if modulus < 2 {
        return Err(Error::Invalid("ozaki_rns: modulus must be >= 2"));
    }
    let r_bound = (modulus as u128) / 2;
    if (k as u128) * r_bound * r_bound > i32::MAX as u128 {
        return Err(Error::Invalid(
            "ozaki_rns: GEMM k exceeds i32 IMMA accumulator bound",
        ));
    }
    let a_need = m
        .checked_mul(k)
        .ok_or(Error::Invalid("ozaki_rns: dim overflow"))?;
    let b_need = k
        .checked_mul(n)
        .ok_or(Error::Invalid("ozaki_rns: dim overflow"))?;
    let c_need = m
        .checked_mul(n)
        .ok_or(Error::Invalid("ozaki_rns: dim overflow"))?;
    if a_slice.len() < a_need {
        return Err(Error::BufferTooSmall {
            need: a_need,
            have: a_slice.len(),
        });
    }
    if b_slice.len() < b_need {
        return Err(Error::BufferTooSmall {
            need: b_need,
            have: b_slice.len(),
        });
    }
    if c_slice_out.len() < c_need {
        return Err(Error::BufferTooSmall {
            need: c_need,
            have: c_slice_out.len(),
        });
    }
    for i in 0..m {
        for j in 0..n {
            let mut acc: i32 = 0;
            for t in 0..k {
                let prod = (a_slice[i * k + t] as i32) * (b_slice[t * n + j] as i32);
                acc = acc
                    .checked_add(prod)
                    .ok_or(Error::Invalid("ozaki_rns: i32 accumulator overflow"))?;
            }
            c_slice_out[i * n + j] = ref_center_mod_i8(acc, modulus);
        }
    }
    Ok(())
}

// Verbatim origin/master baseline logic for shift computation, encoding, Garner CRT, and RRNS.
fn baseline_extract_f64_exp(val: f64) -> Result<Option<i32>, Error> {
    let bits = val.to_bits();
    let biased_exp = ((bits >> 52) & 0x7ff) as u32;
    let frac = bits & ((1u64 << 52) - 1);
    if biased_exp == 0x7ff {
        return Err(Error::Invalid("ozaki_rns: non-finite f64 input (NaN/Inf)"));
    }
    if biased_exp == 0 {
        if frac == 0 {
            return Ok(None);
        }
        let lz = frac.leading_zeros() - 11;
        return Ok(Some(-1022 - (lz as i32)));
    }
    Ok(Some((biased_exp as i32) - 1023))
}

fn baseline_compute_row_shifts_f64(
    a: &[f64],
    m: usize,
    k: usize,
    precision_bits: u32,
    shifts_out: &mut [i32],
) -> Result<(), Error> {
    let p_target = (precision_bits as i32) - 1;
    for i in 0..m {
        let mut max_exp: Option<i32> = None;
        for &v in &a[i * k..(i + 1) * k] {
            if let Some(exp) = baseline_extract_f64_exp(v)? {
                max_exp = Some(match max_exp {
                    Some(e) => e.max(exp),
                    None => exp,
                });
            }
        }
        shifts_out[i] = match max_exp {
            Some(e) => p_target - e,
            None => 0,
        };
    }
    Ok(())
}

fn baseline_compute_col_shifts_f64(
    b: &[f64],
    k: usize,
    n: usize,
    precision_bits: u32,
    shifts_out: &mut [i32],
) -> Result<(), Error> {
    let p_target = (precision_bits as i32) - 1;
    for j in 0..n {
        let mut max_exp: Option<i32> = None;
        for t in 0..k {
            if let Some(exp) = baseline_extract_f64_exp(b[t * n + j])? {
                max_exp = Some(match max_exp {
                    Some(e) => e.max(exp),
                    None => exp,
                });
            }
        }
        shifts_out[j] = match max_exp {
            Some(e) => p_target - e,
            None => 0,
        };
    }
    Ok(())
}

fn baseline_encode_f64_row_scaled_slices(
    schedule: &OzakiSchedule,
    active_slices: usize,
    a: &[f64],
    m: usize,
    k: usize,
    row_shifts: &[i32],
    slices_out: &mut [i8],
) -> Result<(), Error> {
    let elems = m * k;
    let mods = schedule.moduli();
    for i in 0..m {
        let sh = row_shifts[i];
        let row_base = i * k;
        for t in 0..k {
            let idx = row_base + t;
            let scaled = f64_to_scaled_i128(a[idx], sh)?;
            for s in 0..active_slices {
                slices_out[s * elems + idx] = center_mod_i128(scaled, mods[s]);
            }
        }
    }
    Ok(())
}

fn baseline_encode_f64_col_scaled_slices(
    schedule: &OzakiSchedule,
    active_slices: usize,
    b: &[f64],
    k: usize,
    n: usize,
    col_shifts: &[i32],
    slices_out: &mut [i8],
) -> Result<(), Error> {
    let elems = k * n;
    let mods = schedule.moduli();
    for t in 0..k {
        let row_base = t * n;
        for j in 0..n {
            let idx = row_base + j;
            let scaled = f64_to_scaled_i128(b[idx], col_shifts[j])?;
            for s in 0..active_slices {
                slices_out[s * elems + idx] = center_mod_i128(scaled, mods[s]);
            }
        }
    }
    Ok(())
}

fn baseline_mod_inverse_i128(a: i128, m: i128) -> Result<i128, Error> {
    let mut t: i128 = 0;
    let mut new_t: i128 = 1;
    let mut r: i128 = m;
    let mut new_r: i128 = a.rem_euclid(m);
    while new_r != 0 {
        let q = r / new_r;
        let tmp_t = t - q * new_t;
        t = new_t;
        new_t = tmp_t;
        let tmp_r = r - q * new_r;
        r = new_r;
        new_r = tmp_r;
    }
    if r != 1 {
        return Err(Error::Invalid("ozaki_rns: moduli are not pairwise coprime"));
    }
    if t < 0 {
        t += m;
    }
    Ok(t)
}

fn baseline_garner_reconstruct_centered(
    schedule: &OzakiSchedule,
    residues: &[i8],
    count: usize,
    skip: Option<usize>,
) -> Result<(bool, U256, U256), Error> {
    let mods = schedule.moduli();
    let mut x = U256::ZERO;
    let mut prod = U256::ONE;
    let mut first = true;
    for i in 0..count {
        if Some(i) == skip {
            continue;
        }
        let m = mods[i] as u64;
        let r = (residues[i] as i32).rem_euclid(m as i32) as u64;
        if first {
            x = U256::from_u64(r);
            prod = U256::from_u64(m);
            first = false;
        } else {
            let (_, x_mod) = x.div_rem_u64(m);
            let inv = if skip.is_none() {
                schedule.garner_inv(i)? as u64
            } else {
                let (_, prod_mod) = prod.div_rem_u64(m);
                baseline_mod_inverse_i128(prod_mod as i128, m as i128)? as u64
            };
            let diff = if r >= x_mod { r - x_mod } else { r + m - x_mod };
            let v = (diff * inv) % m;
            if v != 0 {
                let term = prod
                    .checked_mul_u64(v)
                    .ok_or(Error::Invalid("baseline overflow"))?;
                x = x
                    .checked_add(term)
                    .ok_or(Error::Invalid("baseline overflow"))?;
            }
            prod = prod
                .checked_mul_u64(m)
                .ok_or(Error::Invalid("baseline overflow"))?;
        }
    }
    let two_x = x
        .checked_shl(1)
        .ok_or(Error::Invalid("baseline overflow"))?;
    if two_x > prod {
        Ok((true, prod.checked_sub(x).unwrap(), prod))
    } else {
        Ok((false, x, prod))
    }
}

fn baseline_crt_reconstruct_f64_matrix(
    schedule: &OzakiSchedule,
    c_slices: &[i8],
    prefix_len: usize,
    m: usize,
    n: usize,
    row_shifts: &[i32],
    col_shifts: &[i32],
    c_out: &mut [f64],
) -> Result<(), Error> {
    let elems = m * n;
    let mut r_buf = [0i8; MAX_MODULI];
    for i in 0..m {
        for j in 0..n {
            let idx = i * n + j;
            for s in 0..prefix_len {
                r_buf[s] = c_slices[s * elems + idx];
            }
            let (is_neg, abs_val, _) =
                baseline_garner_reconstruct_centered(schedule, &r_buf[..prefix_len], prefix_len, None)?;
            c_out[idx] = u256_to_f64_scaled(is_neg, abs_val, row_shifts[i].saturating_add(col_shifts[j]));
        }
    }
    Ok(())
}

fn baseline_rrns_reconstruct_f64_matrix(
    schedule: &OzakiSchedule,
    c_slices: &[i8],
    m: usize,
    n: usize,
    row_shifts: &[i32],
    col_shifts: &[i32],
    c_out: &mut [f64],
) -> Result<(u32, usize), Error> {
    let n_mod = schedule.len();
    let elems = m * n;
    let m_info = schedule.info_product();
    let mut r_buf = [0i8; MAX_MODULI];
    let mut fault_mask = 0u32;
    let mut corrected = 0usize;
    for i in 0..m {
        for j in 0..n {
            let idx = i * n + j;
            for s in 0..n_mod {
                r_buf[s] = c_slices[s * elems + idx];
            }
            let (neg_all, abs_all, _) =
                baseline_garner_reconstruct_centered(schedule, &r_buf[..n_mod], n_mod, None)?;
            let (is_neg, abs_val) = if abs_all.checked_shl(1).is_some_and(|t| t < m_info) {
                (neg_all, abs_all)
            } else {
                let mut found: Option<(bool, U256, usize)> = None;
                for cand in 0..n_mod {
                    let (nc, ac, _) = baseline_garner_reconstruct_centered(
                        schedule,
                        &r_buf[..n_mod],
                        n_mod,
                        Some(cand),
                    )?;
                    if ac.checked_shl(1).is_some_and(|t| t < m_info) {
                        if found.is_some() {
                            return Err(Error::Invalid("ambiguous"));
                        }
                        found = Some((nc, ac, cand));
                    }
                }
                let (nc, ac, cand) = found.ok_or(Error::Invalid("uncorrectable"))?;
                fault_mask |= 1u32 << cand;
                corrected += 1;
                (nc, ac)
            };
            c_out[idx] = u256_to_f64_scaled(is_neg, abs_val, row_shifts[i].saturating_add(col_shifts[j]));
        }
    }
    Ok((fault_mask, corrected))
}

// Deterministic SplitMix64 PRNG so tests and benchmarks are 100% reproducible.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn next_i32(&mut self) -> i32 {
        self.next_u64() as i32
    }
    fn next_i128(&mut self) -> i128 {
        let hi = self.next_u64() as u128;
        let lo = self.next_u64() as u128;
        ((hi << 64) | lo) as i128
    }
    fn next_f64_signed(&mut self) -> f64 {
        // Uniform in [-1.0, 1.0) using 53 bits of entropy.
        let u = (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64));
        2.0 * u - 1.0
    }
    fn gen_centered_i8(&mut self, modulus: u8, len: usize) -> Vec<i8> {
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            let v = self.next_i32();
            out.push(ref_center_mod_i8(v, modulus));
        }
        out
    }
    fn gen_full_i8(&mut self, len: usize) -> Vec<i8> {
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            out.push(self.next_u64() as i8);
        }
        out
    }
}

// ---------------------------------------------------------------------------
// Comprehensive bit-exact correctness tests
// ---------------------------------------------------------------------------

#[test]
fn center_mod_i8_bit_exact_all_moduli_and_extremes() {
    let mut rng = Rng::new(0x02a1_1958_0001);
    let rand_iters = if cfg!(debug_assertions) { 64 } else { 512 };
    for modulus in 1u8..=255u8 {
        let m = modulus as i32;
        let half = m / 2;
        let special = [
            i32::MIN,
            i32::MIN + 1,
            i32::MIN + m,
            i32::MAX,
            i32::MAX - 1,
            i32::MAX - m,
            0,
            1,
            -1,
            2,
            -2,
            half - 1,
            half,
            half + 1,
            -half - 1,
            -half,
            -half + 1,
            m - 1,
            m,
            m + 1,
            -m - 1,
            -m,
            -m + 1,
            127,
            -127,
            128,
            -128,
            255,
            -255,
            256,
            -256,
            m.saturating_mul(100_000),
            (-m).saturating_mul(100_000),
            m.saturating_mul(100_000).saturating_add(half),
            m.saturating_mul(100_000).saturating_add(half + 1),
        ];
        for &v in &special {
            assert_eq!(
                center_mod_i8(v, modulus),
                ref_center_mod_i8(v, modulus),
                "center_mod_i8 mismatch for v={v} m={modulus}"
            );
        }
        for _ in 0..rand_iters {
            let v = rng.next_i32();
            assert_eq!(
                center_mod_i8(v, modulus),
                ref_center_mod_i8(v, modulus),
                "center_mod_i8 random mismatch for v={v} m={modulus}"
            );
        }
    }
}

#[test]
fn center_mod_i128_bit_exact_all_moduli_and_extremes() {
    let mut rng = Rng::new(0x02a1_1958_0002);
    let rand_iters = if cfg!(debug_assertions) { 32 } else { 256 };
    for modulus in 1u8..=255u8 {
        let m = modulus as i128;
        let half = m / 2;
        let special = [
            i128::MIN,
            i128::MIN + 1,
            i128::MIN + m,
            i128::MAX,
            i128::MAX - 1,
            i128::MAX - m,
            0,
            1,
            -1,
            half,
            half + 1,
            -half,
            -half - 1,
            m - 1,
            m,
            m + 1,
            -m,
            i64::MIN as i128,
            i64::MAX as i128,
            -(1i128 << 54),
            1i128 << 54,
            u64::MAX as i128,
            -(u64::MAX as i128),
            1i128 << 64,
            -(1i128 << 64),
            (1i128 << 64) + m,
            (1i128 << 64) - 1,
            -(1i128 << 64) - 1,
            (1i128 << 100) + 12345,
            -(1i128 << 100) - 12345,
        ];
        for &v in &special {
            assert_eq!(
                center_mod_i128(v, modulus),
                ref_center_mod_i128(v, modulus),
                "center_mod_i128 mismatch for v={v} m={modulus}"
            );
        }
        for _ in 0..rand_iters {
            let v = rng.next_i128();
            assert_eq!(
                center_mod_i128(v, modulus),
                ref_center_mod_i128(v, modulus),
                "center_mod_i128 random mismatch for v={v} m={modulus}"
            );
            let v64 = rng.next_u64() as i64 as i128;
            assert_eq!(
                center_mod_i128(v64, modulus),
                ref_center_mod_i128(v64, modulus),
                "center_mod_i128 i64 mismatch for v={v64} m={modulus}"
            );
        }
    }
}

#[test]
fn gemm_bit_exact_all_moduli_2_to_255() {
    let mut rng = Rng::new(0x02a1_1958_0003);
    let shapes = [
        (1, 1, 1),
        (2, 3, 5),
        (3, 5, 17),
        (4, 4, 16),
        (5, 7, 33),
        (7, 17, 65),
        (11, 19, 129),
        (13, 15, 257),
    ];

    for modulus in 2u8..=255u8 {
        let (m, n, k) = shapes[(modulus as usize) % shapes.len()];
        let a = rng.gen_centered_i8(modulus, m * k);
        let b = rng.gen_centered_i8(modulus, k * n);
        let mut c_got = vec![0x55i8; m * n];
        let mut c_ref = vec![-0x55i8; m * n];
        int8_mod_gemm_slice(modulus, m, n, k, &a, &b, &mut c_got).unwrap();
        ref_int8_mod_gemm_slice(modulus, m, n, k, &a, &b, &mut c_ref).unwrap();
        assert_eq!(
            c_got, c_ref,
            "centered GEMM mismatch for modulus={modulus} shape={m}x{n}x{k}"
        );

        let a_full = rng.gen_full_i8(m * k);
        let b_full = rng.gen_full_i8(k * n);
        int8_mod_gemm_slice(modulus, m, n, k, &a_full, &b_full, &mut c_got).unwrap();
        ref_int8_mod_gemm_slice(modulus, m, n, k, &a_full, &b_full, &mut c_ref).unwrap();
        assert_eq!(
            c_got, c_ref,
            "full-i8 GEMM mismatch for modulus={modulus} shape={m}x{n}x{k}"
        );
    }
}

#[test]
fn gemm_bit_exact_blocked_and_non_aligned_shapes() {
    let mut rng = Rng::new(0x02a1_1958_0004);
    let moduli = [2u8, 3, 127, 128, 129, 241, 251, 253, 254, 255];
    let shapes: &[(usize, usize, usize)] = if cfg!(debug_assertions) {
        &[
            (1, 17, 259),
            (2, 33, 257),
            (3, 19, 255),
            (5, 1, 260),
            (33, 35, 65),
        ]
    } else {
        &[
            (1, 17, 259),
            (2, 33, 257),
            (3, 19, 255),
            (4, 32, 256),
            (5, 1, 515),
            (64, 64, 64),
            (65, 33, 260),
            (73, 117, 95),
        ]
    };

    for &(m, n, k) in shapes {
        for &modulus in &moduli {
            let a = rng.gen_centered_i8(modulus, m * k);
            let b = rng.gen_centered_i8(modulus, k * n);
            let mut c_got = vec![0i8; m * n];
            let mut c_ref = vec![0i8; m * n];
            int8_mod_gemm_slice(modulus, m, n, k, &a, &b, &mut c_got).unwrap();
            ref_int8_mod_gemm_slice(modulus, m, n, k, &a, &b, &mut c_ref).unwrap();
            assert_eq!(
                c_got, c_ref,
                "blocked GEMM mismatch for modulus={modulus} shape={m}x{n}x{k}"
            );
        }
    }
}

#[test]
fn gemm_edge_cases_and_k_131072_adversarial() {
    for &bad_m in &[0u8, 1u8] {
        assert!(int8_mod_gemm_slice(bad_m, 0, 0, 0, &[], &[], &mut []).is_err());
        assert!(int8_mod_gemm_slice(bad_m, 2, 2, 2, &[0; 4], &[0; 4], &mut [0; 4]).is_err());
    }

    // Zero dimensions: 0x0, 0xN, Mx0, K=0.
    assert!(int8_mod_gemm_slice(251, 0, 0, 0, &[], &[], &mut []).is_ok());
    assert!(int8_mod_gemm_slice(251, 0, 7, 13, &[], &[1; 91], &mut []).is_ok());
    assert!(int8_mod_gemm_slice(251, 7, 0, 13, &[1; 91], &[], &mut []).is_ok());
    let mut c_zero = vec![77i8; 21];
    int8_mod_gemm_slice(251, 3, 7, 0, &[], &[], &mut c_zero).unwrap();
    assert_eq!(c_zero, vec![0i8; 21]);

    // Buffer too small & dim overflow.
    assert!(matches!(
        int8_mod_gemm_slice(251, 4, 4, 4, &[0; 15], &[0; 16], &mut [0; 16]),
        Err(Error::BufferTooSmall { need: 16, have: 15 })
    ));
    assert!(matches!(
        int8_mod_gemm_slice(251, 4, 4, 4, &[0; 16], &[0; 15], &mut [0; 16]),
        Err(Error::BufferTooSmall { need: 16, have: 15 })
    ));
    assert!(matches!(
        int8_mod_gemm_slice(251, 4, 4, 4, &[0; 16], &[0; 16], &mut [0; 15]),
        Err(Error::BufferTooSmall { need: 16, have: 15 })
    ));
    assert!(int8_mod_gemm_slice(251, usize::MAX, 2, 1, &[], &[], &mut []).is_err());

    // k exceeding IMMA bound: for m=255 (r_bound=127), max k is 133_144.
    assert!(int8_mod_gemm_slice(255, 0, 0, 133_145, &[], &[], &mut []).is_err());

    // Zero-slice early exit at k > SAFE_ANY_I8_K.
    {
        let k = 131_072usize;
        let zeros = vec![0i8; k];
        let ones = vec![127i8; k];
        let mut c_out = [99i8; 1];
        int8_mod_gemm_slice(255, 1, 1, k, &zeros, &ones, &mut c_out).unwrap();
        assert_eq!(c_out[0], 0);
        c_out[0] = 99;
        int8_mod_gemm_slice(255, 1, 1, k, &ones, &zeros, &mut c_out).unwrap();
        assert_eq!(c_out[0], 0);
    }

    // i8::MIN (-128) heavy stress across all micro-kernel paths.
    for &(m, n, k) in &[(1, 1, 513), (2, 5, 300), (3, 7, 257), (5, 19, 129)] {
        let a = vec![i8::MIN; m * k];
        let b: Vec<i8> = (0..(k * n))
            .map(|idx| if idx % 3 == 0 { i8::MIN } else { i8::MAX })
            .collect();
        for &modulus in &[2u8, 127, 128, 129, 251, 254, 255] {
            let mut c_got = vec![0i8; m * n];
            let mut c_ref = vec![0i8; m * n];
            int8_mod_gemm_slice(modulus, m, n, k, &a, &b, &mut c_got).unwrap();
            ref_int8_mod_gemm_slice(modulus, m, n, k, &a, &b, &mut c_ref).unwrap();
            assert_eq!(c_got, c_ref, "i8::MIN stress mismatch m={modulus}");
        }
    }

    // Exact SAFE_ANY_I8_K = 131_071 boundary with ALL i8::MIN (-128).
    {
        let k = 131_071usize;
        let a = vec![i8::MIN; k];
        let b = vec![i8::MIN; k];
        for &modulus in &[2u8, 128, 251, 254, 255] {
            let mut c_got = [0i8; 1];
            let mut c_ref = [0i8; 1];
            int8_mod_gemm_slice(modulus, 1, 1, k, &a, &b, &mut c_got).unwrap();
            ref_int8_mod_gemm_slice(modulus, 1, 1, k, &a, &b, &mut c_ref).unwrap();
            assert_eq!(c_got, c_ref, "k=131071 all-i8::MIN mismatch m={modulus}");
        }
    }

    // k = 131_072 valid centered residues, valid mixed, sparse i8::MIN, and adversarial overflow.
    {
        let k = 131_072usize;
        let a = vec![127i8; 2 * k];
        let b: Vec<i8> = (0..(k * 2))
            .map(|idx| if idx & 1 == 0 { 127 } else { -127 })
            .collect();
        let mut c_got = [0i8; 4];
        let mut c_ref = [0i8; 4];
        int8_mod_gemm_slice(255, 2, 2, k, &a, &b, &mut c_got).unwrap();
        ref_int8_mod_gemm_slice(255, 2, 2, k, &a, &b, &mut c_ref).unwrap();
        assert_eq!(c_got, c_ref);

        let a_min = vec![i8::MIN; k];
        let b_max = vec![127i8; k];
        let mut cg1 = [0i8; 1];
        let mut cr1 = [0i8; 1];
        int8_mod_gemm_slice(255, 1, 1, k, &a_min, &b_max, &mut cg1).unwrap();
        ref_int8_mod_gemm_slice(255, 1, 1, k, &a_min, &b_max, &mut cr1).unwrap();
        assert_eq!(cg1, cr1);

        let mut a_sp = vec![0i8; k];
        let mut b_sp = vec![0i8; k];
        a_sp[0] = i8::MIN;
        b_sp[0] = i8::MIN;
        a_sp[k - 1] = -17;
        b_sp[k - 1] = 29;
        int8_mod_gemm_slice(251, 1, 1, k, &a_sp, &b_sp, &mut cg1).unwrap();
        ref_int8_mod_gemm_slice(251, 1, 1, k, &a_sp, &b_sp, &mut cr1).unwrap();
        assert_eq!(cg1, cr1);

        let b_min = vec![i8::MIN; k];
        assert!(int8_mod_gemm_slice(255, 1, 1, k, &a_min, &b_min, &mut cg1).is_err());
        assert!(ref_int8_mod_gemm_slice(255, 1, 1, k, &a_min, &b_min, &mut cr1).is_err());
    }

    // k = 131_073 intermediate partial-sum overflow must still error.
    {
        let k = 131_073usize;
        let a = vec![i8::MIN; k];
        let mut b = vec![i8::MIN; k];
        b[k - 1] = 127;
        let mut cg1 = [0i8; 1];
        let mut cr1 = [0i8; 1];
        assert!(int8_mod_gemm_slice(255, 1, 1, k, &a, &b, &mut cg1).is_err());
        assert!(ref_int8_mod_gemm_slice(255, 1, 1, k, &a, &b, &mut cr1).is_err());
    }
}

#[test]
fn direct_crt_and_rrns_bit_exact_parity_all_prefix_lengths_1_to_20() {
    let mut rng = Rng::new(0x02a1_1958_0010);

    // Full 20-modulus schedule covering all Direct CRT tiers:
    // p = 1..=12 (2-limb base-2^51), p = 13..=16 (3-limb i128), p = 17..=20 (3-limb U256).
    let mods20: [u8; 20] = [
        254, 253, 251, 249, 247, 241, 239, 235, 233, 229, 227, 223, 217, 211, 199, 197, 193, 191,
        181, 179,
    ];
    let sched20 = OzakiSchedule::from_moduli(&mods20, 64, 0).unwrap();

    // Also test an even-modulus tiny schedule (`[2, 3, 5, 7]` descending) for midpoint `M/2` parity.
    let sched_tiny = OzakiSchedule::from_moduli(&[7, 5, 3, 2], 64, 0).unwrap();

    // Non-aligned shape > 16 elements to hit DirectCrtPlan + tile tail + row loop.
    let (m, n) = (5usize, 19usize);
    let elems = m * n;
    let row_shifts: Vec<i32> = (0..m).map(|i| 40 + (i as i32) * 3).collect();
    let col_shifts: Vec<i32> = (0..n).map(|j| 45 - (j as i32) * 2).collect();

    for p in 1..=20usize {
        // Test BOTH centered residues AND arbitrary full-range unreduced i8 (including i8::MIN).
        let mut c_slices = vec![0i8; p * elems];
        for s in 0..p {
            let mod_s = mods20[s];
            for idx in 0..elems {
                c_slices[s * elems + idx] = if idx % 5 == 0 {
                    rng.next_u64() as i8 // unreduced full i8
                } else {
                    ref_center_mod_i8(rng.next_i32(), mod_s)
                };
            }
        }
        // Inject exact 0, +1, -1, and exact M/2 & -(M-1)/2 boundary values into lanes 0..5.
        let m_pref = sched20.prefix_product(p).unwrap();
        let half_pos = m_pref.shr(1);
        let half_neg = m_pref.checked_sub(U256::ONE).unwrap().shr(1);
        let boundary_vals: [(bool, U256); 5] = [
            (false, U256::ZERO),
            (false, U256::ONE),
            (true, U256::ONE),
            (false, half_pos),
            (true, half_neg),
        ];
        for (idx, &(is_neg, mag)) in boundary_vals.iter().enumerate() {
            for s in 0..p {
                let ms = mods20[s] as u64;
                let (_, r_mag) = mag.div_rem_u64(ms);
                let r = if is_neg && r_mag != 0 {
                    ms - r_mag
                } else {
                    r_mag
                };
                c_slices[s * elems + idx] = ref_center_mod_i8(r as i32, mods20[s]);
            }
        }

        let mut c_opt = vec![0.0f64; elems];
        let mut c_base = vec![0.0f64; elems];
        crt_reconstruct_f64_matrix(
            &sched20,
            &c_slices,
            p,
            m,
            n,
            64,
            &row_shifts,
            &col_shifts,
            &mut c_opt,
        )
        .unwrap();
        baseline_crt_reconstruct_f64_matrix(
            &sched20,
            &c_slices,
            p,
            m,
            n,
            &row_shifts,
            &col_shifts,
            &mut c_base,
        )
        .unwrap();

        for idx in 0..elems {
            assert_eq!(
                c_opt[idx].to_bits(),
                c_base[idx].to_bits(),
                "Direct CRT vs baseline Garner mismatch at p={p} idx={idx}: opt={} base={}",
                c_opt[idx],
                c_base[idx]
            );
        }
    }

    // Tiny schedule [7, 5, 3, 2]: exhaustively verify all 210 residues mod 210!
    {
        let n_mod = sched_tiny.len();
        let elems_tiny = 210usize;
        let mut c_slices = vec![0i8; n_mod * elems_tiny];
        for x in 0..elems_tiny {
            for s in 0..n_mod {
                let ms = sched_tiny.moduli()[s];
                c_slices[s * elems_tiny + x] = ref_center_mod_i8(x as i32, ms);
            }
        }
        let rsh = [0i32; 1];
        let csh = [0i32; 210];
        let mut c_opt = vec![0.0f64; elems_tiny];
        let mut c_base = vec![0.0f64; elems_tiny];
        crt_reconstruct_f64_matrix(
            &sched_tiny,
            &c_slices,
            n_mod,
            1,
            elems_tiny,
            1,
            &rsh,
            &csh,
            &mut c_opt,
        )
        .unwrap();
        baseline_crt_reconstruct_f64_matrix(
            &sched_tiny,
            &c_slices,
            n_mod,
            1,
            elems_tiny,
            &rsh,
            &csh,
            &mut c_base,
        )
        .unwrap();
        for x in 0..elems_tiny {
            assert_eq!(c_opt[x].to_bits(), c_base[x].to_bits(), "mod 210 mismatch at x={x}");
        }
    }

    // RRNS bit-exact parity across ALL slices (clean + every single-fault index 0..n_mod).
    {
        let sched_rrns = solve_int8_schedule_rrns(FP64_MANTISSA_BITS, 64, 2).unwrap();
        let n_mod = sched_rrns.len();
        let (rm, rn, rk) = (9usize, 13usize, 11usize);
        let a: Vec<f64> = (0..(rm * rk)).map(|_| rng.next_f64_signed() * 10.0).collect();
        let b: Vec<f64> = (0..(rk * rn)).map(|_| rng.next_f64_signed() * 10.0).collect();
        let mut rsh = vec![0i32; rm];
        let mut csh = vec![0i32; rn];
        compute_row_shifts_f64(&a, rm, rk, FP64_MANTISSA_BITS, &mut rsh).unwrap();
        compute_col_shifts_f64(&b, rk, rn, FP64_MANTISSA_BITS, &mut csh).unwrap();
        let mut a_sl = vec![0i8; n_mod * rm * rk];
        let mut b_sl = vec![0i8; n_mod * rk * rn];
        let mut c_sl = vec![0i8; n_mod * rm * rn];
        encode_f64_row_scaled_slices(&sched_rrns, n_mod, &a, rm, rk, &rsh, &mut a_sl).unwrap();
        encode_f64_col_scaled_slices(&sched_rrns, n_mod, &b, rk, rn, &csh, &mut b_sl).unwrap();
        int8_mod_gemm(&sched_rrns, n_mod, rm, rn, rk, &a_sl, &b_sl, &mut c_sl).unwrap();

        // Clean parity
        let mut out_opt = vec![0.0f64; rm * rn];
        let mut out_base = vec![0.0f64; rm * rn];
        let sum_opt = rrns_reconstruct_f64_matrix(
            &sched_rrns,
            &c_sl,
            rm,
            rn,
            rk as u32,
            &rsh,
            &csh,
            &mut out_opt,
        )
        .unwrap();
        let (base_mask, base_corr) = baseline_rrns_reconstruct_f64_matrix(
            &sched_rrns,
            &c_sl,
            rm,
            rn,
            &rsh,
            &csh,
            &mut out_base,
        )
        .unwrap();
        assert_eq!(sum_opt.fault_mask, 0);
        assert_eq!(sum_opt.corrected_elements, 0);
        assert_eq!(base_mask, 0);
        assert_eq!(base_corr, 0);
        for idx in 0..(rm * rn) {
            assert_eq!(out_opt[idx].to_bits(), out_base[idx].to_bits());
        }

        // Single-fault parity on check, info, and tail moduli (all indices in release, subset in debug).
        let indices: Vec<usize> = if cfg!(debug_assertions) {
            vec![0, 1, 2, n_mod / 2, n_mod - 1]
        } else {
            (0..n_mod).collect()
        };
        let elems_r = rm * rn;
        for bad in indices {
            let mut c_bad = c_sl.clone();
            let mb = sched_rrns.moduli()[bad];
            for idx in 0..elems_r {
                c_bad[bad * elems_r + idx] =
                    center_mod_i8((c_bad[bad * elems_r + idx] as i32) + 23, mb);
            }
            let sum_opt = rrns_reconstruct_f64_matrix(
                &sched_rrns,
                &c_bad,
                rm,
                rn,
                rk as u32,
                &rsh,
                &csh,
                &mut out_opt,
            )
            .unwrap();
            let (base_mask, base_corr) = baseline_rrns_reconstruct_f64_matrix(
                &sched_rrns,
                &c_bad,
                rm,
                rn,
                &rsh,
                &csh,
                &mut out_base,
            )
            .unwrap();
            assert_eq!(sum_opt.fault_mask, base_mask);
            assert_eq!(sum_opt.corrected_elements, base_corr);
            assert_eq!(sum_opt.fault_mask, 1u32 << bad);
            for idx in 0..elems_r {
                assert_eq!(out_opt[idx].to_bits(), out_base[idx].to_bits());
            }
        }
    }
}

#[test]
fn edge_cases_nan_inf_subnormal_cancellation_zero_and_mismatch_errors() {
    let sched = solve_int8_schedule(FP64_MANTISSA_BITS, 64).unwrap();
    let n_mod = sched.len();

    // 1. NaN / +Inf / -Inf rejected cleanly across all shift and encode APIs.
    for &bad in &[f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut sh = [0i32; 2];
        assert!(compute_row_shifts_f64(&[1.0, bad, 2.0, 3.0], 2, 2, 53, &mut sh).is_err());
        assert!(compute_col_shifts_f64(&[1.0, 2.0, bad, 3.0], 2, 2, 53, &mut sh).is_err());
        assert!(compute_global_shift_f64(&[1.0, bad], 53).is_err());
        assert!(f64_to_scaled_i128(bad, 10).is_err());
        let mut sl = vec![0i8; n_mod * 4];
        assert!(encode_f64_row_scaled_slices(&sched, n_mod, &[1.0, bad, 2.0, 3.0], 2, 2, &[0, 0], &mut sl).is_err());
        assert!(encode_f64_col_scaled_slices(&sched, n_mod, &[1.0, 2.0, bad, 3.0], 2, 2, &[0, 0], &mut sl).is_err());
        assert!(encode_f64_global_scaled_slices(&sched, n_mod, &[1.0, bad], 0, &mut sl).is_err());
    }

    // 2. Zero matrices & -0.0 & 0x0 / 1x1 dimensions.
    {
        let mut sh = [99i32; 2];
        compute_row_shifts_f64(&[], 0, 0, 53, &mut []).unwrap();
        compute_col_shifts_f64(&[], 0, 0, 53, &mut []).unwrap();
        compute_col_shifts_f64(&[], 0, 2, 53, &mut sh).unwrap();
        assert_eq!(sh, [0, 0]);
        assert_eq!(compute_global_shift_f64(&[0.0, -0.0], 53).unwrap(), 0);

        let zeros_a = [0.0f64, -0.0, 0.0, -0.0];
        let zeros_b = [-0.0f64, 0.0, -0.0, 0.0];
        let mut rsh = [0i32; 2];
        let mut csh = [0i32; 2];
        compute_row_shifts_f64(&zeros_a, 2, 2, 53, &mut rsh).unwrap();
        compute_col_shifts_f64(&zeros_b, 2, 2, 53, &mut csh).unwrap();
        assert_eq!(rsh, [0, 0]);
        assert_eq!(csh, [0, 0]);
        let mut a_sl = vec![7i8; n_mod * 4];
        let mut b_sl = vec![7i8; n_mod * 4];
        let mut c_sl = vec![7i8; n_mod * 4];
        encode_f64_row_scaled_slices(&sched, n_mod, &zeros_a, 2, 2, &rsh, &mut a_sl).unwrap();
        encode_f64_col_scaled_slices(&sched, n_mod, &zeros_b, 2, 2, &csh, &mut b_sl).unwrap();
        int8_mod_gemm(&sched, n_mod, 2, 2, 2, &a_sl, &b_sl, &mut c_sl).unwrap();
        let mut c_out = [1.0f64; 4];
        crt_reconstruct_f64_matrix(&sched, &c_sl, n_mod, 2, 2, 2, &rsh, &csh, &mut c_out).unwrap();
        assert_eq!(c_out, [0.0; 4]);

        // 0x0 CRT & RRNS matrix calls return cleanly (no panic).
        crt_reconstruct_f64_matrix(&sched, &[], n_mod, 0, 0, 1, &[], &[], &mut []).unwrap();
        let sched_rrns = solve_int8_schedule_rrns(FP32_MANTISSA_BITS, 64, 2).unwrap();
        let sum0 = rrns_reconstruct_f64_matrix(&sched_rrns, &[], 0, 0, 1, &[], &[], &mut []).unwrap();
        assert_eq!(sum0.corrected_elements, 0);
        // Non-RRNS schedule rejected even for 0x0.
        assert!(rrns_reconstruct_f64_matrix(&sched, &[], 0, 0, 1, &[], &[], &mut []).is_err());
    }

    // 3. 1x1 matrix and subnormal inputs (including smallest positive subnormal f64::from_bits(1)).
    {
        let tiny = f64::from_bits(1); // 2^-1074
        let a = [tiny];
        let b = [4.0f64];
        let mut rsh = [0i32; 1];
        let mut csh = [0i32; 1];
        compute_row_shifts_f64(&a, 1, 1, FP64_MANTISSA_BITS, &mut rsh).unwrap();
        compute_col_shifts_f64(&b, 1, 1, FP64_MANTISSA_BITS, &mut csh).unwrap();
        let mut a_sl = vec![0i8; n_mod];
        let mut b_sl = vec![0i8; n_mod];
        let mut c_sl = vec![0i8; n_mod];
        encode_f64_row_scaled_slices(&sched, n_mod, &a, 1, 1, &rsh, &mut a_sl).unwrap();
        encode_f64_col_scaled_slices(&sched, n_mod, &b, 1, 1, &csh, &mut b_sl).unwrap();
        int8_mod_gemm(&sched, n_mod, 1, 1, 1, &a_sl, &b_sl, &mut c_sl).unwrap();
        let mut c_out = [0.0f64; 1];
        crt_reconstruct_f64_matrix(&sched, &c_sl, n_mod, 1, 1, 1, &rsh, &csh, &mut c_out).unwrap();
        assert_eq!(c_out[0].to_bits(), (tiny * 4.0).to_bits());
    }

    // 4. Ill-conditioned cancellation: exact integer/dyadic sum where big terms cancel!
    // Dot product of [2^25, 1.0, -2^25, 0.5] . [2^25, 1.0, 2^25, 2.0] = 2^50 + 1 - 2^50 + 1 = 2.0!
    // Exact in Ozaki Scheme II because every scaled operand is represented with 53-bit precision
    // and accumulated exactly in RNS (no intermediate float rounding!).
    {
        let a = [33_554_432.0f64, 1.0, -33_554_432.0, 0.5];
        let b = [33_554_432.0f64, 1.0, 33_554_432.0, 2.0];
        let mut rsh = [0i32; 1];
        let mut csh = [0i32; 1];
        compute_row_shifts_f64(&a, 1, 4, FP64_MANTISSA_BITS, &mut rsh).unwrap();
        compute_col_shifts_f64(&b, 4, 1, FP64_MANTISSA_BITS, &mut csh).unwrap();
        let mut a_sl = vec![0i8; n_mod * 4];
        let mut b_sl = vec![0i8; n_mod * 4];
        let mut c_sl = vec![0i8; n_mod];
        encode_f64_row_scaled_slices(&sched, n_mod, &a, 1, 4, &rsh, &mut a_sl).unwrap();
        encode_f64_col_scaled_slices(&sched, n_mod, &b, 4, 1, &csh, &mut b_sl).unwrap();
        int8_mod_gemm(&sched, n_mod, 1, 1, 4, &a_sl, &b_sl, &mut c_sl).unwrap();
        let mut c_out = [0.0f64; 1];
        crt_reconstruct_f64_matrix(&sched, &c_sl, n_mod, 1, 1, 4, &rsh, &csh, &mut c_out).unwrap();
        assert_eq!(c_out[0], 2.0, "exact cancellation failed: got {}", c_out[0]);
    }

    // 5. Dimension-mismatch & buffer-too-small errors (never panic).
    {
        // int8_mod_gemm short buffers return Err(BufferTooSmall), not index panic.
        assert!(matches!(
            int8_mod_gemm(&sched, 2, 2, 2, 2, &[0; 7], &[0; 8], &mut [0; 8]),
            Err(Error::BufferTooSmall { need: 8, have: 7 })
        ));
        assert!(matches!(
            int8_mod_gemm(&sched, 2, 2, 2, 2, &[0; 8], &[0; 7], &mut [0; 8]),
            Err(Error::BufferTooSmall { need: 8, have: 7 })
        ));
        assert!(matches!(
            int8_mod_gemm(&sched, 2, 2, 2, 2, &[0; 8], &[0; 8], &mut [0; 7]),
            Err(Error::BufferTooSmall { need: 8, have: 7 })
        ));
        // k > schedule.k_max (including k > u32::MAX on 64-bit) must error cleanly!
        assert!(int8_mod_gemm(&sched, 1, 0, 0, 65, &[], &[], &mut []).is_err());
        #[cfg(target_pointer_width = "64")]
        assert!(int8_mod_gemm(&sched, 1, 0, 0, (1usize << 32) + 1, &[], &[], &mut []).is_err());

        // compute_row_shifts_f64 / compute_col_shifts_f64 accurate BufferTooSmall & overflow errors.
        assert!(matches!(
            compute_row_shifts_f64(&[0.0; 3], 2, 2, 53, &mut [0; 2]),
            Err(Error::BufferTooSmall { need: 4, have: 3 })
        ));
        assert!(matches!(
            compute_row_shifts_f64(&[0.0; 4], 2, 2, 53, &mut [0; 1]),
            Err(Error::BufferTooSmall { need: 2, have: 1 })
        ));
        assert!(matches!(
            compute_row_shifts_f64(&[], usize::MAX, 2, 53, &mut []),
            Err(Error::Invalid(_))
        ));
        assert!(matches!(
            compute_col_shifts_f64(&[0.0; 3], 2, 2, 53, &mut [0; 2]),
            Err(Error::BufferTooSmall { need: 4, have: 3 })
        ));
        assert!(matches!(
            compute_col_shifts_f64(&[0.0; 4], 2, 2, 53, &mut [0; 1]),
            Err(Error::BufferTooSmall { need: 2, have: 1 })
        ));
        assert!(matches!(
            compute_col_shifts_f64(&[], usize::MAX, 2, 53, &mut []),
            Err(Error::Invalid(_))
        ));

        // crt_reconstruct_f64_matrix short row_shifts / col_shifts / c_out.
        let c_sl = vec![0i8; n_mod * 4];
        assert!(matches!(
            crt_reconstruct_f64_matrix(&sched, &c_sl, n_mod, 2, 2, 2, &[0; 1], &[0; 2], &mut [0.0; 4]),
            Err(Error::BufferTooSmall { need: 2, have: 1 })
        ));
        assert!(matches!(
            crt_reconstruct_f64_matrix(&sched, &c_sl, n_mod, 2, 2, 2, &[0; 2], &[0; 1], &mut [0.0; 4]),
            Err(Error::BufferTooSmall { need: 2, have: 1 })
        ));
        assert!(matches!(
            crt_reconstruct_f64_matrix(&sched, &c_sl, n_mod, 2, 2, 2, &[0; 2], &[0; 2], &mut [0.0; 3]),
            Err(Error::BufferTooSmall { need: 4, have: 3 })
        ));
    }

    // 6. Extreme shift_sum in u256_to_f64_scaled & U256::checked_shl never panic (no overflow).
    assert_eq!(U256::ONE.checked_shl(u32::MAX), None);
    assert_eq!(U256::ONE.checked_shl(256), None);
    assert_eq!(U256::ZERO.checked_shl(u32::MAX), Some(U256::ZERO));
    assert!(u256_to_f64_scaled(false, U256::ONE, i32::MIN).is_infinite());
    assert!(u256_to_f64_scaled(true, U256::ONE, i32::MIN).is_infinite());
    assert_eq!(u256_to_f64_scaled(false, U256::ONE, i32::MAX), 0.0);
    assert_eq!(u256_to_f64_scaled(true, U256::ONE, i32::MAX).to_bits(), 1u64 << 63);
    // Exact drop == 128 subnormal tie-to-even check:
    let two_127 = U256::from_u128(1u128 << 127);
    assert_eq!(u256_to_f64_scaled(false, two_127, 1202), 0.0);
    let two_127_p1 = U256::from_u128((1u128 << 127) + 1);
    assert_eq!(u256_to_f64_scaled(false, two_127_p1, 1202).to_bits(), 1);
}

#[test]
fn encode_and_garner_crt_bit_exact_round_trips() {
    let mut rng = Rng::new(0x02a1_1958_0005);

    let sched_fp64 = solve_int8_schedule(FP64_MANTISSA_BITS, 512).unwrap();
    let sched_rrns = solve_int8_schedule_rrns(FP64_MANTISSA_BITS, 64, 2).unwrap();
    let sched_small =
        OzakiSchedule::from_moduli(&[129, 128, 127, 125, 121, 113, 109], 64, 0).unwrap();

    // 1. encode_i128_slices vs ref_center_mod_i128 + crt_reconstruct_i128 (all 3 tile tiers).
    let n_vals = 192usize;
    let mut vals = Vec::with_capacity(n_vals);
    vals.push(0i128);
    vals.push(1i128);
    vals.push(-1i128);
    vals.push(1i128 << 54);
    vals.push(-(1i128 << 54));
    vals.push((1i128 << 54) + 1);
    vals.push(-(1i128 << 54) - 1);
    vals.push(i64::MAX as i128);
    vals.push(i64::MIN as i128);
    vals.push(1i128 << 100);
    vals.push(-(1i128 << 100));
    while vals.len() < 64 {
        // Tile 0: <= 2^54 fast path
        vals.push(rng.next_i128() >> 75);
    }
    while vals.len() < 128 {
        // Tile 1: full i64 fast path (includes values > 2^54)
        vals.push(rng.next_u64() as i64 as i128);
    }
    while vals.len() < n_vals {
        // Tile 2: full i128 path (within ~116-bit dynamic range)
        vals.push(rng.next_i128() >> 12);
    }

    let n_mod = sched_fp64.len();
    let mut slices = vec![0i8; n_mod * n_vals];
    encode_i128_slices(&sched_fp64, n_mod, &vals, &mut slices).unwrap();
    for s in 0..n_mod {
        let m = sched_fp64.moduli()[s];
        for (idx, &v) in vals.iter().enumerate() {
            assert_eq!(slices[s * n_vals + idx], ref_center_mod_i128(v, m));
        }
    }
    let mut r_buf = [0i8; MAX_MODULI];
    for (idx, &v) in vals.iter().enumerate() {
        for s in 0..n_mod {
            r_buf[s] = slices[s * n_vals + idx];
        }
        let rec = crt_reconstruct_i128(&sched_fp64, &r_buf[..n_mod], n_mod).unwrap();
        assert_eq!(rec.value, v, "Garner CRT i128 round-trip failed at idx={idx}");
    }

    // 2. Small-modulus schedule (< 128 and >= 128 mix) with unreduced residues.
    {
        let n_small = sched_small.len();
        let test_val: i128 = -123_456_789_012i128;
        let mut r = [0i8; MAX_MODULI];
        encode_i128_slices(&sched_small, n_small, &[test_val], &mut r).unwrap();
        let rec = crt_reconstruct_i128(&sched_small, &r[..n_small], n_small).unwrap();
        assert_eq!(rec.value, test_val);

        let mut r_unreduced = r;
        if r_unreduced[6] >= 0 {
            r_unreduced[6] = ((r_unreduced[6] as i16) - 109) as i8;
        } else {
            r_unreduced[6] = ((r_unreduced[6] as i16) + 109) as i8;
        }
        let rec2 = crt_reconstruct_i128(&sched_small, &r_unreduced[..n_small], n_small).unwrap();
        assert_eq!(rec2.value, test_val);
    }

    // 3. Full f64 Ozaki pipeline (shifts, encode, gemm, CRT + RRNS) vs baseline & FP64 reference.
    let (m, n, k) = (17usize, 19usize, 23usize);
    let a: Vec<f64> = (0..(m * k))
        .map(|i| {
            let s = if (i & 1) == 0 { 1.0 } else { -1.0 };
            s * (0.25 + ((i * 37 + 11) % 251) as f64 / 113.0)
        })
        .collect();
    let b: Vec<f64> = (0..(k * n))
        .map(|i| {
            let s = if (i % 3) == 0 { -1.0 } else { 1.0 };
            s * (0.5 + ((i * 53 + 7) % 241) as f64 / 97.0)
        })
        .collect();
    let mut c_ref = vec![0.0f64; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut sum = 0.0f64;
            for t in 0..k {
                sum += a[i * k + t] * b[t * n + j];
            }
            c_ref[i * n + j] = sum;
        }
    }

    let mut rsh = vec![0i32; m];
    let mut csh = vec![0i32; n];
    let mut rsh_base = vec![0i32; m];
    let mut csh_base = vec![0i32; n];
    compute_row_shifts_f64(&a, m, k, FP64_MANTISSA_BITS, &mut rsh).unwrap();
    compute_col_shifts_f64(&b, k, n, FP64_MANTISSA_BITS, &mut csh).unwrap();
    baseline_compute_row_shifts_f64(&a, m, k, FP64_MANTISSA_BITS, &mut rsh_base).unwrap();
    baseline_compute_col_shifts_f64(&b, k, n, FP64_MANTISSA_BITS, &mut csh_base).unwrap();
    assert_eq!(rsh, rsh_base);
    assert_eq!(csh, csh_base);

    let n_r = sched_rrns.len();
    let mut a_slices = vec![0i8; n_r * m * k];
    let mut b_slices = vec![0i8; n_r * k * n];
    let mut a_slices_base = vec![0i8; n_r * m * k];
    let mut b_slices_base = vec![0i8; n_r * k * n];
    let mut c_slices = vec![0i8; n_r * m * n];
    encode_f64_row_scaled_slices(&sched_rrns, n_r, &a, m, k, &rsh, &mut a_slices).unwrap();
    encode_f64_col_scaled_slices(&sched_rrns, n_r, &b, k, n, &csh, &mut b_slices).unwrap();
    baseline_encode_f64_row_scaled_slices(&sched_rrns, n_r, &a, m, k, &rsh, &mut a_slices_base)
        .unwrap();
    baseline_encode_f64_col_scaled_slices(&sched_rrns, n_r, &b, k, n, &csh, &mut b_slices_base)
        .unwrap();
    assert_eq!(a_slices, a_slices_base);
    assert_eq!(b_slices, b_slices_base);

    let mut a_global = vec![0i8; n_r * m * k];
    encode_f64_global_scaled_slices(&sched_rrns, n_r, &a, 40, &mut a_global).unwrap();
    let mut a_global_hi = vec![0i8; n_r * m * k];
    // Shift 70 exercises the >i64 fallback path in encode_f64_global_scaled_slices.
    encode_f64_global_scaled_slices(&sched_rrns, n_r, &a, 70, &mut a_global_hi).unwrap();

    int8_mod_gemm(&sched_rrns, n_r, m, n, k, &a_slices, &b_slices, &mut c_slices).unwrap();

    let mut c_out = vec![0.0f64; m * n];
    crt_reconstruct_f64_matrix(
        &sched_rrns,
        &c_slices,
        n_r,
        m,
        n,
        k as u32,
        &rsh,
        &csh,
        &mut c_out,
    )
    .unwrap();
    for idx in 0..(m * n) {
        let rel = (c_out[idx] - c_ref[idx]).abs() / c_ref[idx].abs().max(1e-300);
        assert!(rel < 1e-13, "FP64 CRT mismatch at idx={idx}: rel={rel}");
    }

    // Scalar crt_reconstruct_f64 and rrns_reconstruct_f64 / erasure parity check.
    let mut elem0_res = [0i8; MAX_MODULI];
    for s in 0..n_r {
        elem0_res[s] = c_slices[s * m * n];
    }
    let sc_crt = crt_reconstruct_f64(&sched_rrns, &elem0_res[..n_r], n_r, rsh[0] + csh[0], k as u32)
        .unwrap();
    assert_eq!(sc_crt.value.to_bits(), c_out[0].to_bits());
    let sc_rrns = rrns_reconstruct_f64(&sched_rrns, &elem0_res[..n_r], rsh[0] + csh[0], k as u32)
        .unwrap();
    assert_eq!(sc_rrns.value.to_bits(), c_out[0].to_bits());
    assert_eq!(sc_rrns.status, RrnsFaultStatus::Clean);

    // Corrupt slice 4 and verify RRNS recovers every element bit-identically.
    let mut c_bad = c_slices.clone();
    let elems = m * n;
    for idx in 0..elems {
        c_bad[4 * elems + idx] =
            center_mod_i8((c_bad[4 * elems + idx] as i32) + 19, sched_rrns.moduli()[4]);
    }
    let mut c_rec = vec![0.0f64; m * n];
    let summary = rrns_reconstruct_f64_matrix(
        &sched_rrns,
        &c_bad,
        m,
        n,
        k as u32,
        &rsh,
        &csh,
        &mut c_rec,
    )
    .unwrap();
    assert_eq!(summary.fault_mask, 1u32 << 4);
    assert_eq!(summary.corrected_elements, elems);
    for idx in 0..elems {
        assert_eq!(c_rec[idx].to_bits(), c_out[idx].to_bits());
    }

    // Scalar RRNS fault & erasure parity on i128.
    let val_i128 = -987_654_321_098_765_432_109i128;
    let mut rs = [0i8; MAX_MODULI];
    encode_i128_slices(&sched_rrns, n_r, &[val_i128], &mut rs).unwrap();
    let mut rs_bad = rs;
    rs_bad[7] = center_mod_i8((rs_bad[7] as i32) + 31, sched_rrns.moduli()[7]);
    let rec_bad = rrns_reconstruct_i128(&sched_rrns, &rs_bad[..n_r]).unwrap();
    assert_eq!(rec_bad.value, val_i128);
    assert_eq!(
        rec_bad.status,
        RrnsFaultStatus::CorrectedSingleFault {
            modulus_idx: 7,
            modulus: sched_rrns.moduli()[7]
        }
    );
    let rec_erased = rrns_reconstruct_with_erasure_i128(&sched_rrns, &rs_bad[..n_r], 7).unwrap();
    assert_eq!(rec_erased, val_i128);
}

// ---------------------------------------------------------------------------
// Release benchmark suite (`cargo test --release -- --ignored --nocapture`)
// ---------------------------------------------------------------------------

struct Stats {
    min_ns: f64,
    median_ns: f64,
    p99_ns: f64,
}

fn measure<F: FnMut()>(
    warmup_iters: usize,
    samples: usize,
    iters_per_sample: usize,
    mut f: F,
) -> Stats {
    for _ in 0..warmup_iters {
        f();
    }
    let mut times = Vec::with_capacity(samples);
    for _ in 0..samples {
        let start = Instant::now();
        for _ in 0..iters_per_sample {
            f();
        }
        let elapsed = start.elapsed().as_nanos() as f64 / (iters_per_sample as f64);
        times.push(elapsed);
    }
    times.sort_by(|a, b| a.total_cmp(b));
    let min_ns = times[0];
    let median_ns = times[samples / 2];
    let p99_idx = ((samples as f64 * 0.99).ceil() as usize)
        .saturating_sub(1)
        .min(samples - 1);
    let p99_ns = times[p99_idx];
    Stats {
        min_ns,
        median_ns,
        p99_ns,
    }
}

#[test]
#[ignore]
fn bench_ozaki_gemm_and_rns_helpers() {
    let mut rng = Rng::new(0xBEEF_CAFE_02A1);
    let shapes = [
        (64usize, 64usize, 64usize, 20usize),
        (128, 128, 128, 5),
        (64, 256, 512, 2),
        (73, 117, 95, 10),
    ];
    let moduli = [251u8, 253, 254, 241, 128, 129, 255];

    println!("=== sex-ozaki int8_mod_gemm_slice benchmarks ===");
    println!(
        "{:<16} {:>4} | {:>10} {:>10} {:>10} | {:>8}",
        "shape", "mod", "min(us)", "med(us)", "p99(us)", "GOPS"
    );

    for &(m, n, k, inner_iters) in &shapes {
        for &modulus in &moduli {
            let a = rng.gen_centered_i8(modulus, m * k);
            let b = rng.gen_centered_i8(modulus, k * n);
            let mut c = vec![0i8; m * n];
            let stats = measure(5, 25, inner_iters, || {
                int8_mod_gemm_slice(
                    black_box(modulus),
                    black_box(m),
                    black_box(n),
                    black_box(k),
                    black_box(&a),
                    black_box(&b),
                    black_box(&mut c),
                )
                .unwrap();
                black_box(c[0]);
            });
            let ops = 2.0 * (m as f64) * (n as f64) * (k as f64);
            let gops = ops / stats.median_ns;
            println!(
                "{:<16} {:>4} | {:>10.2} {:>10.2} {:>10.2} | {:>8.2}",
                format!("{m}x{n}x{k}"),
                modulus,
                stats.min_ns / 1e3,
                stats.median_ns / 1e3,
                stats.p99_ns / 1e3,
                gops
            );
        }
    }

    println!("\n=== Paired origin/master baseline vs optimized FP64 Ozaki pipeline ===");
    let sched = solve_int8_schedule(FP64_MANTISSA_BITS, 512).unwrap();
    let n_mod = sched.len();
    let sched_rrns = solve_int8_schedule_rrns(FP64_MANTISSA_BITS, 64, 2).unwrap();
    let n_rrns = sched_rrns.len();

    {
        let (m, n, k) = (64usize, 64usize, 64usize);
        let a: Vec<f64> = (0..(m * k))
            .map(|i| ((i % 97) as f64 - 48.0) * 0.137 + 1.0)
            .collect();
        let b: Vec<f64> = (0..(k * n))
            .map(|i| ((i % 89) as f64 - 44.0) * 0.211 - 0.5)
            .collect();
        let mut rsh = vec![0i32; m];
        let mut csh = vec![0i32; n];

        let st_rsh_base = measure(5, 21, 20, || {
            baseline_compute_row_shifts_f64(black_box(&a), m, k, FP64_MANTISSA_BITS, black_box(&mut rsh))
                .unwrap();
            black_box(rsh[0]);
        });
        let st_rsh_opt = measure(5, 21, 20, || {
            compute_row_shifts_f64(black_box(&a), m, k, FP64_MANTISSA_BITS, black_box(&mut rsh))
                .unwrap();
            black_box(rsh[0]);
        });
        println!(
            "compute_row_shifts[64x64]               | base_med={:>8.2}us opt_med={:>7.2}us ({:>6.2}x)",
            st_rsh_base.median_ns / 1e3,
            st_rsh_opt.median_ns / 1e3,
            st_rsh_base.median_ns / st_rsh_opt.median_ns,
        );

        let st_csh_base = measure(5, 21, 20, || {
            baseline_compute_col_shifts_f64(black_box(&b), k, n, FP64_MANTISSA_BITS, black_box(&mut csh))
                .unwrap();
            black_box(csh[0]);
        });
        let st_csh_opt = measure(5, 21, 20, || {
            compute_col_shifts_f64(black_box(&b), k, n, FP64_MANTISSA_BITS, black_box(&mut csh))
                .unwrap();
            black_box(csh[0]);
        });
        println!(
            "compute_col_shifts[64x64]               | base_med={:>8.2}us opt_med={:>7.2}us ({:>6.2}x)",
            st_csh_base.median_ns / 1e3,
            st_csh_opt.median_ns / 1e3,
            st_csh_base.median_ns / st_csh_opt.median_ns,
        );

        let mut a_slices = vec![0i8; n_mod * m * k];
        let mut b_slices = vec![0i8; n_mod * k * n];
        let mut c_slices = vec![0i8; n_mod * m * n];
        let st_enc_base = measure(3, 15, 4, || {
            baseline_encode_f64_row_scaled_slices(
                black_box(&sched),
                n_mod,
                black_box(&a),
                m,
                k,
                black_box(&rsh),
                black_box(&mut a_slices),
            )
            .unwrap();
            black_box(a_slices[0]);
        });
        let st_enc_opt = measure(5, 21, 4, || {
            encode_f64_row_scaled_slices(
                black_box(&sched),
                n_mod,
                black_box(&a),
                m,
                k,
                black_box(&rsh),
                black_box(&mut a_slices),
            )
            .unwrap();
            black_box(a_slices[0]);
        });
        println!(
            "encode_f64_row_scaled[{}x64x64]         | base_med={:>8.2}us opt_med={:>7.2}us ({:>6.2}x)",
            n_mod,
            st_enc_base.median_ns / 1e3,
            st_enc_opt.median_ns / 1e3,
            st_enc_base.median_ns / st_enc_opt.median_ns,
        );

        encode_f64_col_scaled_slices(&sched, n_mod, &b, k, n, &csh, &mut b_slices).unwrap();
        int8_mod_gemm(&sched, n_mod, m, n, k, &a_slices, &b_slices, &mut c_slices).unwrap();

        let mut c_out_base = vec![0.0f64; m * n];
        let mut c_out_opt = vec![0.0f64; m * n];
        let st_crt_base = measure(2, 11, 2, || {
            baseline_crt_reconstruct_f64_matrix(
                black_box(&sched),
                black_box(&c_slices),
                n_mod,
                m,
                n,
                black_box(&rsh),
                black_box(&csh),
                black_box(&mut c_out_base),
            )
            .unwrap();
            black_box(c_out_base[0]);
        });
        let st_crt_opt = measure(5, 25, 4, || {
            crt_reconstruct_f64_matrix(
                black_box(&sched),
                black_box(&c_slices),
                n_mod,
                m,
                n,
                k as u32,
                black_box(&rsh),
                black_box(&csh),
                black_box(&mut c_out_opt),
            )
            .unwrap();
            black_box(c_out_opt[0]);
        });
        for idx in 0..(m * n) {
            assert_eq!(c_out_opt[idx].to_bits(), c_out_base[idx].to_bits());
        }
        println!(
            "crt_reconstruct_f64_matrix[{}x64x64]    | base_med={:>8.2}us opt_med={:>7.2}us ({:>6.2}x)",
            n_mod,
            st_crt_base.median_ns / 1e3,
            st_crt_opt.median_ns / 1e3,
            st_crt_base.median_ns / st_crt_opt.median_ns,
        );

        // RRNS clean and single-fault recovery (32x32 FP64 matrix).
        let (rm, rn, rk) = (32usize, 32usize, 32usize);
        let ra: Vec<f64> = (0..(rm * rk))
            .map(|i| ((i % 73) as f64 - 36.0) * 0.19 + 0.5)
            .collect();
        let rb: Vec<f64> = (0..(rk * rn))
            .map(|i| ((i % 67) as f64 - 33.0) * 0.23 - 0.25)
            .collect();
        let mut rrsh = vec![0i32; rm];
        let mut rcsh = vec![0i32; rn];
        compute_row_shifts_f64(&ra, rm, rk, FP64_MANTISSA_BITS, &mut rrsh).unwrap();
        compute_col_shifts_f64(&rb, rk, rn, FP64_MANTISSA_BITS, &mut rcsh).unwrap();
        let mut ra_sl = vec![0i8; n_rrns * rm * rk];
        let mut rb_sl = vec![0i8; n_rrns * rk * rn];
        let mut rc_sl = vec![0i8; n_rrns * rm * rn];
        encode_f64_row_scaled_slices(&sched_rrns, n_rrns, &ra, rm, rk, &rrsh, &mut ra_sl).unwrap();
        encode_f64_col_scaled_slices(&sched_rrns, n_rrns, &rb, rk, rn, &rcsh, &mut rb_sl).unwrap();
        int8_mod_gemm(&sched_rrns, n_rrns, rm, rn, rk, &ra_sl, &rb_sl, &mut rc_sl).unwrap();

        let mut rc_bad = rc_sl.clone();
        for idx in 0..(rm * rn) {
            rc_bad[3 * rm * rn + idx] = center_mod_i8(
                (rc_bad[3 * rm * rn + idx] as i32) + 17,
                sched_rrns.moduli()[3],
            );
        }
        let mut rout_base = vec![0.0f64; rm * rn];
        let mut rout_opt = vec![0.0f64; rm * rn];
        let st_rrns_clean_base = measure(2, 11, 2, || {
            baseline_rrns_reconstruct_f64_matrix(
                black_box(&sched_rrns),
                black_box(&rc_sl),
                rm,
                rn,
                black_box(&rrsh),
                black_box(&rcsh),
                black_box(&mut rout_base),
            )
            .unwrap();
            black_box(rout_base[0]);
        });
        let st_rrns_clean_opt = measure(5, 21, 4, || {
            rrns_reconstruct_f64_matrix(
                black_box(&sched_rrns),
                black_box(&rc_sl),
                rm,
                rn,
                rk as u32,
                black_box(&rrsh),
                black_box(&rcsh),
                black_box(&mut rout_opt),
            )
            .unwrap();
            black_box(rout_opt[0]);
        });
        println!(
            "rrns_reconstruct_clean[{}x32x32]        | base_med={:>8.2}us opt_med={:>7.2}us ({:>6.2}x)",
            n_rrns,
            st_rrns_clean_base.median_ns / 1e3,
            st_rrns_clean_opt.median_ns / 1e3,
            st_rrns_clean_base.median_ns / st_rrns_clean_opt.median_ns,
        );

        let st_rrns_fault_base = measure(1, 5, 1, || {
            baseline_rrns_reconstruct_f64_matrix(
                black_box(&sched_rrns),
                black_box(&rc_bad),
                rm,
                rn,
                black_box(&rrsh),
                black_box(&rcsh),
                black_box(&mut rout_base),
            )
            .unwrap();
            black_box(rout_base[0]);
        });
        let st_rrns_fault_opt = measure(3, 15, 2, || {
            rrns_reconstruct_f64_matrix(
                black_box(&sched_rrns),
                black_box(&rc_bad),
                rm,
                rn,
                rk as u32,
                black_box(&rrsh),
                black_box(&rcsh),
                black_box(&mut rout_opt),
            )
            .unwrap();
            black_box(rout_opt[0]);
        });
        for idx in 0..(rm * rn) {
            assert_eq!(rout_opt[idx].to_bits(), rout_base[idx].to_bits());
        }
        println!(
            "rrns_reconstruct_1fault[{}x32x32]       | base_med={:>8.2}us opt_med={:>7.2}us ({:>6.2}x)",
            n_rrns,
            st_rrns_fault_base.median_ns / 1e3,
            st_rrns_fault_opt.median_ns / 1e3,
            st_rrns_fault_base.median_ns / st_rrns_fault_opt.median_ns,
        );

        // Full end-to-end FP64 Ozaki GEMM (64x64x64): shifts + encode A/B + 15x GEMM + CRT.
        let st_e2e_base = measure(2, 11, 1, || {
            baseline_compute_row_shifts_f64(&a, m, k, FP64_MANTISSA_BITS, &mut rsh).unwrap();
            baseline_compute_col_shifts_f64(&b, k, n, FP64_MANTISSA_BITS, &mut csh).unwrap();
            baseline_encode_f64_row_scaled_slices(&sched, n_mod, &a, m, k, &rsh, &mut a_slices)
                .unwrap();
            baseline_encode_f64_col_scaled_slices(&sched, n_mod, &b, k, n, &csh, &mut b_slices)
                .unwrap();
            int8_mod_gemm(&sched, n_mod, m, n, k, &a_slices, &b_slices, &mut c_slices).unwrap();
            baseline_crt_reconstruct_f64_matrix(
                &sched,
                &c_slices,
                n_mod,
                m,
                n,
                &rsh,
                &csh,
                &mut c_out_base,
            )
            .unwrap();
            black_box(c_out_base[0]);
        });
        let st_e2e_opt = measure(5, 21, 2, || {
            compute_row_shifts_f64(&a, m, k, FP64_MANTISSA_BITS, &mut rsh).unwrap();
            compute_col_shifts_f64(&b, k, n, FP64_MANTISSA_BITS, &mut csh).unwrap();
            encode_f64_row_scaled_slices(&sched, n_mod, &a, m, k, &rsh, &mut a_slices).unwrap();
            encode_f64_col_scaled_slices(&sched, n_mod, &b, k, n, &csh, &mut b_slices).unwrap();
            int8_mod_gemm(&sched, n_mod, m, n, k, &a_slices, &b_slices, &mut c_slices).unwrap();
            crt_reconstruct_f64_matrix(
                &sched,
                &c_slices,
                n_mod,
                m,
                n,
                k as u32,
                &rsh,
                &csh,
                &mut c_out_opt,
            )
            .unwrap();
            black_box(c_out_opt[0]);
        });
        for idx in 0..(m * n) {
            assert_eq!(c_out_opt[idx].to_bits(), c_out_base[idx].to_bits());
        }
        println!(
            "end_to_end_fp64_ozaki[64x64x64, {}mod]  | base_med={:>8.2}us opt_med={:>7.2}us ({:>6.2}x)",
            n_mod,
            st_e2e_base.median_ns / 1e3,
            st_e2e_opt.median_ns / 1e3,
            st_e2e_base.median_ns / st_e2e_opt.median_ns,
        );
    }

    println!("\n=== Same-process head-to-head (ref scalar vs opt SDOT, mod=251) ===");
    println!(
        "{:<16} | {:>10} {:>10} | {:>10} {:>10} | {:>9} {:>9}",
        "shape", "ref_min", "ref_med", "opt_min", "opt_med", "min_x", "med_x"
    );
    for &(m, n, k, inner_iters) in &shapes {
        let modulus = 251u8;
        let a = rng.gen_centered_i8(modulus, m * k);
        let b = rng.gen_centered_i8(modulus, k * n);
        let mut c_ref = vec![0i8; m * n];
        let mut c_opt = vec![0i8; m * n];
        let ref_iters = inner_iters.min(2);
        let st_ref = measure(2, 11, ref_iters, || {
            ref_int8_mod_gemm_slice(
                black_box(modulus),
                black_box(m),
                black_box(n),
                black_box(k),
                black_box(&a),
                black_box(&b),
                black_box(&mut c_ref),
            )
            .unwrap();
            black_box(c_ref[0]);
        });
        let st_opt = measure(5, 25, inner_iters, || {
            int8_mod_gemm_slice(
                black_box(modulus),
                black_box(m),
                black_box(n),
                black_box(k),
                black_box(&a),
                black_box(&b),
                black_box(&mut c_opt),
            )
            .unwrap();
            black_box(c_opt[0]);
        });
        assert_eq!(c_ref, c_opt);
        println!(
            "{:<16} | {:>8.2}us {:>8.2}us | {:>8.2}us {:>8.2}us | {:>8.1}x {:>8.1}x",
            format!("{m}x{n}x{k}"),
            st_ref.min_ns / 1e3,
            st_ref.median_ns / 1e3,
            st_opt.min_ns / 1e3,
            st_opt.median_ns / 1e3,
            st_ref.min_ns / st_opt.min_ns,
            st_ref.median_ns / st_opt.median_ns,
        );
    }
}
