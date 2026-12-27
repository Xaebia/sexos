use std::hint::black_box;
use std::time::Instant;

use sex_ozaki::{
    center_mod_i128, center_mod_i8, compute_col_shifts_f64, compute_row_shifts_f64,
    crt_reconstruct_f64_matrix, crt_reconstruct_i128, encode_f64_col_scaled_slices,
    encode_f64_global_scaled_slices, encode_f64_row_scaled_slices, encode_i128_slices,
    int8_mod_gemm, int8_mod_gemm_slice, rrns_reconstruct_f64_matrix, solve_int8_schedule,
    solve_int8_schedule_rrns, Error, OzakiSchedule, FP64_MANTISSA_BITS, MAX_MODULI,
};

// ---------------------------------------------------------------------------
// Independent textbook scalar reference implementations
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
        for _ in 0..512 {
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
        for _ in 0..256 {
            let v = rng.next_i128();
            assert_eq!(
                center_mod_i128(v, modulus),
                ref_center_mod_i128(v, modulus),
                "center_mod_i128 random mismatch for v={v} m={modulus}"
            );
            // Also test values that fit in 64 bits (hi == 0 fast path).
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
    // Rotate through shapes covering 4x4, 2x4, 1x4, n%4 tails, MC/NC/KC boundaries.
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
        // Test with centered residues.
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

        // Also test with arbitrary full-range i8 (including i8::MIN = -128).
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
    let shapes = [
        (1, 17, 259),
        (2, 18, 257),
        (3, 19, 255),
        (4, 16, 256),
        (5, 1, 515),
        (64, 64, 64),
        (65, 33, 260),
        (73, 117, 95),
    ];

    for &(m, n, k) in &shapes {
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
    // 1. Invalid moduli (< 2) must fail even for zero dims.
    for &bad_m in &[0u8, 1u8] {
        assert!(int8_mod_gemm_slice(bad_m, 0, 0, 0, &[], &[], &mut []).is_err());
        assert!(int8_mod_gemm_slice(bad_m, 2, 2, 2, &[0; 4], &[0; 4], &mut [0; 4]).is_err());
    }

    // 2. Zero dimensions: m=0, n=0, k=0.
    assert!(int8_mod_gemm_slice(251, 0, 7, 13, &[], &[1; 91], &mut []).is_ok());
    assert!(int8_mod_gemm_slice(251, 7, 0, 13, &[1; 91], &[], &mut []).is_ok());
    let mut c_zero = vec![77i8; 21];
    int8_mod_gemm_slice(251, 3, 7, 0, &[], &[], &mut c_zero).unwrap();
    assert_eq!(c_zero, vec![0i8; 21]);

    // 3. Buffer too small & dim overflow.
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

    // 4. k exceeding IMMA bound: for m=255 (r_bound=127), max k is 133_144.
    assert!(int8_mod_gemm_slice(255, 0, 0, 133_145, &[], &[], &mut []).is_err());

    // 5. i8::MIN (-128) heavy stress across all micro-kernel paths.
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

    // 6. Exact SAFE_ANY_I8_K = 131_071 boundary with ALL i8::MIN (-128):
    // 131_071 * (-128) * (-128) = 2_147_467_264 <= i32::MAX (2_147_483_647).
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

    // 7. k = 131_072 valid centered residues (131_072 * 127^2 = 2_114_060_288 <= i32::MAX).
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
        assert_eq!(c_got, c_ref, "k=131072 valid centered mismatch");
    }

    // 8. k = 131_072 valid mixed (-128 * 127 = -16_256; total = -2_130_706_432 >= i32::MIN).
    {
        let k = 131_072usize;
        let a = vec![i8::MIN; k];
        let b = vec![127i8; k];
        let mut c_got = [0i8; 1];
        let mut c_ref = [0i8; 1];
        int8_mod_gemm_slice(255, 1, 1, k, &a, &b, &mut c_got).unwrap();
        ref_int8_mod_gemm_slice(255, 1, 1, k, &a, &b, &mut c_ref).unwrap();
        assert_eq!(c_got, c_ref, "k=131072 -128*127 mismatch");
    }

    // 9. k = 131_072 sparse i8::MIN (max_a=128, max_b=128 -> scalar fallback, succeeds).
    {
        let k = 131_072usize;
        let mut a = vec![0i8; k];
        let mut b = vec![0i8; k];
        a[0] = i8::MIN;
        b[0] = i8::MIN;
        a[k - 1] = -17;
        b[k - 1] = 29;
        let mut c_got = [0i8; 1];
        let mut c_ref = [0i8; 1];
        int8_mod_gemm_slice(251, 1, 1, k, &a, &b, &mut c_got).unwrap();
        ref_int8_mod_gemm_slice(251, 1, 1, k, &a, &b, &mut c_ref).unwrap();
        assert_eq!(c_got, c_ref, "k=131072 sparse i8::MIN mismatch");
    }

    // 10. k = 131_072 adversarial overflow: all i8::MIN * i8::MIN = 2^31 > i32::MAX -> Err!
    {
        let k = 131_072usize;
        let a = vec![i8::MIN; k];
        let b = vec![i8::MIN; k];
        let mut c_got = [0i8; 1];
        let mut c_ref = [0i8; 1];
        assert!(int8_mod_gemm_slice(255, 1, 1, k, &a, &b, &mut c_got).is_err());
        assert!(ref_int8_mod_gemm_slice(255, 1, 1, k, &a, &b, &mut c_ref).is_err());
    }

    // 11. k = 131_073 intermediate partial-sum overflow even though mathematical total fits i32!
    {
        let k = 131_073usize;
        let a = vec![i8::MIN; k];
        let mut b = vec![i8::MIN; k];
        b[k - 1] = 127; // final sum would be 2^31 - 16_256 <= i32::MAX, but t=131_071 overflows!
        let mut c_got = [0i8; 1];
        let mut c_ref = [0i8; 1];
        assert!(int8_mod_gemm_slice(255, 1, 1, k, &a, &b, &mut c_got).is_err());
        assert!(ref_int8_mod_gemm_slice(255, 1, 1, k, &a, &b, &mut c_ref).is_err());
    }
}

#[test]
fn encode_and_garner_crt_bit_exact_round_trips() {
    let mut rng = Rng::new(0x02a1_1958_0005);

    // Full 16-modulus FP64 schedule + 20-modulus wide schedule + small-modulus custom schedule.
    let sched_fp64 = solve_int8_schedule(FP64_MANTISSA_BITS, 512).unwrap();
    let sched_rrns = solve_int8_schedule_rrns(FP64_MANTISSA_BITS, 64, 2).unwrap();
    let sched_small = OzakiSchedule::from_moduli(&[129, 128, 127, 125, 121, 113, 109], 64, 0).unwrap();

    // 1. encode_i128_slices vs ref_center_mod_i128 + crt_reconstruct_i128.
    let n_vals = 64usize;
    let mut vals = Vec::with_capacity(n_vals);
    vals.push(0i128);
    vals.push(1i128);
    vals.push(-1i128);
    vals.push(i64::MAX as i128);
    vals.push(i64::MIN as i128);
    vals.push(1i128 << 100);
    vals.push(-(1i128 << 100));
    while vals.len() < n_vals {
        // Keep within signed dynamic range of sched_fp64 (~120 bits).
        let raw = rng.next_i128() >> 12;
        vals.push(raw);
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

    // 2. Small-modulus schedule (< 128 and >= 128 mix) with unreduced residues including i8::MIN.
    {
        let n_small = sched_small.len();
        let test_val: i128 = -123_456_789_012i128;
        let mut r = [0i8; MAX_MODULI];
        encode_i128_slices(&sched_small, n_small, &[test_val], &mut r).unwrap();
        let rec = crt_reconstruct_i128(&sched_small, &r[..n_small], n_small).unwrap();
        assert_eq!(rec.value, test_val);

        // Shift residue for m=109 by -109 (unreduced i8) when it stays in i8 range;
        // Garner must still reconstruct identically via exact rem_euclid!
        let mut r_unreduced = r;
        if r_unreduced[6] >= 0 {
            r_unreduced[6] = ((r_unreduced[6] as i16) - 109) as i8;
        } else {
            r_unreduced[6] = ((r_unreduced[6] as i16) + 109) as i8;
        }
        let rec2 = crt_reconstruct_i128(&sched_small, &r_unreduced[..n_small], n_small).unwrap();
        assert_eq!(rec2.value, test_val);
    }

    // 3. Full f64 Ozaki pipeline (row/col/global encode -> int8_mod_gemm -> CRT + RRNS).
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
    compute_row_shifts_f64(&a, m, k, FP64_MANTISSA_BITS, &mut rsh).unwrap();
    compute_col_shifts_f64(&b, k, n, FP64_MANTISSA_BITS, &mut csh).unwrap();

    let n_r = sched_rrns.len();
    let mut a_slices = vec![0i8; n_r * m * k];
    let mut b_slices = vec![0i8; n_r * k * n];
    let mut c_slices = vec![0i8; n_r * m * n];
    encode_f64_row_scaled_slices(&sched_rrns, n_r, &a, m, k, &rsh, &mut a_slices).unwrap();
    encode_f64_col_scaled_slices(&sched_rrns, n_r, &b, k, n, &csh, &mut b_slices).unwrap();

    // Also verify encode_f64_global_scaled_slices executes cleanly.
    let mut a_global = vec![0i8; n_r * m * k];
    encode_f64_global_scaled_slices(&sched_rrns, n_r, &a, 40, &mut a_global).unwrap();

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

    // Corrupt slice 4 and verify RRNS recovers every element exactly.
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
}

// ---------------------------------------------------------------------------
// Release benchmark suite (`cargo test --release -- --ignored --nocapture`)
// ---------------------------------------------------------------------------

struct Stats {
    min_ns: f64,
    median_ns: f64,
    p99_ns: f64,
}

fn measure<F: FnMut()>(warmup_iters: usize, samples: usize, iters_per_sample: usize, mut f: F) -> Stats {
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
    let p99_idx = ((samples as f64 * 0.99).ceil() as usize).saturating_sub(1).min(samples - 1);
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
            let gops = ops / stats.median_ns; // ops / ns == GOPS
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

    println!("\n=== sex-ozaki RNS helper benchmarks ===");
    // 1. center_mod_i8 over 65_536 values across representative moduli (slice-invariant modulus vs scalar ref)
    {
        let vals: Vec<i32> = (0..65_536).map(|_| rng.next_i32()).collect();
        let mut sink = 0i64;
        for &modulus in &[251u8, 254, 128, 255] {
            let st_ref = measure(5, 25, 4, || {
                let m = black_box(modulus);
                let mut acc = 0i64;
                for &v in black_box(&vals) {
                    acc = acc.wrapping_add(ref_center_mod_i8(v, m) as i64);
                }
                sink = sink.wrapping_add(black_box(acc));
            });
            let stats = measure(5, 25, 4, || {
                let m = black_box(modulus);
                let mut acc = 0i64;
                for &v in black_box(&vals) {
                    acc = acc.wrapping_add(center_mod_i8(v, m) as i64);
                }
                sink = sink.wrapping_add(black_box(acc));
            });
            println!(
                "center_mod_i8[65536] mod={:>3} | ref_min={:>6.2}us opt_min={:>6.2}us opt_med={:>7.2}us p99={:>8.2}us ({:.2}x min)",
                modulus,
                st_ref.min_ns / 1e3,
                stats.min_ns / 1e3,
                stats.median_ns / 1e3,
                stats.p99_ns / 1e3,
                st_ref.min_ns / stats.min_ns,
            );
        }
        black_box(sink);
    }

    // 2. encode_i128_slices (16 moduli x 4096 values: 64-bit mag and full 128-bit mag)
    let sched = solve_int8_schedule(FP64_MANTISSA_BITS, 512).unwrap();
    let n_mod = sched.len();
    {
        let vals64: Vec<i128> = (0..4096).map(|_| rng.next_u64() as i64 as i128).collect();
        let vals128: Vec<i128> = (0..4096).map(|_| rng.next_i128()).collect();
        let mut out = vec![0i8; n_mod * 4096];

        let st64 = measure(5, 25, 4, || {
            encode_i128_slices(black_box(&sched), n_mod, black_box(&vals64), black_box(&mut out))
                .unwrap();
            black_box(out[0]);
        });
        println!(
            "encode_i128_slices[{}x4096, i64-range]  | min={:>8.2}us med={:>8.2}us p99={:>8.2}us",
            n_mod,
            st64.min_ns / 1e3,
            st64.median_ns / 1e3,
            st64.p99_ns / 1e3,
        );

        let st128 = measure(5, 25, 4, || {
            encode_i128_slices(black_box(&sched), n_mod, black_box(&vals128), black_box(&mut out))
                .unwrap();
            black_box(out[0]);
        });
        println!(
            "encode_i128_slices[{}x4096, i128-full]  | min={:>8.2}us med={:>8.2}us p99={:>8.2}us",
            n_mod,
            st128.min_ns / 1e3,
            st128.median_ns / 1e3,
            st128.p99_ns / 1e3,
        );
    }

    // 3. encode_f64_row_scaled_slices + crt_reconstruct_f64_matrix (64x64, FP64)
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
        compute_row_shifts_f64(&a, m, k, FP64_MANTISSA_BITS, &mut rsh).unwrap();
        compute_col_shifts_f64(&b, k, n, FP64_MANTISSA_BITS, &mut csh).unwrap();

        let mut a_slices = vec![0i8; n_mod * m * k];
        let mut b_slices = vec![0i8; n_mod * k * n];
        let mut c_slices = vec![0i8; n_mod * m * n];
        encode_f64_row_scaled_slices(&sched, n_mod, &a, m, k, &rsh, &mut a_slices).unwrap();
        encode_f64_col_scaled_slices(&sched, n_mod, &b, k, n, &csh, &mut b_slices).unwrap();
        int8_mod_gemm(&sched, n_mod, m, n, k, &a_slices, &b_slices, &mut c_slices).unwrap();

        let st_enc = measure(5, 25, 4, || {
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
            "encode_f64_row_scaled[{}x64x64]         | min={:>8.2}us med={:>8.2}us p99={:>8.2}us",
            n_mod,
            st_enc.min_ns / 1e3,
            st_enc.median_ns / 1e3,
            st_enc.p99_ns / 1e3,
        );

        let mut c_out = vec![0.0f64; m * n];
        let st_crt = measure(5, 25, 2, || {
            crt_reconstruct_f64_matrix(
                black_box(&sched),
                black_box(&c_slices),
                n_mod,
                m,
                n,
                k as u32,
                black_box(&rsh),
                black_box(&csh),
                black_box(&mut c_out),
            )
            .unwrap();
            black_box(c_out[0]);
        });
        println!(
            "crt_reconstruct_f64_matrix[{}x64x64]    | min={:>8.2}us med={:>8.2}us p99={:>8.2}us",
            n_mod,
            st_crt.min_ns / 1e3,
            st_crt.median_ns / 1e3,
            st_crt.p99_ns / 1e3,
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
