// SPDX-License-Identifier: GPL-3.0-only
//! Cross-arch functional parity, adversarial edge-case hardening, and paired baseline-vs-optimized
//! performance benchmarks for `sex_codecs::video_4k60_eme` and `sex_codecs::hw_video_dpb`.

use std::collections::BTreeMap;
use std::hint::black_box;
use std::time::Instant;

use sex_codecs::hw_video_dpb::{
    DecodedPictureBuffer, DecodedPictureMeta, DpbConfig, EmittedPicture, HwSurfacePool,
    HwVideoCodec, HwVideoError, HwVideoPipeline4k60, IncomingPacketAction, PictureSliceType,
    RefPicEntry, ReferenceKind, ReferencePictureLists, SurfaceHandle, SurfaceId, SurfacePoolConfig,
    SyncFence, AV1_NUM_REF_FRAMES,
};
use sex_codecs::video_4k60_eme::{
    aes128_ctr_apply, build_pssh_v1_box, cenc_ctr_apply_subsamples, decode_base64url,
    encode_base64url, parse_clearkey_license, parse_pssh_box, AbrLadder, AbrSwitchReason, Aes128,
    AvSyncClock, BufferHandle, CencSubsample, ColorPrimaries, EmeError, FramePacingDecision,
    Hdr10Metadata, HybridAbrController, MediaKeySessionType, MediaKeySystemAccess, PixelPlaneLayout,
    PlaneDescriptor, RefreshRate, VideoRung, ZeroCopyVideoFrame, CLEARKEY_KEY_SYSTEM,
    COMMON_PSSH_SYSTEM_ID,
};

// ============================================================================
// Embedded Verbatim `origin/master` Baseline Reference Implementations
// ============================================================================

mod baseline {
    use super::*;

    // --- Verbatim origin/master pure no_std ln_f64 ---
    fn ln_f64(x: f64) -> f64 {
        if !x.is_finite() || x <= 0.0 {
            return f64::NEG_INFINITY;
        }
        const LN2: f64 = core::f64::consts::LN_2;
        let bits = x.to_bits();
        let exp_bits = ((bits >> 52) & 0x7ff) as i32;
        let (e, m) = if exp_bits == 0 {
            let norm = (x * 18_014_398_509_481_984.0).to_bits();
            let norm_exp = (((norm >> 52) & 0x7ff) as i32) - 1023 - 54;
            let mant = f64::from_bits((norm & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000);
            (norm_exp, mant)
        } else {
            let e = exp_bits - 1023;
            let mant = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000);
            (e, mant)
        };
        let y = (m - 1.0) / (m + 1.0);
        let y2 = y * y;
        let mut term = y;
        let mut sum = term;
        term *= y2;
        sum += term / 3.0;
        term *= y2;
        sum += term / 5.0;
        term *= y2;
        sum += term / 7.0;
        term *= y2;
        sum += term / 9.0;
        term *= y2;
        sum += term / 11.0;
        2.0 * sum + (e as f64) * LN2
    }

    // --- Verbatim origin/master HybridAbrController ---
    pub struct BaselineHybridAbr {
        ladder: AbrLadder,
        current_index: usize,
        fast_ewma_bps: f64,
        slow_ewma_bps: f64,
        sample_count: u64,
        safety_factor: f64,
        panic_buffer_s: f64,
        max_buffer_s: f64,
        gamma_p: f64,
        upswitch_hysteresis: u32,
        consecutive_upswitch_votes: u32,
    }

    impl BaselineHybridAbr {
        pub fn new(ladder: AbrLadder) -> Self {
            let initial_bw = ladder.rungs()[0].bitrate_bps as f64;
            Self {
                ladder,
                current_index: 0,
                fast_ewma_bps: initial_bw,
                slow_ewma_bps: initial_bw,
                sample_count: 0,
                safety_factor: 0.85,
                panic_buffer_s: 2.0,
                max_buffer_s: 20.0,
                gamma_p: 5.0,
                upswitch_hysteresis: 2,
                consecutive_upswitch_votes: 0,
            }
        }

        pub fn estimated_bandwidth_bps(&self) -> u64 {
            let conservative = if self.fast_ewma_bps < self.slow_ewma_bps {
                self.fast_ewma_bps
            } else {
                self.slow_ewma_bps
            };
            if conservative <= 0.0 || !conservative.is_finite() {
                0
            } else {
                conservative as u64
            }
        }

        pub fn record_download_sample(&mut self, bytes_downloaded: u64, duration_ms: u64) {
            if bytes_downloaded == 0 || duration_ms == 0 {
                return;
            }
            let sample_bps = ((bytes_downloaded as f64) * 8_000.0) / (duration_ms as f64);
            if !sample_bps.is_finite() || sample_bps <= 0.0 {
                return;
            }
            if self.sample_count == 0 {
                self.fast_ewma_bps = sample_bps;
                self.slow_ewma_bps = sample_bps;
            } else {
                const ALPHA_FAST: f64 = 0.35;
                const ALPHA_SLOW: f64 = 0.15;
                self.fast_ewma_bps = ALPHA_FAST * sample_bps + (1.0 - ALPHA_FAST) * self.fast_ewma_bps;
                self.slow_ewma_bps = ALPHA_SLOW * sample_bps + (1.0 - ALPHA_SLOW) * self.slow_ewma_bps;
            }
            self.sample_count = self.sample_count.saturating_add(1);
        }

        fn bola_target_index(&self, buffer_level_s: f64) -> usize {
            let rungs = self.ladder.rungs();
            if rungs.len() <= 1 {
                return 0;
            }
            let s0 = rungs[0].bitrate_bps as f64;
            let s_max = rungs[rungs.len() - 1].bitrate_bps as f64;
            let v_max = ln_f64(s_max / s0);
            let denom = v_max + self.gamma_p;
            if !denom.is_finite() || denom <= 0.0 {
                return 0;
            }
            let q_span = (self.max_buffer_s - self.panic_buffer_s).max(1.0);
            let v_param = q_span / denom;

            let mut best_idx = 0usize;
            let mut best_score = f64::NEG_INFINITY;
            for (idx, rung) in rungs.iter().enumerate() {
                let sm = rung.bitrate_bps as f64;
                let vm = ln_f64(sm / s0);
                let score = (v_param * (vm + self.gamma_p) - buffer_level_s) / sm;
                if score > best_score {
                    best_score = score;
                    best_idx = idx;
                }
            }
            best_idx
        }

        fn throughput_cap_index(&self) -> usize {
            let safe_bw = (self.estimated_bandwidth_bps() as f64) * self.safety_factor;
            let mut best = 0usize;
            for (idx, rung) in self.ladder.rungs().iter().enumerate() {
                if (rung.bitrate_bps as f64) <= safe_bw {
                    best = idx;
                } else {
                    break;
                }
            }
            best
        }

        pub fn select_rung(&mut self, buffer_level_s: f64) -> (usize, AbrSwitchReason, u64) {
            let q = if buffer_level_s.is_finite() && buffer_level_s > 0.0 {
                buffer_level_s
            } else {
                0.0
            };
            let bw = self.estimated_bandwidth_bps();
            if q < self.panic_buffer_s {
                self.current_index = 0;
                self.consecutive_upswitch_votes = 0;
                return (0, AbrSwitchReason::LowBufferPanic, bw);
            }
            let bola_idx = self.bola_target_index(q);
            let tp_idx = self.throughput_cap_index();
            let target_idx = bola_idx.min(tp_idx);
            let reason = if target_idx > self.current_index {
                self.consecutive_upswitch_votes = self.consecutive_upswitch_votes.saturating_add(1);
                if self.consecutive_upswitch_votes >= self.upswitch_hysteresis {
                    self.current_index += 1;
                    self.consecutive_upswitch_votes = 0;
                    AbrSwitchReason::RampUp
                } else {
                    AbrSwitchReason::Hold
                }
            } else if target_idx < self.current_index {
                self.consecutive_upswitch_votes = 0;
                self.current_index = target_idx;
                if tp_idx < bola_idx {
                    AbrSwitchReason::ThroughputCap
                } else {
                    AbrSwitchReason::BolaDownswitch
                }
            } else {
                self.consecutive_upswitch_votes = 0;
                AbrSwitchReason::Hold
            };
            (self.current_index, reason, bw)
        }
    }

    // --- Verbatim origin/master ClearKey JSON license parser ---
    fn decode_b64_orig(s: &str) -> Result<Vec<u8>, EmeError> {
        let trimmed = s.trim_end_matches('=');
        let bytes = trimmed.as_bytes();
        if bytes.len() % 4 == 1 {
            return Err(EmeError::InvalidKeyEncoding);
        }
        let mut out = Vec::with_capacity((bytes.len() * 3) / 4);
        let mut buf = [0u8; 4];
        let mut idx = 0usize;
        let decode_char = |c: u8| -> Result<u8, EmeError> {
            match c {
                b'A'..=b'Z' => Ok(c - b'A'),
                b'a'..=b'z' => Ok(c - b'a' + 26),
                b'0'..=b'9' => Ok(c - b'0' + 52),
                b'-' | b'+' => Ok(62),
                b'_' | b'/' => Ok(63),
                _ => Err(EmeError::InvalidKeyEncoding),
            }
        };
        for &c in bytes {
            buf[idx] = decode_char(c)?;
            idx += 1;
            if idx == 4 {
                out.push((buf[0] << 2) | (buf[1] >> 4));
                out.push((buf[1] << 4) | (buf[2] >> 2));
                out.push((buf[2] << 6) | buf[3]);
                idx = 0;
            }
        }
        if idx == 2 {
            out.push((buf[0] << 2) | (buf[1] >> 4));
        } else if idx == 3 {
            out.push((buf[0] << 2) | (buf[1] >> 4));
            out.push((buf[1] << 4) | (buf[2] >> 2));
        }
        Ok(out)
    }

    fn decode_b64_16_orig(s: &str) -> Result<[u8; 16], EmeError> {
        let raw = decode_b64_orig(s)?;
        if raw.len() != 16 {
            return Err(EmeError::InvalidKeyEncoding);
        }
        let mut out = [0u8; 16];
        out.copy_from_slice(&raw);
        Ok(out)
    }

    struct OrigJsonCursor<'a> {
        bytes: &'a [u8],
        pos: usize,
    }

    impl<'a> OrigJsonCursor<'a> {
        fn new(bytes: &'a [u8]) -> Self {
            Self { bytes, pos: 0 }
        }
        fn skip_ws(&mut self) {
            while self.pos < self.bytes.len()
                && matches!(self.bytes[self.pos], b' ' | b'\t' | b'\r' | b'\n')
            {
                self.pos += 1;
            }
        }
        fn peek(&mut self) -> Option<u8> {
            self.skip_ws();
            self.bytes.get(self.pos).copied()
        }
        fn expect(&mut self, ch: u8) -> Result<(), EmeError> {
            self.skip_ws();
            if self.bytes.get(self.pos).copied() == Some(ch) {
                self.pos += 1;
                Ok(())
            } else {
                Err(EmeError::InvalidLicenseJson("unexpected JSON token"))
            }
        }
        fn parse_string(&mut self) -> Result<String, EmeError> {
            self.expect(b'"')?;
            let mut out = String::new();
            while self.pos < self.bytes.len() {
                let b = self.bytes[self.pos];
                self.pos += 1;
                if b == b'"' {
                    return Ok(out);
                }
                if b == b'\\' {
                    if self.pos >= self.bytes.len() {
                        return Err(EmeError::InvalidLicenseJson("unterminated string escape"));
                    }
                    let esc = self.bytes[self.pos];
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        _ => return Err(EmeError::InvalidLicenseJson("unsupported escape sequence")),
                    }
                } else if b < 0x20 {
                    return Err(EmeError::InvalidLicenseJson("control char in JSON string"));
                } else {
                    out.push(b as char);
                }
            }
            Err(EmeError::InvalidLicenseJson("unterminated JSON string"))
        }
    }

    pub fn parse_clearkey_license(json: &[u8]) -> Result<Vec<([u8; 16], [u8; 16])>, EmeError> {
        let mut cur = OrigJsonCursor::new(json);
        cur.expect(b'{')?;
        let mut pairs: Option<Vec<([u8; 16], [u8; 16])>> = None;
        if cur.peek() != Some(b'}') {
            loop {
                let field = cur.parse_string()?;
                cur.expect(b':')?;
                if field == "keys" {
                    cur.expect(b'[')?;
                    let mut list = Vec::new();
                    if cur.peek() != Some(b']') {
                        loop {
                            cur.expect(b'{')?;
                            let (mut kty, mut kid, mut key) = (None, None, None);
                            if cur.peek() != Some(b'}') {
                                loop {
                                    let k = cur.parse_string()?;
                                    cur.expect(b':')?;
                                    match k.as_str() {
                                        "kty" => kty = Some(cur.parse_string()?),
                                        "kid" => kid = Some(cur.parse_string()?),
                                        "k" => key = Some(cur.parse_string()?),
                                        _ => {
                                            let _ = cur.parse_string()?;
                                        }
                                    }
                                    match cur.peek() {
                                        Some(b',') => cur.pos += 1,
                                        Some(b'}') => break,
                                        _ => return Err(EmeError::InvalidLicenseJson("malformed JWK entry")),
                                    }
                                }
                            }
                            cur.expect(b'}')?;
                            if kty.as_deref() != Some("oct") {
                                return Err(EmeError::InvalidLicenseJson("JWK kty must be 'oct'"));
                            }
                            let kid_b = decode_b64_16_orig(
                                kid.as_deref().ok_or(EmeError::InvalidLicenseJson("missing kid"))?,
                            )?;
                            let key_b = decode_b64_16_orig(
                                key.as_deref().ok_or(EmeError::InvalidLicenseJson("missing k"))?,
                            )?;
                            list.push((kid_b, key_b));
                            match cur.peek() {
                                Some(b',') => cur.pos += 1,
                                Some(b']') => break,
                                _ => return Err(EmeError::InvalidLicenseJson("malformed keys array")),
                            }
                        }
                    }
                    cur.expect(b']')?;
                    pairs = Some(list);
                } else {
                    let _ = cur.parse_string()?;
                }
                match cur.peek() {
                    Some(b',') => cur.pos += 1,
                    Some(b'}') => break,
                    _ => return Err(EmeError::InvalidLicenseJson("malformed root object")),
                }
            }
        }
        cur.expect(b'}')?;
        cur.skip_ws();
        if cur.pos != cur.bytes.len() {
            return Err(EmeError::InvalidLicenseJson("trailing bytes after JSON"));
        }
        let result = pairs.ok_or(EmeError::InvalidLicenseJson("missing 'keys' array"))?;
        if result.is_empty() {
            return Err(EmeError::InvalidLicenseJson("empty 'keys' array"));
        }
        Ok(result)
    }

    // --- Verbatim origin/master bitsliced AES-128-CTR & CENC ---
    const AES_RCON: [u8; 10] = [0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1b, 0x36];

    #[inline(always)]
    const fn splat_bit_u64(bit: u8) -> u64 {
        0u64.wrapping_sub((bit & 1) as u64)
    }

    #[inline]
    fn sub_bytes_u16(q: &mut [u16; 8]) {
        let (x0, x1, x2, x3, x4, x5, x6, x7) = (q[7], q[6], q[5], q[4], q[3], q[2], q[1], q[0]);
        let y14 = x3 ^ x5; let y13 = x0 ^ x6; let y9 = x0 ^ x3; let y8 = x0 ^ x5;
        let t0 = x1 ^ x2; let y1 = t0 ^ x7; let y4 = y1 ^ x3; let y12 = y13 ^ y14;
        let y2 = y1 ^ x0; let y5 = y1 ^ x6; let y3 = y5 ^ y8; let t1 = x4 ^ y12;
        let y15 = t1 ^ x5; let y20 = t1 ^ x1; let y6 = y15 ^ x7; let y10 = y15 ^ t0;
        let y11 = y20 ^ y9; let y7 = x7 ^ y11; let y17 = y10 ^ y11; let y19 = y10 ^ y8;
        let y16 = t0 ^ y11; let y21 = y13 ^ y16; let y18 = x0 ^ y16;
        let t2 = y12 & y15; let t3 = y3 & y6; let t4 = t3 ^ t2; let t5 = y4 & x7;
        let t6 = t5 ^ t2; let t7 = y13 & y16; let t8 = y5 & y1; let t9 = t8 ^ t7;
        let t10 = y2 & y7; let t11 = t10 ^ t7; let t12 = y9 & y11; let t13 = y14 & y17;
        let t14 = t13 ^ t12; let t15 = y8 & y10; let t16 = t15 ^ t12; let t17 = t4 ^ y20;
        let t18 = t6 ^ t16; let t19 = t9 ^ t14; let t20 = t11 ^ t16; let t21 = t17 ^ t14;
        let t22 = t18 ^ y19; let t23 = t19 ^ y21; let t24 = t20 ^ y18; let t25 = t21 ^ t22;
        let t26 = t21 & t23; let t27 = t24 ^ t26; let t28 = t25 & t27; let t29 = t28 ^ t22;
        let t30 = t23 ^ t24; let t31 = t22 ^ t26; let t32 = t31 & t30; let t33 = t32 ^ t24;
        let t34 = t23 ^ t33; let t35 = t27 ^ t33; let t36 = t24 & t35; let t37 = t36 ^ t34;
        let t38 = t27 ^ t36; let t39 = t29 & t38; let t40 = t25 ^ t39; let t41 = t40 ^ t37;
        let t42 = t29 ^ t33; let t43 = t29 ^ t40; let t44 = t33 ^ t37; let t45 = t42 ^ t41;
        let z0 = t44 & y15; let z1 = t37 & y6; let z2 = t33 & x7; let z3 = t43 & y16;
        let z4 = t40 & y1; let z5 = t29 & y7; let z6 = t42 & y11; let z7 = t45 & y17;
        let z8 = t41 & y10; let z9 = t44 & y12; let z10 = t37 & y3; let z11 = t33 & y4;
        let z12 = t43 & y13; let z13 = t40 & y5; let z14 = t29 & y2; let z15 = t42 & y9;
        let z16 = t45 & y14; let z17 = t41 & y8;
        let t46 = z15 ^ z16; let t47 = z10 ^ z11; let t48 = z5 ^ z13; let t49 = z9 ^ z10;
        let t50 = z2 ^ z12; let t51 = z2 ^ z5; let t52 = z7 ^ z8; let t53 = z0 ^ z3;
        let t54 = z6 ^ z7; let t55 = z16 ^ z17; let t56 = z12 ^ t48; let t57 = t50 ^ t53;
        let t58 = z4 ^ t46; let t59 = z3 ^ t54; let t60 = t46 ^ t57; let t61 = z14 ^ t57;
        let t62 = t52 ^ t58; let t63 = t49 ^ t58; let t64 = z4 ^ t59; let t65 = t61 ^ t62;
        let t66 = z1 ^ t63; let s0 = t59 ^ t63; let s6 = !(t56 ^ t62); let s7 = !(t48 ^ t60);
        let t67 = t64 ^ t65; let s3 = t53 ^ t66; let s4 = t51 ^ t66; let s5 = t47 ^ t65;
        let s1 = !(t64 ^ s3); let s2 = !(t55 ^ t67);
        *q = [s7, s6, s5, s4, s3, s2, s1, s0];
    }

    struct BitsliceState<const N: usize> {
        r0: [[[u64; N]; 8]; 4],
        r1: [[[u64; N]; 8]; 4],
        r2: [[[u64; N]; 8]; 4],
        r3: [[[u64; N]; 8]; 4],
    }

    impl<const N: usize> BitsliceState<N> {
        fn zeroed() -> Self {
            Self {
                r0: [[[0u64; N]; 8]; 4],
                r1: [[[0u64; N]; 8]; 4],
                r2: [[[0u64; N]; 8]; 4],
                r3: [[[0u64; N]; 8]; 4],
            }
        }
    }

    #[inline(never)]
    fn sub_bytes_lanes<const N: usize>(q: &mut [[u64; N]; 8]) {
        let [q0, q1, q2, q3, q4, q5, q6, q7] = q;
        for i in 0..N {
            let (x0, x1, x2, x3, x4, x5, x6, x7) =
                (q7[i], q6[i], q5[i], q4[i], q3[i], q2[i], q1[i], q0[i]);
            let y14 = x3 ^ x5; let y13 = x0 ^ x6; let y9 = x0 ^ x3; let y8 = x0 ^ x5;
            let t0 = x1 ^ x2; let y1 = t0 ^ x7; let y4 = y1 ^ x3; let y12 = y13 ^ y14;
            let y2 = y1 ^ x0; let y5 = y1 ^ x6; let y3 = y5 ^ y8; let t1 = x4 ^ y12;
            let y15 = t1 ^ x5; let y20 = t1 ^ x1; let y6 = y15 ^ x7; let y10 = y15 ^ t0;
            let y11 = y20 ^ y9; let y7 = x7 ^ y11; let y17 = y10 ^ y11; let y19 = y10 ^ y8;
            let y16 = t0 ^ y11; let y21 = y13 ^ y16; let y18 = x0 ^ y16;
            let t2 = y12 & y15; let t3 = y3 & y6; let t4 = t3 ^ t2; let t5 = y4 & x7;
            let t6 = t5 ^ t2; let t7 = y13 & y16; let t8 = y5 & y1; let t9 = t8 ^ t7;
            let t10 = y2 & y7; let t11 = t10 ^ t7; let t12 = y9 & y11; let t13 = y14 & y17;
            let t14 = t13 ^ t12; let t15 = y8 & y10; let t16 = t15 ^ t12; let t17 = t4 ^ y20;
            let t18 = t6 ^ t16; let t19 = t9 ^ t14; let t20 = t11 ^ t16; let t21 = t17 ^ t14;
            let t22 = t18 ^ y19; let t23 = t19 ^ y21; let t24 = t20 ^ y18; let t25 = t21 ^ t22;
            let t26 = t21 & t23; let t27 = t24 ^ t26; let t28 = t25 & t27; let t29 = t28 ^ t22;
            let t30 = t23 ^ t24; let t31 = t22 ^ t26; let t32 = t31 & t30; let t33 = t32 ^ t24;
            let t34 = t23 ^ t33; let t35 = t27 ^ t33; let t36 = t24 & t35; let t37 = t36 ^ t34;
            let t38 = t27 ^ t36; let t39 = t29 & t38; let t40 = t25 ^ t39; let t41 = t40 ^ t37;
            let t42 = t29 ^ t33; let t43 = t29 ^ t40; let t44 = t33 ^ t37; let t45 = t42 ^ t41;
            let z0 = t44 & y15; let z1 = t37 & y6; let z2 = t33 & x7; let z3 = t43 & y16;
            let z4 = t40 & y1; let z5 = t29 & y7; let z6 = t42 & y11; let z7 = t45 & y17;
            let z8 = t41 & y10; let z9 = t44 & y12; let z10 = t37 & y3; let z11 = t33 & y4;
            let z12 = t43 & y13; let z13 = t40 & y5; let z14 = t29 & y2; let z15 = t42 & y9;
            let z16 = t45 & y14; let z17 = t41 & y8;
            let t46 = z15 ^ z16; let t47 = z10 ^ z11; let t48 = z5 ^ z13; let t49 = z9 ^ z10;
            let t50 = z2 ^ z12; let t51 = z2 ^ z5; let t52 = z7 ^ z8; let t53 = z0 ^ z3;
            let t54 = z6 ^ z7; let t55 = z16 ^ z17; let t56 = z12 ^ t48; let t57 = t50 ^ t53;
            let t58 = z4 ^ t46; let t59 = z3 ^ t54; let t60 = t46 ^ t57; let t61 = z14 ^ t57;
            let t62 = t52 ^ t58; let t63 = t49 ^ t58; let t64 = z4 ^ t59; let t65 = t61 ^ t62;
            let t66 = z1 ^ t63; let s0 = t59 ^ t63; let s6 = !(t56 ^ t62); let s7 = !(t48 ^ t60);
            let t67 = t64 ^ t65; let s3 = t53 ^ t66; let s4 = t51 ^ t66; let s5 = t47 ^ t65;
            let s1 = !(t64 ^ s3); let s2 = !(t55 ^ t67);
            q7[i] = s0; q6[i] = s1; q5[i] = s2; q4[i] = s3;
            q3[i] = s4; q2[i] = s5; q1[i] = s6; q0[i] = s7;
        }
    }

    #[inline]
    fn add_round_key_cell<const N: usize>(q: &mut [[u64; N]; 8], byte: u8) {
        for b in 0..8 {
            let mask = splat_bit_u64(byte >> b);
            for i in 0..N {
                q[b][i] ^= mask;
            }
        }
    }

    #[inline(never)]
    fn mix_column_lanes<const N: usize>(
        c0: &mut [[u64; N]; 8],
        c1: &mut [[u64; N]; 8],
        c2: &mut [[u64; N]; 8],
        c3: &mut [[u64; N]; 8],
    ) {
        for i in 0..N {
            let (a7, b7, d7, e7) = (c0[7][i], c1[7][i], c2[7][i], c3[7][i]);
            let (t0_7, t1_7, t2_7, t3_7) = (a7 ^ b7, b7 ^ d7, d7 ^ e7, e7 ^ a7);
            let (a0, b0, d0, e0) = (c0[0][i], c1[0][i], c2[0][i], c3[0][i]);
            let (mut pt0, mut pt1, mut pt2, mut pt3) = (a0 ^ b0, b0 ^ d0, d0 ^ e0, e0 ^ a0);
            c0[0][i] = b0 ^ pt2 ^ t0_7; c1[0][i] = a0 ^ pt2 ^ t1_7;
            c2[0][i] = e0 ^ pt0 ^ t2_7; c3[0][i] = d0 ^ pt0 ^ t3_7;
            for bit in 1..7 {
                let (a, b, d, e) = (c0[bit][i], c1[bit][i], c2[bit][i], c3[bit][i]);
                let (nt0, nt1, nt2, nt3) = (a ^ b, b ^ d, d ^ e, e ^ a);
                let add7 = bit == 1 || bit == 3 || bit == 4;
                c0[bit][i] = b ^ nt2 ^ pt0 ^ if add7 { t0_7 } else { 0 };
                c1[bit][i] = a ^ nt2 ^ pt1 ^ if add7 { t1_7 } else { 0 };
                c2[bit][i] = e ^ nt0 ^ pt2 ^ if add7 { t2_7 } else { 0 };
                c3[bit][i] = d ^ nt0 ^ pt3 ^ if add7 { t3_7 } else { 0 };
                pt0 = nt0; pt1 = nt1; pt2 = nt2; pt3 = nt3;
            }
            c0[7][i] = b7 ^ t2_7 ^ pt0; c1[7][i] = a7 ^ t2_7 ^ pt1;
            c2[7][i] = e7 ^ t0_7 ^ pt2; c3[7][i] = d7 ^ t0_7 ^ pt3;
        }
    }

    fn aes128_rounds_lanes<const N: usize>(
        state: &mut BitsliceState<N>,
        round_keys: &[[u8; 16]; 11],
    ) {
        for round in 1..10 {
            for c in 0..4 {
                sub_bytes_lanes(&mut state.r0[c]);
                sub_bytes_lanes(&mut state.r1[c]);
                sub_bytes_lanes(&mut state.r2[c]);
                sub_bytes_lanes(&mut state.r3[c]);
            }
            let rk = &round_keys[round];
            for c in 0..4 {
                let base = c * 4;
                let c1 = (c + round) & 3;
                let c2 = (c + (round << 1)) & 3;
                let c3 = (c + round * 3) & 3;
                mix_column_lanes(
                    &mut state.r0[c],
                    &mut state.r1[c1],
                    &mut state.r2[c2],
                    &mut state.r3[c3],
                );
                add_round_key_cell(&mut state.r0[c], rk[base]);
                add_round_key_cell(&mut state.r1[c1], rk[base + 1]);
                add_round_key_cell(&mut state.r2[c2], rk[base + 2]);
                add_round_key_cell(&mut state.r3[c3], rk[base + 3]);
            }
        }
        let rk10 = &round_keys[10];
        for c in 0..4 {
            let base = c * 4;
            let c2 = (c + 2) & 3;
            sub_bytes_lanes(&mut state.r0[c]);
            add_round_key_cell(&mut state.r0[c], rk10[base]);
            sub_bytes_lanes(&mut state.r1[c2]);
            add_round_key_cell(&mut state.r1[c2], rk10[base + 1]);
            sub_bytes_lanes(&mut state.r2[c]);
            add_round_key_cell(&mut state.r2[c], rk10[base + 2]);
            sub_bytes_lanes(&mut state.r3[c2]);
            add_round_key_cell(&mut state.r3[c2], rk10[base + 3]);
        }
    }

    #[inline(always)]
    fn transpose_8x8(mut x: u64) -> u64 {
        let t = (x ^ (x >> 7)) & 0x00AA_00AA_00AA_00AA;
        x = x ^ t ^ (t << 7);
        let t = (x ^ (x >> 14)) & 0x0000_CCCC_0000_CCCC;
        x = x ^ t ^ (t << 14);
        let t = (x ^ (x >> 28)) & 0x0000_0000_F0F0_F0F0;
        x ^ t ^ (t << 28)
    }

    fn sub_word_ct(word: [u8; 4]) -> [u8; 4] {
        let mut q = [0u16; 8];
        for (i, &byte) in word.iter().enumerate() {
            for b in 0..8 {
                q[b] |= (((byte >> b) & 1) as u16) << i;
            }
        }
        sub_bytes_u16(&mut q);
        let mut out = [0u8; 4];
        for i in 0..4 {
            let mut v = 0u8;
            for b in 0..8 {
                v |= (((q[b] >> i) & 1) as u8) << b;
            }
            out[i] = v;
        }
        out
    }

    fn pack_block_u16(block: &[u8; 16]) -> [u16; 8] {
        let lo = transpose_8x8(u64::from_le_bytes([
            block[0], block[4], block[8], block[12], block[1], block[5], block[9], block[13],
        ]))
        .to_le_bytes();
        let hi = transpose_8x8(u64::from_le_bytes([
            block[2], block[6], block[10], block[14], block[3], block[7], block[11], block[15],
        ]))
        .to_le_bytes();
        let mut q = [0u16; 8];
        for b in 0..8 {
            q[b] = (lo[b] as u16) | ((hi[b] as u16) << 8);
        }
        q
    }

    fn unpack_block_u16(q: &[u16; 8]) -> [u8; 16] {
        let lo = transpose_8x8(u64::from_le_bytes([
            q[0] as u8, q[1] as u8, q[2] as u8, q[3] as u8,
            q[4] as u8, q[5] as u8, q[6] as u8, q[7] as u8,
        ]))
        .to_le_bytes();
        let hi = transpose_8x8(u64::from_le_bytes([
            (q[0] >> 8) as u8, (q[1] >> 8) as u8, (q[2] >> 8) as u8, (q[3] >> 8) as u8,
            (q[4] >> 8) as u8, (q[5] >> 8) as u8, (q[6] >> 8) as u8, (q[7] >> 8) as u8,
        ]))
        .to_le_bytes();
        [
            lo[0], lo[4], hi[0], hi[4], lo[1], lo[5], hi[1], hi[5],
            lo[2], lo[6], hi[2], hi[6], lo[3], lo[7], hi[3], hi[7],
        ]
    }

    fn shift_rows_u16(x: u16) -> u16 {
        (x & 0x000F)
            | ((x & 0x00E0) >> 1) | ((x & 0x0010) << 3)
            | ((x & 0x0C00) >> 2) | ((x & 0x0300) << 2)
            | ((x & 0x8000) >> 3) | ((x & 0x7000) << 1)
    }

    fn mix_columns_u16(q: &mut [u16; 8]) {
        let r1 = core::array::from_fn::<u16, 8, _>(|b| q[b].rotate_right(4));
        let s = core::array::from_fn::<u16, 8, _>(|b| q[b] ^ r1[b]);
        q[0] = s[7] ^ r1[0] ^ s[0].rotate_right(8);
        q[1] = s[0] ^ s[7] ^ r1[1] ^ s[1].rotate_right(8);
        q[2] = s[1] ^ r1[2] ^ s[2].rotate_right(8);
        q[3] = s[2] ^ s[7] ^ r1[3] ^ s[3].rotate_right(8);
        q[4] = s[3] ^ s[7] ^ r1[4] ^ s[4].rotate_right(8);
        q[5] = s[4] ^ r1[5] ^ s[5].rotate_right(8);
        q[6] = s[5] ^ r1[6] ^ s[6].rotate_right(8);
        q[7] = s[6] ^ r1[7] ^ s[7].rotate_right(8);
    }

    fn ctr_low_byte_planes_64(low0: u8, rk_byte: u8) -> [u64; 8] {
        let rem6 = (low0 & 63) as u32;
        let init6 = splat_bit_u64(low0 >> 6);
        let p6 = if rem6 == 0 { init6 } else { init6 ^ !((1u64 << (64 - rem6)) - 1) };
        let rem7 = (low0 & 127) as u32;
        let init7 = splat_bit_u64(low0 >> 7);
        let p7 = if rem7 <= 64 { init7 } else { init7 ^ !((1u64 << (128 - rem7)) - 1) };
        [
            0xAAAA_AAAA_AAAA_AAAAu64.rotate_right((low0 & 1) as u32) ^ splat_bit_u64(rk_byte),
            0xCCCC_CCCC_CCCC_CCCCu64.rotate_right((low0 & 3) as u32) ^ splat_bit_u64(rk_byte >> 1),
            0xF0F0_F0F0_F0F0_F0F0u64.rotate_right((low0 & 7) as u32) ^ splat_bit_u64(rk_byte >> 2),
            0xFF00_FF00_FF00_FF00u64.rotate_right((low0 & 15) as u32) ^ splat_bit_u64(rk_byte >> 3),
            0xFFFF_0000_FFFF_0000u64.rotate_right((low0 & 31) as u32) ^ splat_bit_u64(rk_byte >> 4),
            0xFFFF_FFFF_0000_0000u64.rotate_right(rem6) ^ splat_bit_u64(rk_byte >> 5),
            p6 ^ splat_bit_u64(rk_byte >> 6),
            p7 ^ splat_bit_u64(rk_byte >> 7),
        ]
    }

    fn add_ctr_64<const CENC64: bool>(ctr: [u8; 16]) -> [u8; 16] {
        if CENC64 {
            let mut out = ctr;
            let lo = u64::from_be_bytes(ctr[8..16].try_into().unwrap()).wrapping_add(64);
            out[8..16].copy_from_slice(&lo.to_be_bytes());
            out
        } else {
            u128::from_be_bytes(ctr).wrapping_add(64).to_be_bytes()
        }
    }

    fn pack_ctr_ark0_lanes<const N: usize, const CENC64: bool>(
        state: &mut BitsliceState<N>,
        mut ctr: [u8; 16],
        rk0: &[u8; 16],
    ) -> [u8; 16] {
        for lane in 0..N {
            let c0 = ctr;
            let c_next = add_ctr_64::<CENC64>(c0);
            ctr = c_next;
            let low0 = c0[15];
            if low0 <= 192 {
                for c in 0..4 {
                    let base = c * 4;
                    let (v0, v1, v2) = (c0[base] ^ rk0[base], c0[base + 1] ^ rk0[base + 1], c0[base + 2] ^ rk0[base + 2]);
                    for b in 0..8 {
                        state.r0[c][b][lane] = splat_bit_u64(v0 >> b);
                        state.r1[c][b][lane] = splat_bit_u64(v1 >> b);
                        state.r2[c][b][lane] = splat_bit_u64(v2 >> b);
                    }
                    if c < 3 {
                        let v3 = c0[base + 3] ^ rk0[base + 3];
                        for b in 0..8 {
                            state.r3[c][b][lane] = splat_bit_u64(v3 >> b);
                        }
                    }
                }
            } else {
                let k = 256u32 - (low0 as u32);
                let low_mask = (1u64 << k) - 1;
                let hi_mask = !low_mask;
                let split = |a: u8, n: u8, bit: usize| -> u64 {
                    (splat_bit_u64(a >> bit) & low_mask) | (splat_bit_u64(n >> bit) & hi_mask)
                };
                for c in 0..4 {
                    let base = c * 4;
                    for b in 0..8 {
                        state.r0[c][b][lane] = split(c0[base] ^ rk0[base], c_next[base] ^ rk0[base], b);
                        state.r1[c][b][lane] = split(c0[base + 1] ^ rk0[base + 1], c_next[base + 1] ^ rk0[base + 1], b);
                        state.r2[c][b][lane] = split(c0[base + 2] ^ rk0[base + 2], c_next[base + 2] ^ rk0[base + 2], b);
                    }
                    if c < 3 {
                        for b in 0..8 {
                            state.r3[c][b][lane] = split(c0[base + 3] ^ rk0[base + 3], c_next[base + 3] ^ rk0[base + 3], b);
                        }
                    }
                }
            }
            let p15 = ctr_low_byte_planes_64(low0, rk0[15]);
            for b in 0..8 {
                state.r3[3][b][lane] = p15[b];
            }
        }
        ctr
    }

    #[inline(never)]
    fn transpose_cell_lanes<const N: usize>(q: &mut [[u64; N]; 8]) {
        let [w0, w1, w2, w3, w4, w5, w6, w7] = q;
        for i in 0..N {
            let (mut a0, mut a1, mut a2, mut a3, mut a4, mut a5, mut a6, mut a7) =
                (w0[i], w1[i], w2[i], w3[i], w4[i], w5[i], w6[i], w7[i]);
            let t = ((a0 >> 1) ^ a1) & 0x5555_5555_5555_5555; a1 ^= t; a0 ^= t << 1;
            let t = ((a2 >> 1) ^ a3) & 0x5555_5555_5555_5555; a3 ^= t; a2 ^= t << 1;
            let t = ((a4 >> 1) ^ a5) & 0x5555_5555_5555_5555; a5 ^= t; a4 ^= t << 1;
            let t = ((a6 >> 1) ^ a7) & 0x5555_5555_5555_5555; a7 ^= t; a6 ^= t << 1;
            let t = ((a0 >> 2) ^ a2) & 0x3333_3333_3333_3333; a2 ^= t; a0 ^= t << 2;
            let t = ((a1 >> 2) ^ a3) & 0x3333_3333_3333_3333; a3 ^= t; a1 ^= t << 2;
            let t = ((a4 >> 2) ^ a6) & 0x3333_3333_3333_3333; a6 ^= t; a4 ^= t << 2;
            let t = ((a5 >> 2) ^ a7) & 0x3333_3333_3333_3333; a7 ^= t; a5 ^= t << 2;
            let t = ((a0 >> 4) ^ a4) & 0x0F0F_0F0F_0F0F_0F0F; a4 ^= t; a0 ^= t << 4;
            let t = ((a1 >> 4) ^ a5) & 0x0F0F_0F0F_0F0F_0F0F; a5 ^= t; a1 ^= t << 4;
            let t = ((a2 >> 4) ^ a6) & 0x0F0F_0F0F_0F0F_0F0F; a6 ^= t; a2 ^= t << 4;
            let t = ((a3 >> 4) ^ a7) & 0x0F0F_0F0F_0F0F_0F0F; a7 ^= t; a3 ^= t << 4;
            w0[i] = a0; w1[i] = a1; w2[i] = a2; w3[i] = a3;
            w4[i] = a4; w5[i] = a5; w6[i] = a6; w7[i] = a7;
        }
    }

    #[inline(never)]
    fn unpack_xor_lanes<const N: usize>(state: &mut BitsliceState<N>, dst: &mut [u8]) {
        for c in 0..4 {
            transpose_cell_lanes(&mut state.r0[c]);
            transpose_cell_lanes(&mut state.r1[c]);
            transpose_cell_lanes(&mut state.r2[c]);
            transpose_cell_lanes(&mut state.r3[c]);
        }
        for lane in 0..N {
            let lane_dst = &mut dst[lane * 1024..(lane + 1) * 1024];
            for r in 0..8 {
                let b0 = state.r0[0][r][lane].to_le_bytes();
                let b1 = state.r1[2][r][lane].to_le_bytes();
                let b2 = state.r2[0][r][lane].to_le_bytes();
                let b3 = state.r3[2][r][lane].to_le_bytes();
                let b4 = state.r0[1][r][lane].to_le_bytes();
                let b5 = state.r1[3][r][lane].to_le_bytes();
                let b6 = state.r2[1][r][lane].to_le_bytes();
                let b7 = state.r3[3][r][lane].to_le_bytes();
                let b8 = state.r0[2][r][lane].to_le_bytes();
                let b9 = state.r1[0][r][lane].to_le_bytes();
                let b10 = state.r2[2][r][lane].to_le_bytes();
                let b11 = state.r3[0][r][lane].to_le_bytes();
                let b12 = state.r0[3][r][lane].to_le_bytes();
                let b13 = state.r1[1][r][lane].to_le_bytes();
                let b14 = state.r2[3][r][lane].to_le_bytes();
                let b15 = state.r3[1][r][lane].to_le_bytes();
                for g in 0..8 {
                    let off = (g * 8 + r) * 16;
                    let ks = [
                        b0[g], b1[g], b2[g], b3[g], b4[g], b5[g], b6[g], b7[g],
                        b8[g], b9[g], b10[g], b11[g], b12[g], b13[g], b14[g], b15[g],
                    ];
                    let block_dst = &mut lane_dst[off..off + 16];
                    for j in 0..16 {
                        block_dst[j] ^= ks[j];
                    }
                }
            }
        }
    }

    pub struct BaselineAes128 {
        round_keys: [[u8; 16]; 11],
        round_keys_u16: [[u16; 8]; 11],
    }

    impl BaselineAes128 {
        pub fn new(key: &[u8; 16]) -> Self {
            let mut w = [[0u8; 4]; 44];
            for i in 0..4 {
                w[i] = [key[4 * i], key[4 * i + 1], key[4 * i + 2], key[4 * i + 3]];
            }
            for i in 4..44 {
                let mut temp = w[i - 1];
                if i % 4 == 0 {
                    temp = sub_word_ct([temp[1], temp[2], temp[3], temp[0]]);
                    temp[0] ^= AES_RCON[(i / 4) - 1];
                }
                w[i] = [
                    w[i - 4][0] ^ temp[0],
                    w[i - 4][1] ^ temp[1],
                    w[i - 4][2] ^ temp[2],
                    w[i - 4][3] ^ temp[3],
                ];
            }
            let mut round_keys = [[0u8; 16]; 11];
            let mut round_keys_u16 = [[0u16; 8]; 11];
            for r in 0..11 {
                for c in 0..4 {
                    round_keys[r][4 * c..4 * c + 4].copy_from_slice(&w[4 * r + c]);
                }
                round_keys_u16[r] = pack_block_u16(&round_keys[r]);
            }
            Self { round_keys, round_keys_u16 }
        }

        pub fn encrypt_block(&self, block: [u8; 16]) -> [u8; 16] {
            let mut q = pack_block_u16(&block);
            for b in 0..8 {
                q[b] ^= self.round_keys_u16[0][b];
            }
            for round in 1..=10 {
                sub_bytes_u16(&mut q);
                for b in 0..8 {
                    q[b] = shift_rows_u16(q[b]);
                }
                if round < 10 {
                    mix_columns_u16(&mut q);
                }
                for b in 0..8 {
                    q[b] ^= self.round_keys_u16[round][b];
                }
            }
            unpack_block_u16(&q)
        }

        fn ctr_apply_mode<const CENC64: bool>(&self, counter: &mut [u8; 16], data: &mut [u8]) {
            let mut offset = 0usize;
            if data.len() >= 8192 {
                let mut state = BitsliceState::<8>::zeroed();
                while data.len() - offset >= 8192 {
                    *counter = pack_ctr_ark0_lanes::<8, CENC64>(&mut state, *counter, &self.round_keys[0]);
                    aes128_rounds_lanes::<8>(&mut state, &self.round_keys);
                    unpack_xor_lanes::<8>(&mut state, &mut data[offset..offset + 8192]);
                    offset += 8192;
                }
            }
            if data.len() - offset >= 1024 {
                let mut state = BitsliceState::<1>::zeroed();
                while data.len() - offset >= 1024 {
                    *counter = pack_ctr_ark0_lanes::<1, CENC64>(&mut state, *counter, &self.round_keys[0]);
                    aes128_rounds_lanes::<1>(&mut state, &self.round_keys);
                    unpack_xor_lanes::<1>(&mut state, &mut data[offset..offset + 1024]);
                    offset += 1024;
                }
            }
            while offset < data.len() {
                let ks = self.encrypt_block(*counter);
                if CENC64 {
                    let lo = u64::from_be_bytes(counter[8..16].try_into().unwrap()).wrapping_add(1);
                    counter[8..16].copy_from_slice(&lo.to_be_bytes());
                } else {
                    *counter = u128::from_be_bytes(*counter).wrapping_add(1).to_be_bytes();
                }
                let n = (data.len() - offset).min(16);
                for i in 0..n {
                    data[offset + i] ^= ks[i];
                }
                offset += n;
            }
        }
    }

    pub fn aes128_ctr_apply(key: &[u8; 16], initial_counter: [u8; 16], data: &mut [u8]) {
        let cipher = BaselineAes128::new(key);
        let mut counter = initial_counter;
        cipher.ctr_apply_mode::<false>(&mut counter, data);
    }

    pub fn cenc_ctr_apply_subsamples(
        key: &[u8; 16],
        iv: &[u8],
        subsamples: &[CencSubsample],
        sample: &mut [u8],
    ) -> Result<(), EmeError> {
        let mut counter = [0u8; 16];
        match iv.len() {
            8 => counter[0..8].copy_from_slice(iv),
            16 => counter.copy_from_slice(iv),
            other => return Err(EmeError::InvalidIvLength(other)),
        }
        let cipher = BaselineAes128::new(key);
        if subsamples.is_empty() {
            cipher.ctr_apply_mode::<true>(&mut counter, sample);
            return Ok(());
        }
        let mut total = 0usize;
        for sub in subsamples {
            total = total
                .checked_add(sub.clear_bytes as usize)
                .and_then(|t| t.checked_add(sub.encrypted_bytes as usize))
                .ok_or(EmeError::InvalidSubsampleLayout)?;
        }
        if total != sample.len() {
            return Err(EmeError::InvalidSubsampleLayout);
        }
        let mut pos = 0usize;
        let mut ks_block = [0u8; 16];
        let mut ks_used = 16usize;
        for sub in subsamples {
            pos += sub.clear_bytes as usize;
            let enc_end = pos + sub.encrypted_bytes as usize;
            if ks_used < 16 && pos < enc_end {
                let take = (enc_end - pos).min(16 - ks_used);
                for i in 0..take {
                    sample[pos + i] ^= ks_block[ks_used + i];
                }
                pos += take;
                ks_used += take;
            }
            if ks_used == 16 && enc_end - pos >= 1024 {
                let bulk_len = ((enc_end - pos) / 1024) * 1024;
                cipher.ctr_apply_mode::<true>(&mut counter, &mut sample[pos..pos + bulk_len]);
                pos += bulk_len;
            }
            while pos < enc_end {
                if ks_used == 16 {
                    ks_block = cipher.encrypt_block(counter);
                    let lo = u64::from_be_bytes(counter[8..16].try_into().unwrap()).wrapping_add(1);
                    counter[8..16].copy_from_slice(&lo.to_be_bytes());
                    ks_used = 0;
                }
                let take = (enc_end - pos).min(16 - ks_used);
                for i in 0..take {
                    sample[pos + i] ^= ks_block[ks_used + i];
                }
                pos += take;
                ks_used += take;
            }
        }
        Ok(())
    }

    pub struct BaselineMediaKeys {
        keys: BTreeMap<[u8; 16], [u8; 16]>,
    }

    impl BaselineMediaKeys {
        pub fn new() -> Self {
            Self { keys: BTreeMap::new() }
        }
        pub fn insert(&mut self, kid: [u8; 16], key: [u8; 16]) {
            self.keys.insert(kid, key);
        }
        pub fn decrypt_cenc_sample(
            &self,
            kid: &[u8; 16],
            iv: &[u8],
            subsamples: &[CencSubsample],
            sample: &mut [u8],
        ) -> Result<(), EmeError> {
            let key = self.keys.get(kid).ok_or(EmeError::UnknownKeyId(*kid))?;
            cenc_ctr_apply_subsamples(key, iv, subsamples, sample)
        }
    }

    // --- Verbatim origin/master HwSurfacePool & DecodedPictureBuffer ---
    #[derive(Clone)]
    struct BaseSlot {
        id: SurfaceId,
        generation: u64,
        dmabuf_handle: u64,
        in_flight_decode: bool,
        in_flight_encode: bool,
        dpb_ref_count: u32,
        display_ref_count: u32,
        decode_fence: SyncFence,
        present_fence: SyncFence,
    }

    pub struct BaselineSurfacePool {
        config: SurfacePoolConfig,
        planes: [Option<PlaneDescriptor>; 3],
        plane_count: usize,
        slots: Vec<BaseSlot>,
        ring_cursor: usize,
        next_decode_fence: u64,
        next_present_fence: u64,
        completed_decode_fence: u64,
        completed_present_fence: u64,
    }

    impl BaselineSurfacePool {
        pub fn new(config: SurfacePoolConfig) -> Self {
            let (planes, plane_count, bytes_per_surface) =
                sex_codecs::hw_video_dpb::compute_surface_planes(
                    config.width,
                    config.height,
                    config.layout,
                    config.stride_alignment,
                )
                .unwrap();
            let count = config
                .max_surfaces
                .min((config.max_vram_bytes / bytes_per_surface) as usize);
            let mut slots = Vec::with_capacity(count);
            for i in 0..count {
                slots.push(BaseSlot {
                    id: SurfaceId(i as u32),
                    generation: 0,
                    dmabuf_handle: config.base_dmabuf_handle + i as u64,
                    in_flight_decode: false,
                    in_flight_encode: false,
                    dpb_ref_count: 0,
                    display_ref_count: 0,
                    decode_fence: SyncFence(0),
                    present_fence: SyncFence(0),
                });
            }
            Self {
                config,
                planes,
                plane_count,
                slots,
                ring_cursor: 0,
                next_decode_fence: 1,
                next_present_fence: 1,
                completed_decode_fence: 0,
                completed_present_fence: 0,
            }
        }

        fn is_reclaimable(&self, s: &BaseSlot) -> bool {
            !s.in_flight_decode
                && !s.in_flight_encode
                && s.dpb_ref_count == 0
                && s.display_ref_count == 0
                && self.completed_decode_fence >= s.decode_fence.0
                && self.completed_present_fence >= s.present_fence.0
        }

        pub fn free_count(&self) -> usize {
            self.slots.iter().filter(|s| self.is_reclaimable(s)).count()
        }

        pub fn total_dpb_refs(&self) -> u64 {
            self.slots.iter().map(|s| u64::from(s.dpb_ref_count)).sum()
        }

        pub fn total_display_refs(&self) -> u64 {
            self.slots.iter().map(|s| u64::from(s.display_ref_count)).sum()
        }

        pub fn signal_decode_fence(&mut self, fence: SyncFence) {
            if fence.0 > self.completed_decode_fence {
                self.completed_decode_fence = fence.0;
            }
        }

        pub fn acquire_decode_surface(&mut self) -> Result<(SurfaceHandle, SyncFence), HwVideoError> {
            let len = self.slots.len();
            for offset in 0..len {
                let idx = (self.ring_cursor + offset) % len;
                if self.is_reclaimable(&self.slots[idx]) {
                    let fence = SyncFence(self.next_decode_fence);
                    self.next_decode_fence = self.next_decode_fence.saturating_add(1);
                    let slot = &mut self.slots[idx];
                    slot.generation = slot.generation.saturating_add(1);
                    slot.in_flight_decode = true;
                    slot.decode_fence = fence;
                    let handle = SurfaceHandle { id: slot.id, generation: slot.generation };
                    self.ring_cursor = (idx + 1) % len;
                    return Ok((handle, fence));
                }
            }
            Err(HwVideoError::SurfacePoolExhausted)
        }

        pub fn finish_engine_submission(&mut self, h: SurfaceHandle) -> Result<(), HwVideoError> {
            let slot = &mut self.slots[h.id.0 as usize];
            slot.in_flight_decode = false;
            slot.in_flight_encode = false;
            Ok(())
        }

        pub fn add_dpb_ref(&mut self, h: SurfaceHandle) -> Result<u32, HwVideoError> {
            let slot = &mut self.slots[h.id.0 as usize];
            slot.dpb_ref_count += 1;
            Ok(slot.dpb_ref_count)
        }

        pub fn release_dpb_ref(&mut self, h: SurfaceHandle) -> Result<u32, HwVideoError> {
            let slot = &mut self.slots[h.id.0 as usize];
            slot.dpb_ref_count -= 1;
            Ok(slot.dpb_ref_count)
        }

        pub fn add_display_ref(&mut self, h: SurfaceHandle) -> Result<(u32, SyncFence), HwVideoError> {
            let fence = SyncFence(self.next_present_fence);
            self.next_present_fence += 1;
            let slot = &mut self.slots[h.id.0 as usize];
            slot.display_ref_count += 1;
            slot.present_fence = fence;
            Ok((slot.display_ref_count, fence))
        }

        pub fn release_display_ref_and_signal(&mut self, h: SurfaceHandle) -> Result<u32, HwVideoError> {
            let slot = &mut self.slots[h.id.0 as usize];
            slot.display_ref_count -= 1;
            if slot.display_ref_count == 0 {
                slot.present_fence = SyncFence(0);
            }
            Ok(slot.display_ref_count)
        }

        pub fn export_zero_copy_frame(
            &self,
            h: SurfaceHandle,
            pts_us: i64,
            dts_us: i64,
            duration_us: u32,
        ) -> Result<ZeroCopyVideoFrame, HwVideoError> {
            let slot = &self.slots[h.id.0 as usize];
            let mut plane_slice = Vec::with_capacity(self.plane_count);
            for i in 0..self.plane_count {
                if let Some(p) = self.planes[i] {
                    plane_slice.push(p);
                }
            }
            Ok(ZeroCopyVideoFrame::new(
                self.config.width,
                self.config.height,
                pts_us,
                dts_us,
                duration_us,
                self.config.layout,
                ColorPrimaries::Bt709,
                None,
                BufferHandle::DmaBuf {
                    handle_id: slot.dmabuf_handle,
                    modifier: self.config.drm_modifier,
                },
                &plane_slice,
            )?)
        }
    }

    #[derive(Clone, Copy)]
    struct BaseDpbEntry {
        surface: SurfaceHandle,
        decode_fence: SyncFence,
        poc: i32,
        frame_num: u32,
        pts_us: i64,
        dts_us: i64,
        duration_us: u32,
        slice_type: PictureSliceType,
        ref_kind: ReferenceKind,
        needs_output: bool,
        decode_order: u64,
        holds_entry_dpb_ref: bool,
    }

    pub struct BaselineDpb {
        config: DpbConfig,
        entries: Vec<BaseDpbEntry>,
        av1_ref_slots: [Option<(SurfaceHandle, SyncFence, i32)>; AV1_NUM_REF_FRAMES],
        next_decode_order: u64,
    }

    impl BaselineDpb {
        pub fn new(config: DpbConfig) -> Self {
            Self {
                config,
                entries: Vec::with_capacity(config.max_dpb_frames),
                av1_ref_slots: [None; AV1_NUM_REF_FRAMES],
                next_decode_order: 0,
            }
        }

        fn pending_output_count(&self) -> usize {
            self.entries.iter().filter(|e| e.needs_output).count()
        }

        fn active_ref_count(&self) -> usize {
            self.entries.iter().filter(|e| e.ref_kind != ReferenceKind::NonReference).count()
        }

        pub fn insert_picture(
            &mut self,
            pool: &mut BaselineSurfacePool,
            pic: DecodedPictureMeta,
        ) -> Result<Vec<EmittedPicture>, HwVideoError> {
            let mut emitted = Vec::new();
            if pic.slice_type == PictureSliceType::Idr {
                emitted.extend(self.drain_all(pool)?);
            }
            if self.config.codec != HwVideoCodec::Av1 && pic.ref_kind != ReferenceKind::NonReference {
                while self.active_ref_count() >= self.config.max_ref_frames {
                    if !self.evict_oldest_short_term_ref(pool)? {
                        break;
                    }
                }
            }
            if self.config.codec == HwVideoCodec::Av1 && pic.av1_refresh_frame_flags != 0 {
                for slot_idx in 0..AV1_NUM_REF_FRAMES {
                    if (pic.av1_refresh_frame_flags & (1u8 << slot_idx)) != 0 {
                        pool.add_dpb_ref(pic.surface)?;
                        if let Some((old_s, _, _)) = self.av1_ref_slots[slot_idx] {
                            pool.release_dpb_ref(old_s)?;
                        }
                        self.av1_ref_slots[slot_idx] = Some((pic.surface, pic.decode_fence, pic.poc));
                    }
                }
            }
            let keep = pic.needs_output
                || (self.config.codec != HwVideoCodec::Av1 && pic.ref_kind != ReferenceKind::NonReference);
            if keep {
                while self.entries.len() >= self.config.max_dpb_frames {
                    if let Some(p) = self.emit_lowest_poc(pool)? {
                        emitted.push(p);
                        self.prune_unused_entries(pool)?;
                    } else if !self.evict_oldest_short_term_ref(pool)? {
                        break;
                    }
                }
                pool.add_dpb_ref(pic.surface)?;
                let ord = self.next_decode_order;
                self.next_decode_order += 1;
                self.entries.push(BaseDpbEntry {
                    surface: pic.surface,
                    decode_fence: pic.decode_fence,
                    poc: pic.poc,
                    frame_num: pic.frame_num,
                    pts_us: pic.pts_us,
                    dts_us: pic.dts_us,
                    duration_us: pic.duration_us,
                    slice_type: pic.slice_type,
                    ref_kind: if self.config.codec == HwVideoCodec::Av1 {
                        ReferenceKind::NonReference
                    } else {
                        pic.ref_kind
                    },
                    needs_output: pic.needs_output,
                    decode_order: ord,
                    holds_entry_dpb_ref: true,
                });
            }
            while self.pending_output_count() > self.config.max_num_reorder_frames {
                if let Some(p) = self.emit_lowest_poc(pool)? {
                    emitted.push(p);
                } else {
                    break;
                }
            }
            self.prune_unused_entries(pool)?;
            Ok(emitted)
        }

        pub fn build_ref_lists(&self, current_poc: i32) -> ReferencePictureLists {
            let mut st_before = Vec::new();
            let mut st_after = Vec::new();
            let mut lt_refs = Vec::new();
            for e in &self.entries {
                match e.ref_kind {
                    ReferenceKind::NonReference => {}
                    ReferenceKind::ShortTerm => {
                        let item = RefPicEntry {
                            surface: e.surface,
                            poc: e.poc,
                            frame_num: e.frame_num,
                            ref_kind: e.ref_kind,
                        };
                        if e.poc < current_poc {
                            st_before.push(item);
                        } else {
                            st_after.push(item);
                        }
                    }
                    ReferenceKind::LongTerm(lt_num) => {
                        lt_refs.push((
                            lt_num,
                            RefPicEntry {
                                surface: e.surface,
                                poc: e.poc,
                                frame_num: e.frame_num,
                                ref_kind: e.ref_kind,
                            },
                        ));
                    }
                }
            }
            st_before.sort_by(|a, b| b.poc.cmp(&a.poc));
            st_after.sort_by(|a, b| a.poc.cmp(&b.poc));
            lt_refs.sort_by_key(|(n, _)| *n);
            let mut l0 = Vec::with_capacity(st_before.len() + st_after.len() + lt_refs.len());
            l0.extend(st_before.iter().copied());
            l0.extend(st_after.iter().copied());
            l0.extend(lt_refs.iter().map(|(_, x)| *x));
            let mut l1 = Vec::with_capacity(st_before.len() + st_after.len() + lt_refs.len());
            l1.extend(st_after.iter().copied());
            l1.extend(st_before.iter().copied());
            l1.extend(lt_refs.iter().map(|(_, x)| *x));
            ReferencePictureLists { l0, l1 }
        }

        pub fn drain_all(
            &mut self,
            pool: &mut BaselineSurfacePool,
        ) -> Result<Vec<EmittedPicture>, HwVideoError> {
            let mut emitted = Vec::new();
            while let Some(p) = self.emit_lowest_poc(pool)? {
                emitted.push(p);
            }
            for e in self.entries.drain(..) {
                if e.holds_entry_dpb_ref {
                    pool.release_dpb_ref(e.surface)?;
                }
            }
            for slot in &mut self.av1_ref_slots {
                if let Some((s, _, _)) = slot.take() {
                    pool.release_dpb_ref(s)?;
                }
            }
            Ok(emitted)
        }

        fn emit_lowest_poc(
            &mut self,
            pool: &mut BaselineSurfacePool,
        ) -> Result<Option<EmittedPicture>, HwVideoError> {
            let mut best_idx: Option<usize> = None;
            for (idx, entry) in self.entries.iter().enumerate() {
                if !entry.needs_output {
                    continue;
                }
                let better = match best_idx {
                    None => true,
                    Some(b) => {
                        let prev = &self.entries[b];
                        (entry.poc, entry.decode_order) < (prev.poc, prev.decode_order)
                    }
                };
                if better {
                    best_idx = Some(idx);
                }
            }
            let Some(idx) = best_idx else { return Ok(None); };
            let entry = &mut self.entries[idx];
            entry.needs_output = false;
            let (_, present_fence) = pool.add_display_ref(entry.surface)?;
            Ok(Some(EmittedPicture {
                surface: entry.surface,
                decode_fence: entry.decode_fence,
                present_fence,
                poc: entry.poc,
                pts_us: entry.pts_us,
                dts_us: entry.dts_us,
                duration_us: entry.duration_us,
                slice_type: entry.slice_type,
            }))
        }

        fn evict_oldest_short_term_ref(
            &mut self,
            pool: &mut BaselineSurfacePool,
        ) -> Result<bool, HwVideoError> {
            let mut oldest: Option<usize> = None;
            for (idx, e) in self.entries.iter().enumerate() {
                if e.ref_kind != ReferenceKind::ShortTerm {
                    continue;
                }
                if oldest.map_or(true, |o| e.decode_order < self.entries[o].decode_order) {
                    oldest = Some(idx);
                }
            }
            let Some(idx) = oldest else { return Ok(false); };
            self.entries[idx].ref_kind = ReferenceKind::NonReference;
            self.prune_unused_entries(pool)?;
            Ok(true)
        }

        fn prune_unused_entries(&mut self, pool: &mut BaselineSurfacePool) -> Result<(), HwVideoError> {
            let mut i = 0;
            while i < self.entries.len() {
                if !self.entries[i].needs_output && self.entries[i].ref_kind == ReferenceKind::NonReference {
                    let removed = self.entries.remove(i);
                    if removed.holds_entry_dpb_ref {
                        pool.release_dpb_ref(removed.surface)?;
                    }
                } else {
                    i += 1;
                }
            }
            Ok(())
        }
    }
}

// ============================================================================
// 1. Cross-Arch Exact Parity Tests (Baseline vs Optimized)
// ============================================================================

#[test]
fn parity_aes128_ctr_and_cenc_all_alignments_and_wraps() {
    let key: [u8; 16] = [
        0x2b, 0x7e, 0x15, 0x16, 0x28, 0xae, 0xd2, 0xa6,
        0xab, 0xf7, 0x15, 0x88, 0x09, 0xcf, 0x4f, 0x3c,
    ];
    // Test every alignment mod 64, 8-byte IV, 16-byte IV, lower-64 wrap, and full-128 wrap.
    let ivs_16: [[u8; 16]; 10] = [
        [0x00; 16],
        [0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70, 0x80, 0, 0, 0, 0, 0, 0, 0, 0x00],
        [0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70, 0x80, 0, 0, 0, 0, 0, 0, 0, 0x01],
        [0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70, 0x80, 0, 0, 0, 0, 0, 0, 0, 0x3f],
        [0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70, 0x80, 0, 0, 0, 0, 0, 0, 0, 0x40],
        [0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70, 0x80, 0, 0, 0, 0, 0, 0, 0, 0x7f],
        [0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70, 0x80, 0, 0, 0, 0, 0, 0, 0, 0xc0],
        [0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70, 0x80, 0, 0, 0, 0, 0, 0, 0, 0xff],
        [0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF, 0x11, 0x22, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xC0],
        [0xFF; 16],
    ];
    let lengths = [
        0usize, 1, 15, 16, 17, 63, 64, 65, 511, 1023, 1024, 1025, 2047, 2048, 2049, 8191, 8192,
        8193, 17_555,
    ];

    // Single-block ECB parity (exercises sub_word_ct + encrypt_block).
    let base_aes = baseline::BaselineAes128::new(&key);
    let opt_aes = Aes128::new(&key);
    for iv in &ivs_16 {
        assert_eq!(opt_aes.encrypt_block(*iv), base_aes.encrypt_block(*iv));
    }

    for &iv in &ivs_16 {
        for &len in &lengths {
            let input: Vec<u8> = (0..len).map(|i| ((i.wrapping_mul(41) + 19) & 0xFF) as u8).collect();

            let mut base_ctr = input.clone();
            let mut opt_ctr = input.clone();
            baseline::aes128_ctr_apply(&key, iv, &mut base_ctr);
            aes128_ctr_apply(&key, iv, &mut opt_ctr);
            assert_eq!(opt_ctr, base_ctr, "ctr128 parity failed len={len} iv={iv:02x?}");

            let mut base_cenc = input.clone();
            let mut opt_cenc = input.clone();
            baseline::cenc_ctr_apply_subsamples(&key, &iv, &[], &mut base_cenc).unwrap();
            cenc_ctr_apply_subsamples(&key, &iv, &[], &mut opt_cenc).unwrap();
            assert_eq!(opt_cenc, base_cenc, "cenc64 parity failed len={len} iv={iv:02x?}");
        }
    }

    // Complex multi-subsample CENC with tiny, medium, zero-length, and bulk spans crossing 64-bit wrap.
    let subsamples = [
        CencSubsample { clear_bytes: 0, encrypted_bytes: 0 },
        CencSubsample { clear_bytes: 12, encrypted_bytes: 0 },
        CencSubsample { clear_bytes: 3, encrypted_bytes: 17 },
        CencSubsample { clear_bytes: 5, encrypted_bytes: 253 },
        CencSubsample { clear_bytes: 9, encrypted_bytes: 1029 },
        CencSubsample { clear_bytes: 4, encrypted_bytes: 9_111 },
        CencSubsample { clear_bytes: 11, encrypted_bytes: 63 },
        CencSubsample { clear_bytes: 7, encrypted_bytes: 64 },
        CencSubsample { clear_bytes: 1, encrypted_bytes: 65 },
        CencSubsample { clear_bytes: 2, encrypted_bytes: 15 },
    ];
    let total: usize = subsamples
        .iter()
        .map(|s| s.clear_bytes as usize + s.encrypted_bytes as usize)
        .sum();
    let sample_orig: Vec<u8> = (0..total).map(|i| ((i * 73 + 5) & 0xFF) as u8).collect();

    for iv in [&ivs_16[1][..8], &ivs_16[8][..], &ivs_16[9][..]] {
        let mut base_s = sample_orig.clone();
        let mut opt_s = sample_orig.clone();
        baseline::cenc_ctr_apply_subsamples(&key, iv, &subsamples, &mut base_s).unwrap();
        cenc_ctr_apply_subsamples(&key, iv, &subsamples, &mut opt_s).unwrap();
        assert_eq!(opt_s, base_s, "multi-subsample parity failed for iv len {}", iv.len());
    }
}

#[test]
fn parity_hybrid_abr_and_clearkey_json_and_base64() {
    // 10-rung ladder covering 360p -> 8K60 HDR10.
    let rungs: Vec<VideoRung> = [
        ("360p", 640, 360, 30, 600_000, false),
        ("480p", 854, 480, 30, 1_200_000, false),
        ("720p", 1280, 720, 30, 2_800_000, false),
        ("720p60", 1280, 720, 60, 4_200_000, false),
        ("1080p", 1920, 1080, 30, 5_500_000, false),
        ("1080p60", 1920, 1080, 60, 8_000_000, false),
        ("1440p60", 2560, 1440, 60, 14_000_000, false),
        ("4k30", 3840, 2160, 30, 18_000_000, true),
        ("4k60_hdr10", 3840, 2160, 60, 28_000_000, true),
        ("8k60_hdr10", 7680, 4320, 60, 60_000_000, true),
    ]
    .into_iter()
    .map(|(id, w, h, fps, br, hdr)| VideoRung {
        id,
        width: w,
        height: h,
        fps,
        bitrate_bps: br,
        hdr10: hdr,
        pixel_layout: if hdr { PixelPlaneLayout::P010Hdr10 } else { PixelPlaneLayout::Nv12 },
        color_primaries: if hdr { ColorPrimaries::Bt2020Pq } else { ColorPrimaries::Bt709 },
    })
    .collect();
    let ladder = AbrLadder::new(rungs).unwrap();
    let mut base_abr = baseline::BaselineHybridAbr::new(ladder.clone());
    let mut opt_abr = HybridAbrController::new(ladder);

    // Drive varied network throughput + buffer trajectories (ramp, steady, drop, panic, recovery).
    let trace: &[(u64, u64, f64)] = &[
        (1_000_000, 1_000, 6.0),
        (5_000_000, 1_000, 10.0),
        (9_000_000, 1_000, 16.0),
        (9_000_000, 1_000, 18.5),
        (9_000_000, 1_000, 19.5),
        (9_000_000, 1_000, 20.0),
        (9_000_000, 1_000, 20.0),
        (2_000_000, 1_000, 12.0),
        (500_000, 1_000, 1.5),
        (4_000_000, 1_000, 8.0),
        (4_000_000, 1_000, 14.0),
        (4_000_000, 1_000, 19.0),
        (0, 0, f64::NAN),
        (0, 0, -5.0),
    ];
    for &(bytes, ms, buf_s) in trace {
        base_abr.record_download_sample(bytes, ms);
        opt_abr.record_download_sample(bytes, ms);
        let (bi, br, bbw) = base_abr.select_rung(buf_s);
        let odec = opt_abr.select_rung(buf_s);
        assert_eq!((odec.rung_index, odec.reason, odec.estimated_bandwidth_bps), (bi, br, bbw));
    }

    // Base64url round-trip for all lengths 0..=32 and all alphabet symbols.
    for len in 0..=32usize {
        let data: Vec<u8> = (0..len).map(|i| ((i * 19 + 0x5A) & 0xFF) as u8).collect();
        let enc = encode_base64url(&data);
        let dec = decode_base64url(&enc).unwrap();
        assert_eq!(dec, data);
    }

    // Multi-key ClearKey JSON license parity.
    let mut keys_json = String::from("{\"keys\":[");
    for k in 0..16u8 {
        if k > 0 {
            keys_json.push(',');
        }
        let kid = [k.wrapping_mul(7).wrapping_add(1); 16];
        let key = [k.wrapping_mul(13).wrapping_add(3); 16];
        keys_json.push_str(&format!(
            "{{\"kty\":\"oct\",\"kid\":\"{}\",\"k\":\"{}\"}}",
            encode_base64url(&kid),
            encode_base64url(&key)
        ));
    }
    keys_json.push_str("]}");
    let base_pairs = baseline::parse_clearkey_license(keys_json.as_bytes()).unwrap();
    let opt_pairs = parse_clearkey_license(keys_json.as_bytes()).unwrap();
    assert_eq!(opt_pairs, base_pairs);
}

#[test]
fn parity_surface_pool_and_dpb_full_gop_trace() {
    let pool_cfg = SurfacePoolConfig::preset_4k60_nv12(16, 256 * 1024 * 1024);
    let dpb_cfg = DpbConfig {
        codec: HwVideoCodec::Hevc,
        max_dpb_frames: 8,
        max_ref_frames: 4,
        max_num_reorder_frames: 3,
    };
    let mut base_pool = baseline::BaselineSurfacePool::new(pool_cfg);
    let mut opt_pool = HwSurfacePool::new(pool_cfg).unwrap();
    let mut base_dpb = baseline::BaselineDpb::new(dpb_cfg);
    let mut opt_dpb = DecodedPictureBuffer::new(dpb_cfg).unwrap();

    // 4 GOPs of hierarchical B-frames with IDR resets + duplicate POC tie-break checks.
    let gop_pattern: &[(i32, PictureSliceType, ReferenceKind)] = &[
        (0, PictureSliceType::Idr, ReferenceKind::ShortTerm),
        (4, PictureSliceType::P, ReferenceKind::ShortTerm),
        (2, PictureSliceType::B, ReferenceKind::ShortTerm),
        (1, PictureSliceType::B, ReferenceKind::NonReference),
        (3, PictureSliceType::B, ReferenceKind::NonReference),
        (8, PictureSliceType::P, ReferenceKind::ShortTerm),
        (6, PictureSliceType::B, ReferenceKind::ShortTerm),
        (5, PictureSliceType::B, ReferenceKind::NonReference),
        (7, PictureSliceType::B, ReferenceKind::NonReference),
        (12, PictureSliceType::P, ReferenceKind::ShortTerm),
        (10, PictureSliceType::B, ReferenceKind::ShortTerm),
        (9, PictureSliceType::B, ReferenceKind::NonReference),
        (11, PictureSliceType::B, ReferenceKind::NonReference),
    ];

    for gop in 0..4u32 {
        for (idx, &(poc, slice_type, ref_kind)) in gop_pattern.iter().enumerate() {
            let (bs, bf) = base_pool.acquire_decode_surface().unwrap();
            let (os, of) = opt_pool.acquire_decode_surface().unwrap();
            assert_eq!((os, of), (bs, bf));

            base_pool.finish_engine_submission(bs).unwrap();
            opt_pool.finish_engine_submission(os).unwrap();
            base_pool.signal_decode_fence(bf);
            opt_pool.signal_decode_fence(of);

            let frame_num = gop * 16 + idx as u32;
            let meta = DecodedPictureMeta {
                surface: os,
                decode_fence: of,
                poc,
                frame_num,
                pts_us: (poc as i64) * 16_667,
                dts_us: (frame_num as i64) * 16_667,
                duration_us: 16_667,
                slice_type,
                ref_kind,
                needs_output: true,
                av1_refresh_frame_flags: 0,
            };

            let base_out = base_dpb.insert_picture(&mut base_pool, meta).unwrap();
            let opt_out = opt_dpb.insert_picture(&mut opt_pool, meta).unwrap();
            assert_eq!(opt_out, base_out);

            let base_lists = base_dpb.build_ref_lists(poc);
            let opt_lists = opt_dpb.build_ref_lists(poc);
            assert_eq!(opt_lists, base_lists);

            for pic in &opt_out {
                let bz = base_pool
                    .export_zero_copy_frame(pic.surface, pic.pts_us, pic.dts_us, pic.duration_us)
                    .unwrap();
                let oz = opt_pool
                    .export_zero_copy_frame(
                        pic.surface,
                        pic.pts_us,
                        pic.dts_us,
                        pic.duration_us,
                        ColorPrimaries::Bt709,
                        None,
                    )
                    .unwrap();
                assert_eq!(oz, bz);

                base_pool.release_display_ref_and_signal(pic.surface).unwrap();
                opt_pool.release_display_ref_and_signal(pic.surface).unwrap();
            }

            assert_eq!(opt_pool.free_count(), base_pool.free_count());
            assert_eq!(opt_pool.total_dpb_refs(), base_pool.total_dpb_refs());
            assert_eq!(opt_pool.total_display_refs(), base_pool.total_display_refs());
        }
    }

    let base_drain = base_dpb.drain_all(&mut base_pool).unwrap();
    let opt_drain = opt_dpb.drain_all(&mut opt_pool).unwrap();
    assert_eq!(opt_drain, base_drain);
    for pic in opt_drain {
        base_pool.release_display_ref_and_signal(pic.surface).unwrap();
        opt_pool.release_display_ref_and_signal(pic.surface).unwrap();
    }
    assert_eq!(opt_pool.free_count(), opt_pool.capacity());
    assert_eq!(opt_pool.total_dpb_refs(), 0);
    assert_eq!(opt_pool.total_display_refs(), 0);
}

// ============================================================================
// 2. Adversarial & Edge-Case Hardening Tests
// ============================================================================

#[test]
fn edge_cases_poc_extremes_dpb_longterm_saturation_and_stale_atomicity() {
    let mut pool = HwSurfacePool::new(SurfacePoolConfig {
        width: 1920,
        height: 1080,
        layout: PixelPlaneLayout::Nv12,
        stride_alignment: 256,
        max_surfaces: 8,
        max_vram_bytes: 128 * 1024 * 1024,
        base_dmabuf_handle: 0x7000,
        drm_modifier: 0,
    })
    .unwrap();
    let mut dpb = DecodedPictureBuffer::new(DpbConfig {
        codec: HwVideoCodec::H264,
        max_dpb_frames: 2,
        max_ref_frames: 2,
        max_num_reorder_frames: 1,
    })
    .unwrap();

    // 1. Extreme POC wrap values (`i32::MIN`, `-1`, `0`, `i32::MAX`) must never overflow!
    let (s0, f0) = pool.acquire_decode_surface().unwrap();
    pool.finish_engine_submission(s0).unwrap();
    pool.signal_decode_fence(f0);
    let _ = dpb
        .insert_picture(
            &mut pool,
            DecodedPictureMeta {
                surface: s0,
                decode_fence: f0,
                poc: i32::MIN,
                frame_num: 0,
                pts_us: 0,
                dts_us: 0,
                duration_us: 16_667,
                slice_type: PictureSliceType::Idr,
                ref_kind: ReferenceKind::ShortTerm,
                needs_output: true,
                av1_refresh_frame_flags: 0,
            },
        )
        .unwrap();

    let (s1, f1) = pool.acquire_decode_surface().unwrap();
    pool.finish_engine_submission(s1).unwrap();
    pool.signal_decode_fence(f1);
    let out1 = dpb
        .insert_picture(
            &mut pool,
            DecodedPictureMeta {
                surface: s1,
                decode_fence: f1,
                poc: i32::MAX,
                frame_num: 1,
                pts_us: 16_667,
                dts_us: 16_667,
                duration_us: 16_667,
                slice_type: PictureSliceType::P,
                ref_kind: ReferenceKind::ShortTerm,
                needs_output: true,
                av1_refresh_frame_flags: 0,
            },
        )
        .unwrap();
    assert_eq!(out1.len(), 1);
    assert_eq!(out1[0].poc, i32::MIN);
    pool.release_display_ref_and_signal(out1[0].surface).unwrap();

    // Ref list construction with i32::MIN and i32::MAX must never overflow.
    let lists = dpb.build_ref_lists(0);
    assert_eq!(lists.l0.iter().map(|r| r.poc).collect::<Vec<_>>(), vec![i32::MIN, i32::MAX]);
    assert_eq!(lists.l1.iter().map(|r| r.poc).collect::<Vec<_>>(), vec![i32::MAX, i32::MIN]);

    // 2. Pin ALL 2 DPB slots as LongTerm refs (adversarial saturation).
    dpb.mark_long_term(s0.id, 0).unwrap();
    dpb.mark_long_term(s1.id, 1).unwrap();

    // Inserting a 3rd picture into a 100% LongTerm-saturated DPB must NEVER panic or exceed max_dpb_frames!
    let (s2, f2) = pool.acquire_decode_surface().unwrap();
    pool.finish_engine_submission(s2).unwrap();
    pool.signal_decode_fence(f2);
    let out2 = dpb
        .insert_picture(
            &mut pool,
            DecodedPictureMeta {
                surface: s2,
                decode_fence: f2,
                poc: 5,
                frame_num: 2,
                pts_us: 33_334,
                dts_us: 33_334,
                duration_us: 16_667,
                slice_type: PictureSliceType::P,
                ref_kind: ReferenceKind::ShortTerm,
                needs_output: true,
                av1_refresh_frame_flags: 0,
            },
        )
        .unwrap();
    for p in out2 {
        pool.release_display_ref_and_signal(p.surface).unwrap();
    }
    assert!(dpb.len() <= dpb.config().max_dpb_frames);

    // 3. Stale-handle atomicity: IDR insert with stale surface handle must fail WITHOUT draining DPB!
    let before_len = dpb.len();
    let before_refs = pool.total_dpb_refs();
    let stale_handle = SurfaceHandle { id: SurfaceId(0), generation: 999 };
    let stale_res = dpb.insert_picture(
        &mut pool,
        DecodedPictureMeta {
            surface: stale_handle,
            decode_fence: SyncFence(999),
            poc: 0,
            frame_num: 0,
            pts_us: 0,
            dts_us: 0,
            duration_us: 16_667,
            slice_type: PictureSliceType::Idr,
            ref_kind: ReferenceKind::ShortTerm,
            needs_output: true,
            av1_refresh_frame_flags: 0,
        },
    );
    assert_eq!(stale_res, Err(HwVideoError::StaleSurfaceHandle));
    assert_eq!(dpb.len(), before_len);
    assert_eq!(pool.total_dpb_refs(), before_refs);

    // 4. Stale `add_display_ref` must not advance `present_fence` timeline.
    let (s3, f3) = pool.acquire_decode_surface().unwrap();
    pool.finish_engine_submission(s3).unwrap();
    pool.signal_decode_fence(f3);
    assert_eq!(pool.add_display_ref(stale_handle), Err(HwVideoError::StaleSurfaceHandle));
    let (_, fence_a) = pool.add_display_ref(s3).unwrap();
    assert_eq!(pool.add_display_ref(stale_handle), Err(HwVideoError::StaleSurfaceHandle));
    let (_, fence_b) = pool.add_display_ref(s3).unwrap();
    assert_eq!(fence_b.0, fence_a.0 + 1);
    pool.release_display_ref_and_signal(s3).unwrap();
    pool.release_display_ref_and_signal(s3).unwrap();

    // Clean drain and verify zero leaked refs.
    for p in dpb.drain_all(&mut pool).unwrap() {
        pool.release_display_ref_and_signal(p.surface).unwrap();
    }
    assert_eq!(pool.total_dpb_refs(), 0);
    assert_eq!(pool.total_display_refs(), 0);
    assert_eq!(pool.free_count(), pool.capacity());
}

#[test]
fn edge_cases_av_sync_overflow_cenc_zero_spans_and_pssh_bounds() {
    // 1. AvSyncClock with extreme i64::MIN / i64::MAX discontinuity must never panic.
    let mut clock = AvSyncClock::new(RefreshRate::Hz60).unwrap();
    clock.update_audio_clock(i64::MAX, 1_000);
    clock.update_audio_clock(i64::MIN, 2_000);
    assert_eq!(clock.drift_correction_us(), 0);
    assert_eq!(clock.pace_frame(i64::MIN, i64::MIN, 2_000), FramePacingDecision::Present);

    // 2. Zero-sized sample + zero-length subsamples + clear-only subsamples.
    let key = [0x33u8; 16];
    let iv8 = [1, 2, 3, 4, 5, 6, 7, 8];
    let mut empty: [u8; 0] = [];
    cenc_ctr_apply_subsamples(&key, &iv8, &[], &mut empty).unwrap();
    cenc_ctr_apply_subsamples(
        &key,
        &iv8,
        &[CencSubsample { clear_bytes: 0, encrypted_bytes: 0 }],
        &mut empty,
    )
    .unwrap();

    let mut clear_only = [0xABu8; 64];
    cenc_ctr_apply_subsamples(
        &key,
        &iv8,
        &[
            CencSubsample { clear_bytes: 32, encrypted_bytes: 0 },
            CencSubsample { clear_bytes: 32, encrypted_bytes: 0 },
        ],
        &mut clear_only,
    )
    .unwrap();
    assert_eq!(clear_only, [0xABu8; 64]);

    // Malformed subsample overflow (`u32::MAX + u32::MAX`) rejected without mutating buffer.
    let mut buf = [0x55u8; 16];
    assert_eq!(
        cenc_ctr_apply_subsamples(
            &key,
            &iv8,
            &[
                CencSubsample { clear_bytes: u32::MAX, encrypted_bytes: u32::MAX },
                CencSubsample { clear_bytes: u32::MAX, encrypted_bytes: u32::MAX },
            ],
            &mut buf,
        ),
        Err(EmeError::InvalidSubsampleLayout)
    );
    assert_eq!(buf, [0x55u8; 16]);

    // 3. PSSH box with forged data_size = u32::MAX cleanly rejected.
    let mut pssh = build_pssh_v1_box(COMMON_PSSH_SYSTEM_ID, &[[0x11; 16]], b"abc");
    let ds_off = 32 + 16; // header(28) + kid_count(4) + 1 kid(16)
    pssh[ds_off..ds_off + 4].copy_from_slice(&u32::MAX.to_be_bytes());
    assert!(matches!(parse_pssh_box(&pssh), Err(EmeError::InvalidPsshBox(_))));

    // 4. 4K60 pipeline cadence with drop-late-non-ref + ref-only + zero leaked VRAM surfaces.
    // AV1 uses up to 8 reference slots + 2 reorder frames -> size pool to 12 surfaces (320 MiB).
    let mut pipe = HwVideoPipeline4k60::new(
        SurfacePoolConfig::preset_4k60_p010_hdr10(12, 320 * 1024 * 1024),
        DpbConfig::standard_4k60(HwVideoCodec::Av1),
        RefreshRate::Hz60,
    )
    .unwrap();
    pipe.clock_mut().update_audio_clock(0, 0);
    for frame in 0..60i64 {
        let pts = frame * 16_667;
        let host = pts;
        let is_key = frame == 0;
        let ref_kind = if is_key || frame % 4 == 0 {
            ReferenceKind::ShortTerm
        } else {
            ReferenceKind::NonReference
        };
        assert_eq!(
            pipe.evaluate_incoming_packet(pts, ref_kind, host),
            IncomingPacketAction::DecodeAndPresent
        );
        let (surf, fence) = pipe.pool_mut().acquire_decode_surface().unwrap();
        pipe.pool_mut().signal_decode_fence(fence);
        let meta = DecodedPictureMeta {
            surface: surf,
            decode_fence: fence,
            poc: frame as i32,
            frame_num: frame as u32,
            pts_us: pts,
            dts_us: pts,
            duration_us: 16_667,
            slice_type: if is_key { PictureSliceType::Idr } else { PictureSliceType::P },
            ref_kind,
            needs_output: true,
            av1_refresh_frame_flags: if is_key { 0xFF } else { 1u8 << (frame % 8) },
        };
        let emitted = pipe.commit_decoded_picture(meta, 5_000).unwrap();
        for pic in emitted {
            let _ = pipe.pace_emitted_picture(&pic, pic.pts_us).unwrap();
            let _ = pipe
                .pool()
                .export_qupid_sxch(
                    pic.surface,
                    pic.pts_us,
                    pic.dts_us,
                    pic.duration_us,
                    ColorPrimaries::Bt2020Pq,
                    Some(Hdr10Metadata::standard_1000_nit()),
                )
                .unwrap();
            pipe.pool_mut().release_display_ref_and_signal(pic.surface).unwrap();
        }
    }
    for pic in pipe.drain().unwrap() {
        pipe.pool_mut().release_display_ref_and_signal(pic.surface).unwrap();
    }
    assert_eq!(pipe.pool().total_dpb_refs(), 0);
    assert_eq!(pipe.pool().total_display_refs(), 0);
    assert_eq!(pipe.pool().free_count(), pipe.pool().capacity());
}

// ============================================================================
// 3. Paired Wall-Clock Microbenchmarks (Baseline vs Optimized, Zero Flaky Gates)
// ============================================================================

fn median_ns(mut samples: Vec<u128>) -> f64 {
    samples.sort_unstable();
    samples[samples.len() / 2] as f64
}

fn run_paired<T: PartialEq + core::fmt::Debug>(
    name: &str,
    trials: usize,
    mut run_base: impl FnMut() -> T,
    mut run_opt: impl FnMut() -> T,
) {
    // Warmup + strict functional parity check in both debug and release.
    let base_out = run_base();
    let opt_out = run_opt();
    assert_eq!(opt_out, base_out, "parity mismatch in benchmark `{name}`");

    let mut base_times = Vec::with_capacity(trials);
    let mut opt_times = Vec::with_capacity(trials);
    for t in 0..trials {
        if t % 2 == 0 {
            let t0 = Instant::now();
            black_box(run_base());
            base_times.push(t0.elapsed().as_nanos());

            let t1 = Instant::now();
            black_box(run_opt());
            opt_times.push(t1.elapsed().as_nanos());
        } else {
            let t1 = Instant::now();
            black_box(run_opt());
            opt_times.push(t1.elapsed().as_nanos());

            let t0 = Instant::now();
            black_box(run_base());
            base_times.push(t0.elapsed().as_nanos());
        }
    }

    let base_us = median_ns(base_times) / 1_000.0;
    let opt_us = median_ns(opt_times) / 1_000.0;
    let speedup = if opt_us > 0.0 { base_us / opt_us } else { 0.0 };
    assert!(base_us.is_finite() && opt_us.is_finite());
    eprintln!(
        "  {name:<30} | base: {base_us:>9.2} us | opt: {opt_us:>9.2} us | speedup: {speedup:>6.2}x"
    );
}

#[test]
fn bench_video_4k60_eme_and_dpb_paired() {
    let trials = if cfg!(debug_assertions) { 1 } else { 7 };
    let scale = if cfg!(debug_assertions) { 1 } else { 10 };

    eprintln!(
        "\n=== sex-codecs 4K60 EME + HW Video DPB Paired Benchmark ({}) ===",
        if cfg!(debug_assertions) { "debug smoke" } else { "release median of 7" }
    );

    // 1. AES-128-CTR 1 MiB (or 64 KiB in debug)
    let key: [u8; 16] = [
        0x2b, 0x7e, 0x15, 0x16, 0x28, 0xae, 0xd2, 0xa6,
        0xab, 0xf7, 0x15, 0x88, 0x09, 0xcf, 0x4f, 0x3c,
    ];
    let iv: [u8; 16] = [
        0xf0, 0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    ];
    let ctr_len = if cfg!(debug_assertions) { 64 * 1024 } else { 1024 * 1024 };
    let ctr_seed: Vec<u8> = (0..ctr_len).map(|i| ((i * 29 + 7) & 0xFF) as u8).collect();
    run_paired(
        "aes128_ctr_bulk",
        trials,
        || {
            let mut b = ctr_seed.clone();
            baseline::aes128_ctr_apply(black_box(&key), black_box(iv), black_box(&mut b));
            b
        },
        || {
            let mut b = ctr_seed.clone();
            aes128_ctr_apply(black_box(&key), black_box(iv), black_box(&mut b));
            b
        },
    );

    // 2. Multi-subsample CENC (128 small NALs × 16B clear + 496B encrypted = 64 KiB)
    let sub_count = if cfg!(debug_assertions) { 16 } else { 128 };
    let subs: Vec<CencSubsample> = (0..sub_count)
        .map(|_| CencSubsample { clear_bytes: 16, encrypted_bytes: 496 })
        .collect();
    let cenc_seed: Vec<u8> = (0..sub_count * 512).map(|i| ((i * 31 + 11) & 0xFF) as u8).collect();
    let iv8 = &iv[..8];
    run_paired(
        "cenc_multi_nal_subsamples",
        trials,
        || {
            let mut b = cenc_seed.clone();
            baseline::cenc_ctr_apply_subsamples(black_box(&key), black_box(iv8), black_box(&subs), black_box(&mut b)).unwrap();
            b
        },
        || {
            let mut b = cenc_seed.clone();
            cenc_ctr_apply_subsamples(black_box(&key), black_box(iv8), black_box(&subs), black_box(&mut b)).unwrap();
            b
        },
    );

    // 3. MediaKeys::decrypt_cenc_sample across 4K60 frame cadence (cached Aes128 + streaming keystream)
    let kid = [0xAA; 16];
    let mut base_mk = baseline::BaselineMediaKeys::new();
    base_mk.insert(kid, key);
    let access = MediaKeySystemAccess::request(CLEARKEY_KEY_SYSTEM, &["cenc"], &["av01.0.12M.10"]).unwrap();
    let mut opt_mk = access.create_media_keys();
    let mut sess = opt_mk.create_session(MediaKeySessionType::Temporary);
    let lic = format!(
        "{{\"keys\":[{{\"kty\":\"oct\",\"kid\":\"{}\",\"k\":\"{}\"}}]}}",
        encode_base64url(&kid),
        encode_base64url(&key)
    );
    sess.update(lic.as_bytes()).unwrap();
    opt_mk.attach_session_keys(&sess);

    let frame_subs: Vec<CencSubsample> = (0..16)
        .map(|_| CencSubsample { clear_bytes: 12, encrypted_bytes: 244 })
        .collect();
    let frame_seed: Vec<u8> = (0..16 * 256).map(|i| ((i * 17 + 3) & 0xFF) as u8).collect();
    let frames_n = 12 * scale;
    run_paired(
        "eme_mediakeys_4k60_frames",
        trials,
        || {
            let mut b = frame_seed.clone();
            for f in 0..frames_n {
                let mut fiv = [0u8; 8];
                fiv.copy_from_slice(&(f as u64).to_be_bytes());
                base_mk.decrypt_cenc_sample(black_box(&kid), black_box(&fiv), black_box(&frame_subs), black_box(&mut b)).unwrap();
            }
            b
        },
        || {
            let mut b = frame_seed.clone();
            for f in 0..frames_n {
                let mut fiv = [0u8; 8];
                fiv.copy_from_slice(&(f as u64).to_be_bytes());
                opt_mk.decrypt_cenc_sample(black_box(&kid), black_box(&fiv), black_box(&frame_subs), black_box(&mut b)).unwrap();
            }
            b
        },
    );

    // 4. ClearKey 16-key JSON license parsing
    let mut big_lic = String::from("{\"keys\":[");
    for k in 0..16u8 {
        if k > 0 { big_lic.push(','); }
        big_lic.push_str(&format!(
            "{{\"kty\":\"oct\",\"kid\":\"{}\",\"k\":\"{}\"}}",
            encode_base64url(&[k + 1; 16]),
            encode_base64url(&[k + 33; 16])
        ));
    }
    big_lic.push_str("]}");
    let lic_iters = 50 * scale;
    run_paired(
        "clearkey_json_license_16k",
        trials,
        || {
            let mut acc = 0usize;
            for _ in 0..lic_iters {
                let p = baseline::parse_clearkey_license(black_box(big_lic.as_bytes())).unwrap();
                acc ^= p.len() ^ (p[15].1[0] as usize);
            }
            acc
        },
        || {
            let mut acc = 0usize;
            for _ in 0..lic_iters {
                let p = parse_clearkey_license(black_box(big_lic.as_bytes())).unwrap();
                acc ^= p.len() ^ (p[15].1[0] as usize);
            }
            acc
        },
    );

    // 5. HybridAbrController::select_rung over 5-rung 4K60 HDR10 ladder
    let abr_iters = 200 * scale;
    run_paired(
        "hybrid_abr_bola_select",
        trials,
        || {
            let mut abr = baseline::BaselineHybridAbr::new(AbrLadder::default_4k60_hdr10());
            abr.record_download_sample(5_000_000, 1_000);
            let mut sum = 0usize;
            for i in 0..abr_iters {
                let q = 2.5 + ((i % 18) as f64);
                sum = sum.wrapping_add(abr.select_rung(black_box(q)).0);
            }
            sum
        },
        || {
            let mut abr = HybridAbrController::new(AbrLadder::default_4k60_hdr10());
            abr.record_download_sample(5_000_000, 1_000);
            let mut sum = 0usize;
            for i in 0..abr_iters {
                let q = 2.5 + ((i % 18) as f64);
                sum = sum.wrapping_add(abr.select_rung(black_box(q)).rung_index);
            }
            sum
        },
    );

    // 6. HwSurfacePool 64-slot acquire + signal + zero-copy export churn
    let pool_cfg = SurfacePoolConfig {
        width: 3840,
        height: 2160,
        layout: PixelPlaneLayout::Nv12,
        stride_alignment: 256,
        max_surfaces: 64,
        max_vram_bytes: 1024 * 1024 * 1024,
        base_dmabuf_handle: 0x1000,
        drm_modifier: 0,
    };
    let churn_iters = 100 * scale;
    run_paired(
        "surface_pool_64slot_churn",
        trials,
        || {
            let mut pool = baseline::BaselineSurfacePool::new(pool_cfg);
            // Hold 48 surfaces in-use so free slots sit deep in the 64-slot ring.
            let mut held = Vec::with_capacity(48);
            for _ in 0..48 {
                let (h, f) = pool.acquire_decode_surface().unwrap();
                pool.finish_engine_submission(h).unwrap();
                pool.signal_decode_fence(f);
                pool.add_dpb_ref(h).unwrap();
                held.push(h);
            }
            let mut acc = 0u64;
            for i in 0..churn_iters {
                let (h, f) = pool.acquire_decode_surface().unwrap();
                let zc = pool.export_zero_copy_frame(h, i as i64, i as i64, 16_667).unwrap();
                acc = acc.wrapping_add(zc.total_footprint_bytes() ^ (pool.free_count() as u64));
                pool.finish_engine_submission(h).unwrap();
                pool.signal_decode_fence(f);
            }
            for h in held {
                pool.release_dpb_ref(h).unwrap();
            }
            (acc, pool.free_count())
        },
        || {
            let mut pool = HwSurfacePool::new(pool_cfg).unwrap();
            let mut held = Vec::with_capacity(48);
            for _ in 0..48 {
                let (h, f) = pool.acquire_decode_surface().unwrap();
                pool.finish_engine_submission(h).unwrap();
                pool.signal_decode_fence(f);
                pool.add_dpb_ref(h).unwrap();
                held.push(h);
            }
            let mut acc = 0u64;
            for i in 0..churn_iters {
                let (h, f) = pool.acquire_decode_surface().unwrap();
                let zc = pool
                    .export_zero_copy_frame(h, i as i64, i as i64, 16_667, ColorPrimaries::Bt709, None)
                    .unwrap();
                acc = acc.wrapping_add(zc.total_footprint_bytes() ^ (pool.free_count() as u64));
                pool.finish_engine_submission(h).unwrap();
                pool.signal_decode_fence(f);
            }
            for h in held {
                pool.release_dpb_ref(h).unwrap();
            }
            (acc, pool.free_count())
        },
    );

    // 7. DecodedPictureBuffer 4K60 hierarchical B-frame GOP + build_ref_lists + IDR flush
    let dpb_pool_cfg = SurfacePoolConfig::preset_4k60_nv12(16, 256 * 1024 * 1024);
    let dpb_cfg = DpbConfig {
        codec: HwVideoCodec::Hevc,
        max_dpb_frames: 12,
        max_ref_frames: 8,
        max_num_reorder_frames: 3,
    };
    let gop_count = 6 * scale;
    let pattern: &[(i32, PictureSliceType, ReferenceKind)] = &[
        (0, PictureSliceType::Idr, ReferenceKind::ShortTerm),
        (4, PictureSliceType::P, ReferenceKind::ShortTerm),
        (2, PictureSliceType::B, ReferenceKind::ShortTerm),
        (1, PictureSliceType::B, ReferenceKind::NonReference),
        (3, PictureSliceType::B, ReferenceKind::NonReference),
        (8, PictureSliceType::P, ReferenceKind::ShortTerm),
        (6, PictureSliceType::B, ReferenceKind::ShortTerm),
        (5, PictureSliceType::B, ReferenceKind::NonReference),
        (7, PictureSliceType::B, ReferenceKind::NonReference),
        (12, PictureSliceType::P, ReferenceKind::ShortTerm),
        (10, PictureSliceType::B, ReferenceKind::ShortTerm),
        (9, PictureSliceType::B, ReferenceKind::NonReference),
        (11, PictureSliceType::B, ReferenceKind::NonReference),
    ];
    run_paired(
        "dpb_4k60_gop_reflists_drain",
        trials,
        || {
            let mut pool = baseline::BaselineSurfacePool::new(dpb_pool_cfg);
            let mut dpb = baseline::BaselineDpb::new(dpb_cfg);
            let mut poc_hash = 0i64;
            for g in 0..gop_count {
                for (j, &(poc, st, rk)) in pattern.iter().enumerate() {
                    let (s, f) = pool.acquire_decode_surface().unwrap();
                    pool.finish_engine_submission(s).unwrap();
                    pool.signal_decode_fence(f);
                    let meta = DecodedPictureMeta {
                        surface: s,
                        decode_fence: f,
                        poc,
                        frame_num: (g * 16 + j) as u32,
                        pts_us: (poc as i64) * 16_667,
                        dts_us: ((g * 16 + j) as i64) * 16_667,
                        duration_us: 16_667,
                        slice_type: st,
                        ref_kind: rk,
                        needs_output: true,
                        av1_refresh_frame_flags: 0,
                    };
                    let emitted = dpb.insert_picture(&mut pool, meta).unwrap();
                    let lists = dpb.build_ref_lists(poc);
                    poc_hash = poc_hash.wrapping_add(lists.l0.len() as i64 + lists.l1.len() as i64);
                    for p in emitted {
                        poc_hash = poc_hash.wrapping_mul(31).wrapping_add(p.poc as i64);
                        pool.release_display_ref_and_signal(p.surface).unwrap();
                    }
                }
            }
            for p in dpb.drain_all(&mut pool).unwrap() {
                poc_hash = poc_hash.wrapping_mul(31).wrapping_add(p.poc as i64);
                pool.release_display_ref_and_signal(p.surface).unwrap();
            }
            (poc_hash, pool.free_count())
        },
        || {
            let mut pool = HwSurfacePool::new(dpb_pool_cfg).unwrap();
            let mut dpb = DecodedPictureBuffer::new(dpb_cfg).unwrap();
            let mut poc_hash = 0i64;
            for g in 0..gop_count {
                for (j, &(poc, st, rk)) in pattern.iter().enumerate() {
                    let (s, f) = pool.acquire_decode_surface().unwrap();
                    pool.finish_engine_submission(s).unwrap();
                    pool.signal_decode_fence(f);
                    let meta = DecodedPictureMeta {
                        surface: s,
                        decode_fence: f,
                        poc,
                        frame_num: (g * 16 + j) as u32,
                        pts_us: (poc as i64) * 16_667,
                        dts_us: ((g * 16 + j) as i64) * 16_667,
                        duration_us: 16_667,
                        slice_type: st,
                        ref_kind: rk,
                        needs_output: true,
                        av1_refresh_frame_flags: 0,
                    };
                    let emitted = dpb.insert_picture(&mut pool, meta).unwrap();
                    let lists = dpb.build_ref_lists(poc);
                    poc_hash = poc_hash.wrapping_add(lists.l0.len() as i64 + lists.l1.len() as i64);
                    for p in emitted {
                        poc_hash = poc_hash.wrapping_mul(31).wrapping_add(p.poc as i64);
                        pool.release_display_ref_and_signal(p.surface).unwrap();
                    }
                }
            }
            for p in dpb.drain_all(&mut pool).unwrap() {
                poc_hash = poc_hash.wrapping_mul(31).wrapping_add(p.poc as i64);
                pool.release_display_ref_and_signal(p.surface).unwrap();
            }
            (poc_hash, pool.free_count())
        },
    );

    // 8. DecodedPictureBuffer 4K60 zero-allocation `_into` streaming API (reused Vecs)
    run_paired(
        "dpb_4k60_gop_zero_alloc_into",
        trials,
        || {
            let mut pool = baseline::BaselineSurfacePool::new(dpb_pool_cfg);
            let mut dpb = baseline::BaselineDpb::new(dpb_cfg);
            let mut poc_hash = 0i64;
            for g in 0..gop_count {
                for (j, &(poc, st, rk)) in pattern.iter().enumerate() {
                    let (s, f) = pool.acquire_decode_surface().unwrap();
                    pool.finish_engine_submission(s).unwrap();
                    pool.signal_decode_fence(f);
                    let meta = DecodedPictureMeta {
                        surface: s,
                        decode_fence: f,
                        poc,
                        frame_num: (g * 16 + j) as u32,
                        pts_us: (poc as i64) * 16_667,
                        dts_us: ((g * 16 + j) as i64) * 16_667,
                        duration_us: 16_667,
                        slice_type: st,
                        ref_kind: rk,
                        needs_output: true,
                        av1_refresh_frame_flags: 0,
                    };
                    let emitted = dpb.insert_picture(&mut pool, meta).unwrap();
                    let lists = dpb.build_ref_lists(poc);
                    poc_hash = poc_hash.wrapping_add(lists.l0.len() as i64 + lists.l1.len() as i64);
                    for p in emitted {
                        poc_hash = poc_hash.wrapping_mul(31).wrapping_add(p.poc as i64);
                        pool.release_display_ref_and_signal(p.surface).unwrap();
                    }
                }
            }
            for p in dpb.drain_all(&mut pool).unwrap() {
                poc_hash = poc_hash.wrapping_mul(31).wrapping_add(p.poc as i64);
                pool.release_display_ref_and_signal(p.surface).unwrap();
            }
            (poc_hash, pool.free_count())
        },
        || {
            let mut pool = HwSurfacePool::new(dpb_pool_cfg).unwrap();
            let mut dpb = DecodedPictureBuffer::new(dpb_cfg).unwrap();
            let mut emitted = Vec::with_capacity(16);
            let mut l0 = Vec::with_capacity(16);
            let mut l1 = Vec::with_capacity(16);
            let mut poc_hash = 0i64;
            for g in 0..gop_count {
                for (j, &(poc, st, rk)) in pattern.iter().enumerate() {
                    let (s, f) = pool.acquire_decode_surface().unwrap();
                    pool.finish_engine_submission(s).unwrap();
                    pool.signal_decode_fence(f);
                    let meta = DecodedPictureMeta {
                        surface: s,
                        decode_fence: f,
                        poc,
                        frame_num: (g * 16 + j) as u32,
                        pts_us: (poc as i64) * 16_667,
                        dts_us: ((g * 16 + j) as i64) * 16_667,
                        duration_us: 16_667,
                        slice_type: st,
                        ref_kind: rk,
                        needs_output: true,
                        av1_refresh_frame_flags: 0,
                    };
                    emitted.clear();
                    dpb.insert_picture_into(&mut pool, meta, &mut emitted).unwrap();
                    dpb.build_ref_lists_into(poc, &mut l0, &mut l1);
                    poc_hash = poc_hash.wrapping_add(l0.len() as i64 + l1.len() as i64);
                    for p in &emitted {
                        poc_hash = poc_hash.wrapping_mul(31).wrapping_add(p.poc as i64);
                        pool.release_display_ref_and_signal(p.surface).unwrap();
                    }
                }
            }
            emitted.clear();
            dpb.drain_all_into(&mut pool, &mut emitted).unwrap();
            for p in &emitted {
                poc_hash = poc_hash.wrapping_mul(31).wrapping_add(p.poc as i64);
                pool.release_display_ref_and_signal(p.surface).unwrap();
            }
            (poc_hash, pool.free_count())
        },
    );
}
