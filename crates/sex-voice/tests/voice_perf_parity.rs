// SPDX-License-Identifier: GPL-3.0-only
//! Parity, safety edge-case, and BEFORE->AFTER performance benchmarks for `sex-voice`.

use sex_voice::phoneme_g2p::{
    expand_integer, normalize_text_for_tts, text_to_phonemes, PauseKind, Phoneme, PhonemeToken,
    STRESS_NONE, STRESS_PRIMARY, STRESS_SECONDARY,
};
use sex_voice::tts_synthesizer::{
    ProsodyFrame, TtsEngine, VoiceProfile, MAX_SPEAKING_RATE, MIN_SPEAKING_RATE, SAMPLE_RATE,
};
use sex_voice::{
    bearer_token, decode, encode, Error, JobState, Message, Operation, ResultAsset, Status, Submit,
    MAX_FRAME, MAX_LANGUAGE, MAX_MODEL, MAX_TEXT, VERSION,
};
use std::hint::black_box;
use std::time::Instant;

// ---------------------------------------------------------------------------
// Reference baselines (BEFORE algorithms) for parity & BEFORE->AFTER benchmarks
// ---------------------------------------------------------------------------

const REF_ONES: [&str; 20] = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
];

const REF_TENS: [&str; 10] = [
    "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
];

const fn rp(ph: Phoneme) -> PhonemeToken {
    PhonemeToken::new(ph, STRESS_NONE)
}
const fn rp1(ph: Phoneme) -> PhonemeToken {
    PhonemeToken::new(ph, STRESS_PRIMARY)
}
const fn rp2(ph: Phoneme) -> PhonemeToken {
    PhonemeToken::new(ph, STRESS_SECONDARY)
}

/// Original linear-scan lexicon table used as the BEFORE reference baseline.
const REF_LEXICON: &[(&str, &[PhonemeToken])] = {
    use Phoneme::*;
    &[
        ("a", &[rp(AH)]),
        ("an", &[rp(AE), rp(N)]),
        ("the", &[rp(DH), rp(AH)]),
        ("and", &[rp(AE), rp(N), rp(D)]),
        ("or", &[rp1(AO), rp(R)]),
        ("but", &[rp(B), rp1(AH), rp(T)]),
        ("of", &[rp(AH), rp(V)]),
        ("to", &[rp(T), rp(UW)]),
        ("in", &[rp(IH), rp(N)]),
        ("on", &[rp1(AA), rp(N)]),
        ("at", &[rp(AE), rp(T)]),
        ("for", &[rp(F), rp(AO), rp(R)]),
        ("with", &[rp(W), rp(IH), rp(DH)]),
        ("from", &[rp(F), rp(R), rp(AH), rp(M)]),
        ("by", &[rp(B), rp1(AY)]),
        ("is", &[rp(IH), rp(Z)]),
        ("are", &[rp1(AA), rp(R)]),
        ("was", &[rp(W), rp(AH), rp(Z)]),
        ("were", &[rp(W), rp1(ER)]),
        ("be", &[rp(B), rp1(IY)]),
        ("have", &[rp(HH), rp1(AE), rp(V)]),
        ("has", &[rp(HH), rp1(AE), rp(Z)]),
        ("do", &[rp(D), rp1(UW)]),
        ("does", &[rp(D), rp1(AH), rp(Z)]),
        ("not", &[rp(N), rp1(AA), rp(T)]),
        ("no", &[rp(N), rp1(OW)]),
        ("yes", &[rp(Y), rp1(EH), rp(S)]),
        ("i", &[rp1(AY)]),
        ("you", &[rp(Y), rp1(UW)]),
        ("your", &[rp(Y), rp1(AO), rp(R)]),
        ("we", &[rp(W), rp1(IY)]),
        ("they", &[rp(DH), rp1(EY)]),
        ("it", &[rp(IH), rp(T)]),
        ("this", &[rp(DH), rp1(IH), rp(S)]),
        ("that", &[rp(DH), rp1(AE), rp(T)]),
        ("what", &[rp(W), rp1(AH), rp(T)]),
        ("where", &[rp(W), rp1(EH), rp(R)]),
        ("when", &[rp(W), rp1(EH), rp(N)]),
        ("who", &[rp(HH), rp1(UW)]),
        ("why", &[rp(W), rp1(AY)]),
        ("how", &[rp(HH), rp1(AW)]),
        ("can", &[rp(K), rp1(AE), rp(N)]),
        ("will", &[rp(W), rp1(IH), rp(L)]),
        ("all", &[rp1(AO), rp(L)]),
        ("new", &[rp(N), rp1(UW)]),
        ("now", &[rp(N), rp1(AW)]),
        ("out", &[rp1(AW), rp(T)]),
        ("up", &[rp1(AH), rp(P)]),
        ("down", &[rp(D), rp1(AW), rp(N)]),
        ("zero", &[rp(Z), rp1(IH), rp(R), rp(OW)]),
        ("one", &[rp(W), rp1(AH), rp(N)]),
        ("two", &[rp(T), rp1(UW)]),
        ("three", &[rp(TH), rp(R), rp1(IY)]),
        ("four", &[rp(F), rp1(AO), rp(R)]),
        ("five", &[rp(F), rp1(AY), rp(V)]),
        ("six", &[rp(S), rp1(IH), rp(K), rp(S)]),
        ("seven", &[rp(S), rp1(EH), rp(V), rp(AH), rp(N)]),
        ("eight", &[rp1(EY), rp(T)]),
        ("nine", &[rp(N), rp1(AY), rp(N)]),
        ("ten", &[rp(T), rp1(EH), rp(N)]),
        ("eleven", &[rp(IH), rp(L), rp1(EH), rp(V), rp(AH), rp(N)]),
        ("twelve", &[rp(T), rp(W), rp1(EH), rp(L), rp(V)]),
        ("thirteen", &[rp(TH), rp1(ER), rp(T), rp2(IY), rp(N)]),
        ("fourteen", &[rp(F), rp1(AO), rp(R), rp(T), rp2(IY), rp(N)]),
        ("fifteen", &[rp(F), rp1(IH), rp(F), rp(T), rp2(IY), rp(N)]),
        ("sixteen", &[rp(S), rp1(IH), rp(K), rp(S), rp(T), rp2(IY), rp(N)]),
        (
            "seventeen",
            &[rp(S), rp1(EH), rp(V), rp(AH), rp(N), rp(T), rp2(IY), rp(N)],
        ),
        ("eighteen", &[rp1(EY), rp(T), rp2(IY), rp(N)]),
        ("nineteen", &[rp(N), rp1(AY), rp(N), rp(T), rp2(IY), rp(N)]),
        ("twenty", &[rp(T), rp(W), rp1(EH), rp(N), rp(T), rp(IY)]),
        ("thirty", &[rp(TH), rp1(ER), rp(T), rp(IY)]),
        ("forty", &[rp(F), rp1(AO), rp(R), rp(T), rp(IY)]),
        ("fifty", &[rp(F), rp1(IH), rp(F), rp(T), rp(IY)]),
        ("sixty", &[rp(S), rp1(IH), rp(K), rp(S), rp(T), rp(IY)]),
        ("seventy", &[rp(S), rp1(EH), rp(V), rp(AH), rp(N), rp(T), rp(IY)]),
        ("eighty", &[rp1(EY), rp(T), rp(IY)]),
        ("ninety", &[rp(N), rp1(AY), rp(N), rp(T), rp(IY)]),
        ("hundred", &[rp(HH), rp1(AH), rp(N), rp(D), rp(R), rp(AH), rp(D)]),
        ("thousand", &[rp(TH), rp1(AW), rp(Z), rp(AH), rp(N), rp(D)]),
        ("point", &[rp(P), rp1(OY), rp(N), rp(T)]),
        ("dollar", &[rp(D), rp1(AA), rp(L), rp(ER)]),
        ("dollars", &[rp(D), rp1(AA), rp(L), rp(ER), rp(Z)]),
        ("cent", &[rp(S), rp1(EH), rp(N), rp(T)]),
        ("cents", &[rp(S), rp1(EH), rp(N), rp(T), rp(S)]),
        ("percent", &[rp(P), rp(ER), rp(S), rp1(EH), rp(N), rp(T)]),
        ("doctor", &[rp(D), rp1(AA), rp(K), rp(T), rp(ER)]),
        ("mister", &[rp(M), rp1(IH), rp(S), rp(T), rp(ER)]),
        ("street", &[rp(S), rp(T), rp(R), rp1(IY), rp(T)]),
        ("avenue", &[rp1(AE), rp(V), rp(AH), rp(N), rp(UW)]),
        ("hertz", &[rp(HH), rp1(ER), rp(T), rp(S)]),
        (
            "kilohertz",
            &[rp(K), rp1(IH), rp(L), rp(AH), rp(HH), rp2(ER), rp(T), rp(S)],
        ),
        (
            "millisecond",
            &[
                rp(M),
                rp1(IH),
                rp(L),
                rp(AH),
                rp(S),
                rp2(EH),
                rp(K),
                rp(AH),
                rp(N),
                rp(D),
            ],
        ),
        (
            "milliseconds",
            &[
                rp(M),
                rp1(IH),
                rp(L),
                rp(AH),
                rp(S),
                rp2(EH),
                rp(K),
                rp(AH),
                rp(N),
                rp(D),
                rp(Z),
            ],
        ),
        ("decibel", &[rp(D), rp1(EH), rp(S), rp(AH), rp(B), rp(EH), rp(L)]),
        (
            "decibels",
            &[rp(D), rp1(EH), rp(S), rp(AH), rp(B), rp(EH), rp(L), rp(Z)],
        ),
        ("hello", &[rp(HH), rp(AH), rp(L), rp1(OW)]),
        ("world", &[rp(W), rp1(ER), rp(L), rp(D)]),
        ("welcome", &[rp(W), rp1(EH), rp(L), rp(K), rp(AH), rp(M)]),
        ("good", &[rp(G), rp1(UH), rp(D)]),
        ("morning", &[rp(M), rp1(AO), rp(R), rp(N), rp(IH), rp(NG)]),
        ("please", &[rp(P), rp(L), rp1(IY), rp(Z)]),
        ("thank", &[rp(TH), rp1(AE), rp(NG), rp(K)]),
        ("ready", &[rp(R), rp1(EH), rp(D), rp(IY)]),
        ("voice", &[rp(V), rp1(OY), rp(S)]),
        ("audio", &[rp1(AO), rp(D), rp(IY), rp(OW)]),
        ("speech", &[rp(S), rp(P), rp1(IY), rp(CH)]),
        ("sound", &[rp(S), rp1(AW), rp(N), rp(D)]),
        ("screen", &[rp(S), rp(K), rp(R), rp1(IY), rp(N)]),
        ("reader", &[rp(R), rp1(IY), rp(D), rp(ER)]),
        ("system", &[rp(S), rp1(IH), rp(S), rp(T), rp(AH), rp(M)]),
        ("button", &[rp(B), rp1(AH), rp(T), rp(AH), rp(N)]),
        ("window", &[rp(W), rp1(IH), rp(N), rp(D), rp(OW)]),
        ("open", &[rp1(OW), rp(P), rp(AH), rp(N)]),
        ("close", &[rp(K), rp(L), rp1(OW), rp(Z)]),
        ("play", &[rp(P), rp(L), rp1(EY)]),
        ("pause", &[rp(P), rp1(AO), rp(Z)]),
        ("stop", &[rp(S), rp(T), rp1(AA), rp(P)]),
        ("file", &[rp(F), rp1(AY), rp(L)]),
        ("save", &[rp(S), rp1(EY), rp(V)]),
        ("time", &[rp(T), rp1(AY), rp(M)]),
        ("test", &[rp(T), rp1(EH), rp(S), rp(T)]),
        ("sexos", &[rp(S), rp1(EH), rp(K), rp(S), rp2(OW), rp(EH), rp(S)]),
        ("splicy", &[rp(S), rp(P), rp(L), rp1(AY), rp(S), rp(IY)]),
    ]
};

fn ref_expand_integer(n: u32) -> String {
    if n == 0 {
        return String::from("zero");
    }
    if n > 999_999 {
        let s = format!("{n}");
        let mut out = String::new();
        for (i, b) in s.bytes().enumerate() {
            if i > 0 {
                out.push(' ');
            }
            out.push_str(REF_ONES[(b - b'0') as usize]);
        }
        return out;
    }
    let push_ut = |v: u32, out: &mut String| {
        let h = v / 100;
        let r = v % 100;
        if h > 0 {
            if !out.is_empty() {
                out.push(' ');
            }
            out.push_str(REF_ONES[h as usize]);
            out.push_str(" hundred");
        }
        if r > 0 {
            if !out.is_empty() {
                out.push(' ');
            }
            if r < 20 {
                out.push_str(REF_ONES[r as usize]);
            } else {
                out.push_str(REF_TENS[(r / 10) as usize]);
                if r % 10 > 0 {
                    out.push(' ');
                    out.push_str(REF_ONES[(r % 10) as usize]);
                }
            }
        }
    };
    let mut out = String::new();
    if n / 1000 > 0 {
        push_ut(n / 1000, &mut out);
        out.push_str(" thousand");
    }
    if n % 1000 > 0 {
        push_ut(n % 1000, &mut out);
    }
    out
}

fn ref_linear_lookup(word: &str) -> Option<&'static [PhonemeToken]> {
    for &(k, v) in REF_LEXICON {
        if k == word {
            return Some(v);
        }
    }
    None
}

/// Baseline BEFORE G2P: allocates normalized `String` + per-word `String` + linear-scan lexicon.
fn ref_text_to_phonemes_linear_baseline(text: &str) -> Vec<PhonemeToken> {
    let normalized = normalize_text_for_tts(text);
    let mut out = Vec::new();
    let mut word_buf = String::new();
    let flush = |buf: &mut String, dst: &mut Vec<PhonemeToken>| {
        if buf.is_empty() {
            return;
        }
        if let Some(entry) = ref_linear_lookup(buf.as_str()) {
            dst.extend_from_slice(entry);
        } else {
            // Fall back to production rules for OOV words so only lexicon + alloc overhead differs.
            dst.extend(text_to_phonemes(buf.as_str()));
        }
        buf.clear();
    };
    for ch in normalized.chars() {
        if ch.is_ascii_alphabetic() {
            word_buf.push(ch.to_ascii_lowercase());
        } else if ch == '\'' {
        } else {
            flush(&mut word_buf, &mut out);
            let pause = match ch {
                ',' | ';' | ':' => Some(PauseKind::Short),
                '.' => Some(PauseKind::Period),
                '?' => Some(PauseKind::Question),
                '!' => Some(PauseKind::Exclamation),
                _ => None,
            };
            if let Some(kind) = pause {
                if out.last().map(|t| t.phoneme) != Some(Phoneme::Pause(kind)) {
                    out.push(PhonemeToken::pause(kind));
                }
            }
        }
    }
    flush(&mut word_buf, &mut out);
    out
}

/// Exact per-sample f64 Klatt synthesizer reference (no control-block/LUT/look-ahead shortcuts).
fn ref_synthesize_prosody_f64(profile: VoiceProfile, frames: &[ProsodyFrame]) -> Vec<f32> {
    if frames.is_empty() {
        return Vec::new();
    }
    let profile = profile.sanitized();
    let fs = SAMPLE_RATE as f64;
    let mut pcm = Vec::new();
    let mut r1 = (0.0f64, 0.0f64);
    let mut r2 = (0.0f64, 0.0f64);
    let mut r3 = (0.0f64, 0.0f64);
    let mut noise_state = 0x5E05_7751u32;

    let mut next_noise = || -> f64 {
        let mut x = noise_state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        noise_state = x;
        ((x as f32) * (2.0 / (u32::MAX as f32)) - 1.0) as f64
    };

    let target_for = |ph: Phoneme| -> (f64, f64, f64, f64, f64, f64, f64, f64, f64, f64, f64, f64) {
        use Phoneme::*;
        let v = |f1, f2, f3| (f1, 80.0, f2, 110.0, f3, 160.0, 1.0, 0.0, 0.90, 1.0, 0.55, 0.25);
        let s = |f1, b1, f2, b2, f3, b3, g| (f1, b1, f2, b2, f3, b3, 0.85, 0.0, g, 0.9, 0.45, 0.20);
        let f = |f1, f2, f3, vo, fr, g| (f1, 220.0, f2, 320.0, f3, 450.0, vo, fr, g, 0.30, 0.55, 0.90);
        let st = |f1, f2, f3, vo, fr| (f1, 160.0, f2, 240.0, f3, 320.0, vo, fr, 0.45, 0.55, 0.50, 0.40);
        match ph {
            AA => v(730.0, 1090.0, 2440.0),
            AE => v(660.0, 1720.0, 2410.0),
            AH => v(520.0, 1190.0, 2390.0),
            AO => v(570.0, 840.0, 2410.0),
            AW => v(680.0, 1020.0, 2400.0),
            AY => v(660.0, 1500.0, 2480.0),
            EH => v(530.0, 1840.0, 2480.0),
            ER => v(490.0, 1350.0, 1690.0),
            EY => v(450.0, 2050.0, 2650.0),
            IH => v(390.0, 1990.0, 2550.0),
            IY => v(270.0, 2290.0, 3010.0),
            OW => v(460.0, 920.0, 2380.0),
            OY => v(500.0, 1180.0, 2450.0),
            UH => v(440.0, 1020.0, 2240.0),
            UW => v(300.0, 870.0, 2240.0),
            M => s(280.0, 100.0, 1050.0, 180.0, 2200.0, 240.0, 0.55),
            N => s(280.0, 100.0, 1500.0, 180.0, 2400.0, 240.0, 0.55),
            NG => s(280.0, 110.0, 1900.0, 200.0, 2500.0, 260.0, 0.52),
            L => s(360.0, 90.0, 1050.0, 140.0, 2650.0, 200.0, 0.70),
            R => s(420.0, 100.0, 1300.0, 140.0, 1650.0, 160.0, 0.72),
            W => s(310.0, 90.0, 760.0, 130.0, 2250.0, 200.0, 0.72),
            Y => s(280.0, 90.0, 2250.0, 130.0, 3000.0, 200.0, 0.72),
            S => f(1200.0, 3400.0, 5600.0, 0.0, 0.75, 0.45),
            Z => f(350.0, 3200.0, 5200.0, 0.55, 0.60, 0.50),
            SH => f(900.0, 2400.0, 3600.0, 0.0, 0.75, 0.48),
            ZH => f(350.0, 2300.0, 3400.0, 0.55, 0.55, 0.50),
            F => f(800.0, 2200.0, 4400.0, 0.0, 0.50, 0.35),
            V => f(320.0, 1400.0, 3600.0, 0.60, 0.35, 0.45),
            TH => f(900.0, 2500.0, 4600.0, 0.0, 0.48, 0.35),
            DH => f(320.0, 1600.0, 3800.0, 0.60, 0.32, 0.45),
            HH => f(600.0, 1500.0, 2600.0, 0.0, 0.45, 0.35),
            P => st(400.0, 1100.0, 2200.0, 0.0, 0.35),
            B => st(260.0, 1000.0, 2100.0, 0.55, 0.15),
            T => st(500.0, 1800.0, 3600.0, 0.0, 0.42),
            D => st(280.0, 1700.0, 2800.0, 0.55, 0.18),
            K => st(450.0, 1600.0, 2600.0, 0.0, 0.38),
            G => st(260.0, 1500.0, 2400.0, 0.55, 0.16),
            CH => st(600.0, 2400.0, 3700.0, 0.0, 0.55),
            JH => st(320.0, 2200.0, 3400.0, 0.50, 0.42),
            Pause(_) => (500.0, 120.0, 1500.0, 160.0, 2500.0, 200.0, 0.0, 0.0, 0.0, 1.0, 0.5, 0.25),
        }
    };

    let smooth_alpha = 1.0 - (-1.0 / (0.006 * fs)).exp();
    let first = target_for(frames[0].phoneme);
    let fscale = profile.formant_scale as f64;
    let (mut cf1, mut cb1, mut cf2, mut cb2, mut cf3, mut cb3) = (
        first.0 * fscale,
        first.1,
        first.2 * fscale,
        first.3,
        first.4 * fscale,
        first.5,
    );
    let (mut cv, mut cfr, mut cg) = (0.0f64, 0.0f64, 0.0f64);
    let (mut cw1, mut cw2, mut cw3) = (first.9, first.10, first.11);
    let (mut gp, mut dc_x1, mut dc_y1, mut lp_y1) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);

    let step_res = |st: &mut (f64, f64), inp: f64, f: f64, bw: f64| -> f64 {
        let f = f.clamp(80.0, fs * 0.45);
        let bw = bw.clamp(40.0, 2400.0);
        let w = std::f64::consts::TAU * f / fs;
        let r = (-std::f64::consts::PI * bw / fs).exp();
        let c = -(r * r);
        let b = 2.0 * r * w.cos();
        let a = (1.0 - r) * 2.0 * w.sin().abs().max(0.05);
        let y = a * inp + b * st.0 + c * st.1;
        st.1 = st.0;
        st.0 = y;
        y
    };

    for frame in frames {
        let dur = if frame.duration_ms.is_finite() {
            frame.duration_ms.clamp(0.0, 60_000.0)
        } else {
            0.0
        };
        let n = (((dur * (SAMPLE_RATE as f32) / 1000.0) + 0.5) as usize).max(1);
        let tgt = target_for(frame.phoneme);
        let (tf1, tf2, tf3) = (tgt.0 * fscale, tgt.2 * fscale, tgt.4 * fscale);
        let energy = if frame.energy.is_finite() {
            frame.energy.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let tg = tgt.8 * (energy as f64);
        let denom = (n.saturating_sub(1)).max(1) as f64;
        for i in 0..n {
            let u = (i as f64) / denom;
            let f0 = frame.f0_start_hz as f64
                + (frame.f0_end_hz as f64 - frame.f0_start_hz as f64) * u;
            cf1 += smooth_alpha * (tf1 - cf1);
            cb1 += smooth_alpha * (tgt.1 - cb1);
            cf2 += smooth_alpha * (tf2 - cf2);
            cb2 += smooth_alpha * (tgt.3 - cb2);
            cf3 += smooth_alpha * (tf3 - cf3);
            cb3 += smooth_alpha * (tgt.5 - cb3);
            cv += smooth_alpha * (tgt.6 - cv);
            cfr += smooth_alpha * (tgt.7 - cfr);
            cg += smooth_alpha * (tg - cg);
            cw1 += smooth_alpha * (tgt.9 - cw1);
            cw2 += smooth_alpha * (tgt.10 - cw2);
            cw3 += smooth_alpha * (tgt.11 - cw3);
            gp += f0 / fs;
            if gp >= 1.0 {
                gp -= (gp as u64) as f64;
            }
            let ns = next_noise();
            let gl = if gp < 0.40 {
                (std::f64::consts::PI / 0.80) * (std::f64::consts::PI * gp / 0.40).sin() * 0.25
            } else if gp < 0.56 {
                -(std::f64::consts::PI / 0.32)
                    * (std::f64::consts::PI * (gp - 0.40) / 0.16).sin()
                    * 0.25
            } else {
                0.0
            } + (profile.breathiness as f64) * ns * 0.20;
            let exc = cv * gl + cfr * ns * 0.22;
            let y1 = step_res(&mut r1, exc, cf1, cb1);
            let y2 = step_res(&mut r2, exc, cf2, cb2);
            let y3 = step_res(&mut r3, exc, cf3, cb3);
            let raw = (cw1 * y1 + cw2 * y2 + cw3 * y3) * cg;
            let hp = raw - dc_x1 + 0.995 * dc_y1;
            dc_x1 = raw;
            dc_y1 = hp;
            lp_y1 += 0.55 * (hp - lp_y1);
            pcm.push((lp_y1 * (profile.gain as f64) * 1.4).tanh().clamp(-1.0, 1.0) as f32);
        }
    }

    let fade_in = ((0.005 * fs) as usize).min(pcm.len() / 2);
    for (i, s) in pcm.iter_mut().take(fade_in).enumerate() {
        let w = 0.5 * (1.0 - (std::f64::consts::PI * (i as f64) / (fade_in.max(1) as f64)).cos());
        *s = ((*s as f64) * w) as f32;
    }
    let fade_out = ((0.008 * fs) as usize).min(pcm.len() / 2);
    let start_out = pcm.len().saturating_sub(fade_out);
    for (i, s) in pcm[start_out..].iter_mut().enumerate() {
        let w = 0.5 * (1.0 + (std::f64::consts::PI * (i as f64) / (fade_out.max(1) as f64)).cos());
        *s = ((*s as f64) * w) as f32;
    }
    pcm
}

// ---------------------------------------------------------------------------
// 1. G2P & Text Normalization Parity + Edge Cases
// ---------------------------------------------------------------------------

#[test]
fn g2p_and_normalizer_bit_exact_parity_and_edge_cases() {
    // Verify integer expansion across boundary values including > 999,999 and u32::MAX.
    for &n in &[
        0u32,
        1,
        19,
        20,
        42,
        100,
        105,
        999,
        1_000,
        1_001,
        1_234,
        50_000,
        999_999,
        1_000_000,
        12_345_678,
        u32::MAX,
    ] {
        assert_eq!(expand_integer(n), ref_expand_integer(n), "expand_integer({n})");
    }

    // Verify all 132 lexicon entries match exact ARPAbet pronunciation + stress.
    for &(word, expected) in REF_LEXICON {
        assert_eq!(
            text_to_phonemes(word),
            expected,
            "lexicon mismatch for {word:?}"
        );
        assert_eq!(
            text_to_phonemes(&word.to_ascii_uppercase()),
            expected,
            "uppercase lexicon mismatch for {word:?}"
        );
    }

    // Complex corpus: currency, decimals, units, abbreviations, contractions, OOV, Unicode, C1.
    let long_word = "a".repeat(128);
    let corpus = [
        "",
        "   \t\r\n  ",
        "Dr. Smith paid $42.50 at St. John for 16ms latency at 440Hz and 24kHz, achieving 99.5% accuracy!",
        "$0 $0.00 $1 $1.00 $1.05 $1.5 $0.25 $12,345.67 $ $.50 100% 12.5% % 1ms 2ms 99dB 60fps",
        "Dr., St.? Prof.! Ave.; vs.: etc. Mr. Mrs. Ms.",
        "don't can't won't brightening nation vision night watch running ship chat thing phone quick box city gem make",
        "café naïve 日本語 \u{007f}\u{0080}\u{0085}\u{009f} hello... world?!",
        long_word.as_str(),
    ];
    for &s in &corpus {
        let got = text_to_phonemes(s);
        let expected = ref_text_to_phonemes_linear_baseline(s);
        assert_eq!(got, expected, "text_to_phonemes parity mismatch on {s:?}");
    }
}

// ---------------------------------------------------------------------------
// 2. Klatt Synthesis Parity, Silence, Clipping, NaN/Inf, 0-Len Edge Cases
// ---------------------------------------------------------------------------

#[test]
fn klatt_synthesis_matches_exact_f64_reference_across_profiles() {
    let text = "Dr. Smith paid $42.50 at St. John, right? Audio system ready at 24kHz!";
    let tokens = text_to_phonemes(text);
    for profile in [
        VoiceProfile::default(),
        VoiceProfile::warm_baritone(),
        VoiceProfile::bright_soprano(),
    ] {
        let engine = TtsEngine::new(profile);
        let frames = engine.plan_prosody(&tokens);
        let expected = ref_synthesize_prosody_f64(profile, &frames);
        let actual = engine.synthesize_prosody(&frames);
        assert_eq!(actual.len(), expected.len());

        let mut sig_sq = 0.0f64;
        let mut err_sq = 0.0f64;
        let mut max_err = 0.0f64;
        for (&r, &g) in expected.iter().zip(actual.iter()) {
            assert!(g.is_finite() && (-1.0..=1.0).contains(&g));
            let rf = r as f64;
            let e = (rf - g as f64).abs();
            sig_sq += rf * rf;
            err_sq += e * e;
            if e > max_err {
                max_err = e;
            }
        }
        let snr_db = 10.0 * (sig_sq / err_sq.max(1e-30)).log10();
        assert!(
            snr_db >= 60.0 && max_err < 0.005,
            "profile {profile:?} failed parity: snr={snr_db:.2} dB, max_err={max_err:.6}"
        );
    }
}

#[test]
fn synthesis_handles_silent_clipping_nan_inf_denormal_and_zero_len() {
    // 0-length inputs
    let engine = TtsEngine::default();
    assert!(engine.plan_prosody(&[]).is_empty());
    assert!(engine.synthesize_prosody(&[]).is_empty());
    assert!(engine.synthesize_text("").is_empty());
    assert!(engine.synthesize_text("   \t\n").is_empty());
    assert!(engine.synthesize_text_i16("").is_empty());

    // Muted profile (gain = 0.0): exact silence fast path
    let muted = TtsEngine::new(VoiceProfile {
        gain: 0.0,
        ..VoiceProfile::default()
    });
    let muted_pcm = muted.synthesize_text("Hello SexOS world.");
    assert!(!muted_pcm.is_empty());
    assert!(muted_pcm.iter().all(|&s| s == 0.0));

    // Pause-only utterance & long pause tail (verifies exact O(1) silence skip)
    let pause_frames = [
        ProsodyFrame {
            phoneme: Phoneme::AA,
            stress: STRESS_PRIMARY,
            duration_ms: 80.0,
            f0_start_hz: 150.0,
            f0_end_hz: 140.0,
            energy: 1.0,
        },
        ProsodyFrame {
            phoneme: Phoneme::Pause(PauseKind::Period),
            stress: STRESS_NONE,
            duration_ms: 2_500.0,
            f0_start_hz: 150.0,
            f0_end_hz: 150.0,
            energy: 0.0,
        },
        ProsodyFrame {
            phoneme: Phoneme::S,
            stress: STRESS_NONE,
            duration_ms: 80.0,
            f0_start_hz: 150.0,
            f0_end_hz: 150.0,
            energy: 0.8,
        },
    ];
    let pause_expected = ref_synthesize_prosody_f64(VoiceProfile::default(), &pause_frames);
    let pause_actual = engine.synthesize_prosody(&pause_frames);
    assert_eq!(pause_actual.len(), pause_expected.len());
    // Noise & phase state stay synchronized across the 2.5s silence skip!
    let mut sig_sq = 0.0f64;
    let mut err_sq = 0.0f64;
    for (&r, &g) in pause_expected.iter().zip(pause_actual.iter()) {
        assert!(g.is_finite() && (-1.0..=1.0).contains(&g));
        sig_sq += (r as f64) * (r as f64);
        let e = (r as f64) - (g as f64);
        err_sq += e * e;
    }
    assert!(
        err_sq * 1_000_000.0 <= sig_sq,
        "post-silence-skip SNR < 60 dB: sig_sq={sig_sq}, err_sq={err_sq}"
    );

    // Clipping / extreme overdrive & NaN / Inf / subnormal parameters
    let extreme = TtsEngine::new(VoiceProfile {
        base_pitch_hz: f32::INFINITY,
        speaking_rate: f32::NAN,
        formant_scale: 999.0,
        breathiness: 100.0,
        gain: 100.0,
    });
    assert_eq!(extreme.profile().speaking_rate, 1.0);
    assert!(extreme.profile().gain <= 1.0);
    assert!(
        (MIN_SPEAKING_RATE..=MAX_SPEAKING_RATE).contains(&extreme.profile().speaking_rate)
    );

    let hostile_frames = [
        ProsodyFrame {
            phoneme: Phoneme::AA,
            stress: 255,
            duration_ms: 0.0,
            f0_start_hz: f32::NAN,
            f0_end_hz: f32::NEG_INFINITY,
            energy: f32::INFINITY,
        },
        ProsodyFrame {
            phoneme: Phoneme::IY,
            stress: 0,
            duration_ms: -50.0,
            f0_start_hz: 1e-40, // subnormal
            f0_end_hz: 1e-40,
            energy: 1e-40,
        },
        ProsodyFrame {
            phoneme: Phoneme::SH,
            stress: 1,
            duration_ms: f32::NAN,
            f0_start_hz: 1e9,
            f0_end_hz: -1e9,
            energy: 999.0,
        },
    ];
    let hostile_pcm = extreme.synthesize_prosody(&hostile_frames);
    assert!(!hostile_pcm.is_empty());
    assert!(hostile_pcm
        .iter()
        .all(|s| s.is_finite() && (-1.0..=1.0).contains(s)));

    // Extreme single-frame duration clamps cleanly without OOM.
    let clamped_pcm = muted.synthesize_prosody(&[ProsodyFrame {
        phoneme: Phoneme::Pause(PauseKind::Period),
        stress: 0,
        duration_ms: f32::MAX,
        f0_start_hz: 150.0,
        f0_end_hz: 150.0,
        energy: 0.0,
    }]);
    assert_eq!(clamped_pcm.len(), 60 * (SAMPLE_RATE as usize));
}

#[test]
fn high_f0_voiced_frames_do_not_drop_glottal_pulses_on_u64_wraparound() {
    // Regression test for high F0 (>= ~3429 Hz up to max_f0 = 10,800 Hz), where 7 phase steps
    // exceed one full 2^64 cycle and could otherwise falsely satisfy `p7 >= p0` in the 8-sample
    // closed-glottis chunk fast path.
    let cases = [
        (3_600.0f32, 3_600.0f32, 1e-6f32),
        (3_600.0, 3_600.0, 0.04),
        (3_400.0, 4_200.0, 0.04),
        (10_000.0, 10_000.0, 0.04),
        (10_000.0, 3_600.0, 1e-6),
    ];

    for (f0_start, f0_end, breathiness) in cases {
        let profile = VoiceProfile {
            breathiness,
            ..VoiceProfile::default()
        };
        let frames = [ProsodyFrame {
            phoneme: Phoneme::AA,
            stress: STRESS_PRIMARY,
            duration_ms: 100.0,
            f0_start_hz: f0_start,
            f0_end_hz: f0_end,
            energy: 1.0,
        }];
        let engine = TtsEngine::new(profile);
        let expected = ref_synthesize_prosody_f64(profile, &frames);
        let actual = engine.synthesize_prosody(&frames);
        assert_eq!(actual.len(), expected.len());

        let mut sig_sq = 0.0f64;
        let mut err_sq = 0.0f64;
        let mut max_err = 0.0f64;
        for (&r, &g) in expected.iter().zip(actual.iter()) {
            assert!(g.is_finite() && (-1.0..=1.0).contains(&g));
            let rf = r as f64;
            let e = (rf - g as f64).abs();
            sig_sq += rf * rf;
            err_sq += e * e;
            if e > max_err {
                max_err = e;
            }
        }
        let snr_db = 10.0 * (sig_sq / err_sq.max(1e-30)).log10();
        assert!(
            snr_db >= 60.0 && max_err < 0.005,
            "high-F0 parity failed (f0={f0_start}->{f0_end}, breath={breathiness}): snr={snr_db:.2} dB, max_err={max_err:.6}"
        );
    }
}

// ---------------------------------------------------------------------------
// 3. Wire Codec & Bearer Token Security / Error-Precedence Parity
// ---------------------------------------------------------------------------

#[test]
fn wire_codec_and_bearer_token_strict_edge_cases() {
    let mut buf = [0u8; MAX_FRAME];
    let all_msgs = [
        Message::Submit {
            job_id: 1,
            data: Submit {
                operation: Operation::CreateVoice,
                seed: 0,
                voice_id: 0,
                reference_asset_id: 99,
                max_frames: 1,
                language: "",
                model: "m",
                text: "",
            },
        },
        Message::Submit {
            job_id: 2,
            data: Submit {
                operation: Operation::Synthesize,
                seed: u64::MAX,
                voice_id: 7,
                reference_asset_id: 0,
                max_frames: 48_000,
                language: "en-US",
                model: "MOSS-TTS-v1.5",
                text: "Hello, SexOS!",
            },
        },
        Message::Submit {
            job_id: 3,
            data: Submit {
                operation: Operation::Continue,
                seed: 42,
                voice_id: 3,
                reference_asset_id: 77,
                max_frames: 96_000,
                language: "en",
                model: "m",
                text: "Continue speaking.",
            },
        },
        Message::Cancel { job_id: 4 },
        Message::GetStatus { job_id: 5 },
        Message::Status {
            job_id: 6,
            data: Status {
                state: JobState::Failed,
                progress_bps: 10_000,
                error_code: 404,
            },
        },
        Message::Result {
            job_id: 7,
            data: ResultAsset {
                asset_id: 88,
                sample_rate: 192_000,
                channels: 8,
                frames: 1,
                content_hash: [0xAB; 32],
                seed: 123,
                model: "MOSS-TTS-v1.5",
            },
        },
    ];

    for &msg in &all_msgs {
        let len = encode(msg, &mut buf).expect("valid encode");
        assert_eq!(decode(&buf[..len]).expect("valid decode"), msg);
        // Trailing byte rejected
        buf[len] = 0;
        assert_eq!(decode(&buf[..len + 1]), Err(Error::Trailing));
        // Truncated prefix rejected (Short or earlier error)
        for cut in 0..len {
            assert!(decode(&buf[..cut]).is_err());
        }
        // Buffer too small rejected
        assert_eq!(encode(msg, &mut buf[..len - 1]), Err(Error::TooLong));
    }

    // Header errors & error precedence
    assert_eq!(decode(&[]), Err(Error::Short));
    assert_eq!(decode(&[0u8; MAX_FRAME + 1]), Err(Error::TooLong));
    let n = encode(Message::Cancel { job_id: 1 }, &mut buf).unwrap();
    buf[0] = b'X';
    assert_eq!(decode(&buf[..n]), Err(Error::Magic));
    buf[0] = b'S';
    buf[4] = VERSION + 1;
    assert_eq!(decode(&buf[..n]), Err(Error::Version));
    buf[4] = VERSION;
    buf[5] = 99;
    assert_eq!(decode(&buf[..n]), Err(Error::Kind));
    buf[5] = 2;
    buf[6] = 1;
    assert_eq!(decode(&buf[..n]), Err(Error::Value));
    buf[6] = 0;
    // Zero job_id rejected
    assert_eq!(encode(Message::Cancel { job_id: 0 }, &mut buf), Err(Error::Value));
    assert_eq!(encode(Message::Cancel { job_id: 1 }, &mut []), Err(Error::TooLong));

    // Boundary lengths for language / model / text
    let max_lang = "a".repeat(MAX_LANGUAGE);
    let max_model = "b".repeat(MAX_MODEL);
    let max_text = "c".repeat(MAX_TEXT);
    let max_submit = Message::Submit {
        job_id: 99,
        data: Submit {
            operation: Operation::Synthesize,
            seed: 1,
            voice_id: 1,
            reference_asset_id: 0,
            max_frames: 100,
            language: &max_lang,
            model: &max_model,
            text: &max_text,
        },
    };
    let len = encode(max_submit, &mut buf).unwrap();
    assert_eq!(decode(&buf[..len]).unwrap(), max_submit);

    // Bearer token rejects C0, space, DEL (0x7F), C1/high bytes (>= 0x80), header breaks, > 256 B.
    assert_eq!(bearer_token(b""), None);
    assert_eq!(bearer_token(b"   \t\r\n "), None);
    assert_eq!(bearer_token(b"abc\x7fdef"), None);
    assert_eq!(bearer_token(b"abc\x80def"), None);
    assert_eq!(bearer_token(b"abc\x85def"), None);
    assert_eq!(bearer_token(b"abc\xffdef"), None);
    assert_eq!(bearer_token(b"abc\r\nX-Inject: 1"), None);
    assert_eq!(bearer_token(&[b'!'; 256]), Some(&[b'!'; 256][..]));
    assert_eq!(bearer_token(&[b'~'; 257]), None);
}

// ---------------------------------------------------------------------------
// 4. BEFORE -> AFTER Benchmarks (`black_box`, meaningful under `--release`)
// ---------------------------------------------------------------------------

#[test]
fn voice_perf_before_after_benchmarks() {
    let text = "Dr. Smith paid $42.50 at St. John for 16ms latency at 440Hz and 24kHz, achieving 99.5% accuracy! The quick brown fox jumps over the lazy dog. Ready to play audio on SexOS screen reader?";

    let g2p_iters: usize = if cfg!(debug_assertions) { 10 } else { 2_000 };
    let synth_iters: usize = if cfg!(debug_assertions) { 1 } else { 10 };

    // 1. G2P: linear-scan + full-text normalization buffer vs O(1) match + streaming stack G2P.
    let t0 = Instant::now();
    for _ in 0..g2p_iters {
        black_box(ref_text_to_phonemes_linear_baseline(black_box(text)));
    }
    let g2p_before_us = t0.elapsed().as_secs_f64() * 1e6 / (g2p_iters as f64);

    let t1 = Instant::now();
    for _ in 0..g2p_iters {
        black_box(text_to_phonemes(black_box(text)));
    }
    let g2p_after_us = t1.elapsed().as_secs_f64() * 1e6 / (g2p_iters as f64);

    // 2. Klatt synthesis: exact per-sample f64 Klatt vs 4-step look-ahead + LUT + PF + M^8.
    let engine = TtsEngine::default();
    let tokens = text_to_phonemes(text);
    let frames = engine.plan_prosody(&tokens);

    let t2 = Instant::now();
    for _ in 0..synth_iters {
        black_box(ref_synthesize_prosody_f64(
            VoiceProfile::default(),
            black_box(&frames),
        ));
    }
    let synth_before_us = t2.elapsed().as_secs_f64() * 1e6 / (synth_iters as f64);

    let t3 = Instant::now();
    for _ in 0..synth_iters {
        black_box(engine.synthesize_prosody(black_box(&frames)));
    }
    let synth_after_us = t3.elapsed().as_secs_f64() * 1e6 / (synth_iters as f64);

    // 3. Long pause synthesis (10s @ 24 kHz = 240,000 samples): per-sample vs O(1) GF(2) skip.
    let pause_frame = [ProsodyFrame {
        phoneme: Phoneme::Pause(PauseKind::Period),
        stress: STRESS_NONE,
        duration_ms: 10_000.0,
        f0_start_hz: 155.0,
        f0_end_hz: 155.0,
        energy: 0.0,
    }];
    let t4 = Instant::now();
    for _ in 0..synth_iters {
        black_box(ref_synthesize_prosody_f64(
            VoiceProfile::default(),
            black_box(&pause_frame),
        ));
    }
    let pause_before_us = t4.elapsed().as_secs_f64() * 1e6 / (synth_iters as f64);

    let t5 = Instant::now();
    for _ in 0..synth_iters {
        black_box(engine.synthesize_prosody(black_box(&pause_frame)));
    }
    let pause_after_us = t5.elapsed().as_secs_f64() * 1e6 / (synth_iters as f64);

    eprintln!(
        "[sex-voice bench] text_to_phonemes: {g2p_before_us:.2} -> {g2p_after_us:.2} us ({:.2}x)",
        g2p_before_us / g2p_after_us.max(1e-9)
    );
    eprintln!(
        "[sex-voice bench] synthesize_prosody ({} samples): {synth_before_us:.1} -> {synth_after_us:.1} us ({:.2}x)",
        engine.synthesize_prosody(&frames).len(),
        synth_before_us / synth_after_us.max(1e-9)
    );
    eprintln!(
        "[sex-voice bench] pause 10s (240k samples): {pause_before_us:.1} -> {pause_after_us:.1} us ({:.1}x)",
        pause_before_us / pause_after_us.max(1e-9)
    );

    assert!(g2p_after_us > 0.0 && synth_after_us > 0.0 && pause_after_us > 0.0);
}
