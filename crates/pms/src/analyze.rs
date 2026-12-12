//! Acoustic analyzer for comparing rendered physical-model audio against
//! black-box SWAM reference WAV captures.

use crate::dsp::fft_in_place;
use crate::wav::WavAudio;

pub struct AcousticReport {
    pub sample_rate: u32,
    pub duration_s: f64,
    pub peak_db: f64,
    pub rms_db: f64,
    pub f0_hz: f64,
    pub centroid_hz: f64,
    pub harmonics_db: [f64; 8], // H1..H8 relative to max harmonic
    pub band_db: [f64; 5],      // 200-400, 400-800, 800-1600, 1600-3500, 3500-8000 Hz
}

pub fn analyze(wav: &WavAudio) -> AcousticReport {
    let mono = wav.to_mono();
    let fs = wav.sample_rate as f64;
    let duration_s = mono.len() as f64 / fs;

    let mut peak = 0.0_f64;
    let mut sum_sq = 0.0_f64;
    for &s in &mono {
        peak = peak.max(s.abs());
        sum_sq += s * s;
    }
    let rms = (sum_sq / mono.len().max(1) as f64).sqrt();
    let peak_db = 20.0 * peak.max(1e-9).log10();
    let rms_db = 20.0 * rms.max(1e-9).log10();

    // Find the loudest steady window (16384 samples ~ 341 ms at 48 kHz)
    let win = 16384usize.min(mono.len().next_power_of_two() >> 1).max(1024);
    let mut best_start = 0usize;
    let mut best_energy = -1.0_f64;
    let step = (win / 4).max(256);
    if mono.len() > win {
        let mut pos = 0;
        while pos + win <= mono.len() {
            let e: f64 = mono[pos..pos + win].iter().map(|x| x * x).sum();
            if e > best_energy {
                best_energy = e;
                best_start = pos;
            }
            pos += step;
        }
    }

    let seg = &mono[best_start..(best_start + win).min(mono.len())];

    // Estimate f0 via normalized autocorrelation in violin range (170 Hz .. 1600 Hz)
    let f0_hz = estimate_f0(seg, fs);

    // Hann-windowed FFT of steady segment
    let n = win.next_power_of_two();
    let mut re = vec![0.0; n];
    let mut im = vec![0.0; n];
    for i in 0..seg.len() {
        let w = 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / (seg.len() as f64)).cos();
        re[i] = seg[i] * w;
    }
    fft_in_place(&mut re, &mut im);

    let half = n / 2;
    let bin_hz = fs / n as f64;
    let mut mag = vec![0.0; half];
    let mut num_c = 0.0;
    let mut den_c = 0.0;

    let band_edges = [
        (200.0, 400.0),
        (400.0, 800.0),
        (800.0, 1600.0),
        (1600.0, 3500.0),
        (3500.0, 8000.0),
    ];
    let mut band_pow = [0.0_f64; 5];

    for k in 1..half {
        let f = k as f64 * bin_hz;
        let m = (re[k] * re[k] + im[k] * im[k]).sqrt();
        mag[k] = m;
        if (60.0..=12000.0).contains(&f) {
            num_c += f * m;
            den_c += m;
        }
        for (bi, &(lo, hi)) in band_edges.iter().enumerate() {
            if f >= lo && f < hi {
                band_pow[bi] += m * m;
            }
        }
    }

    let centroid_hz = if den_c > 1e-12 { num_c / den_c } else { 0.0 };

    // Extract harmonic amplitudes H1..H8 around f0
    let mut harm_lin = [0.0_f64; 8];
    if f0_hz > 25.0 {
        for h in 0..8 {
            let target = f0_hz * (h + 1) as f64;
            let lo_k = ((target * 0.96) / bin_hz).floor().max(1.0) as usize;
            let hi_k = ((target * 1.04) / bin_hz).ceil().min((half - 1) as f64) as usize;
            let mut pk = 0.0_f64;
            for k in lo_k..=hi_k {
                pk = pk.max(mag[k]);
            }
            harm_lin[h] = pk;
        }
    }
    let max_h = harm_lin.iter().copied().fold(1e-12_f64, f64::max);
    let mut harmonics_db = [-90.0_f64; 8];
    for h in 0..8 {
        harmonics_db[h] = 20.0 * (harm_lin[h] / max_h).max(1e-5).log10();
    }

    let max_b = band_pow.iter().copied().fold(1e-12_f64, f64::max);
    let mut band_db = [-90.0_f64; 5];
    for i in 0..5 {
        band_db[i] = 10.0 * (band_pow[i] / max_b).max(1e-9).log10();
    }

    AcousticReport {
        sample_rate: wav.sample_rate,
        duration_s,
        peak_db,
        rms_db,
        f0_hz,
        centroid_hz,
        harmonics_db,
        band_db,
    }
}

fn estimate_f0(seg: &[f64], fs: f64) -> f64 {
    let n = seg.len().min(8192);
    if n < 512 {
        return 0.0;
    }
    let min_lag = (fs / 2400.0).floor() as usize;
    let max_lag = ((fs / 35.0).ceil() as usize).min(n / 2);

    let mut best_lag = 0usize;
    let mut best_val = -1.0_f64;
    let mut acf = vec![0.0_f64; max_lag + 2];

    for lag in min_lag..=max_lag {
        let mut sum = 0.0;
        let mut e0 = 0.0;
        let mut e1 = 0.0;
        for i in 0..(n - lag) {
            let a = seg[i];
            let b = seg[i + lag];
            sum += a * b;
            e0 += a * a;
            e1 += b * b;
        }
        let denom = (e0 * e1).sqrt().max(1e-12);
        let r = sum / denom;
        acf[lag] = r;
    }

    // Pick first strong peak above 0.85 * global_max to avoid octave-down error
    let global_max = acf[min_lag..=max_lag]
        .iter()
        .copied()
        .fold(0.0_f64, f64::max);
    let thresh = global_max * 0.88;

    for lag in (min_lag + 1)..max_lag {
        if acf[lag] >= thresh && acf[lag] >= acf[lag - 1] && acf[lag] >= acf[lag + 1] {
            best_lag = lag;
            best_val = acf[lag];
            break;
        }
    }
    if best_lag == 0 || best_val < 0.25 {
        return 0.0;
    }

    // Parabolic interpolation around best_lag
    let y0 = acf[best_lag - 1];
    let y1 = acf[best_lag];
    let y2 = acf[best_lag + 1];
    let denom = y0 - 2.0 * y1 + y2;
    let delta = if denom.abs() > 1e-12 {
        0.5 * (y0 - y2) / denom
    } else {
        0.0
    };
    fs / (best_lag as f64 + delta)
}

pub fn print_report(label: &str, r: &AcousticReport) {
    println!("=== {} ===", label);
    println!(
        "  rate={} Hz  dur={:.2}s  peak={:.1} dBFS  rms={:.1} dBFS",
        r.sample_rate, r.duration_s, r.peak_db, r.rms_db
    );
    println!("  f0={:.2} Hz  centroid={:.0} Hz", r.f0_hz, r.centroid_hz);
    print!("  harmonics (H1..H8 dB):");
    for (i, &h) in r.harmonics_db.iter().enumerate() {
        print!(" H{}:{:+.1}", i + 1, h);
    }
    println!();
    println!(
        "  bands (dB): 200-400:{:+.1}  400-800:{:+.1}  800-1.6k:{:+.1}  1.6k-3.5k:{:+.1}  3.5k-8k:{:+.1}",
        r.band_db[0], r.band_db[1], r.band_db[2], r.band_db[3], r.band_db[4]
    );
}
