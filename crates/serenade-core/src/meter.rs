//! Real-time level metering: Sample-accurate Peak & RMS meters,
//! dBFS conversions, peak-hold decay, and clipping detection.

use crate::fast_math::{abs_f32, fast_exp2f, fast_log2f, DB_PER_OCTAVE, OCTAVES_PER_DB};

/// Minimum linear threshold floor for dBFS calculation (-120 dBFS).
pub const MIN_DBFS_LINEAR: f32 = 0.000001; // 1e-6 -> -120 dBFS
/// Clamped floor for dBFS output.
pub const MIN_DBFS: f32 = -120.0;

/// Converts a linear amplitude (0.0 ..= 1.0+) to dBFS.
///
/// 1.0 corresponds to 0.0 dBFS. Values below 1e-6 or non-finite are clamped to -120.0 dBFS.
#[inline]
pub fn linear_to_dbfs(linear: f32) -> f32 {
    if !linear.is_finite() {
        return MIN_DBFS;
    }
    let abs_val = abs_f32(linear);
    if abs_val <= MIN_DBFS_LINEAR {
        return MIN_DBFS;
    }
    DB_PER_OCTAVE * fast_log2f(abs_val)
}

/// Converts a dBFS level to linear amplitude.
///
/// 0.0 dBFS corresponds to 1.0. -6.02 dBFS corresponds to ~0.5.
#[inline]
pub fn dbfs_to_linear(dbfs: f32) -> f32 {
    if dbfs <= MIN_DBFS || !dbfs.is_finite() {
        return 0.0;
    }
    fast_exp2f(dbfs * OCTAVES_PER_DB)
}

/// Fast integer dBFS approximation in pure `no_std` without transcendental functions.
///
/// Uses IEEE-754 binary floating-point representation (`linear.to_bits()`)
/// to approximate $20 \log_{10}(\text{amplitude}) \approx 6.0206 \log_2(\text{amplitude})$.
///
/// Returns an integer dBFS value clamped between -120 and +24 dBFS.
pub fn linear_to_dbfs_approx(linear: f32) -> i16 {
    let abs_val = if linear < 0.0 { -linear } else { linear };
    if abs_val <= MIN_DBFS_LINEAR || !abs_val.is_finite() {
        return -120;
    }

    let bits = abs_val.to_bits();
    let exponent = ((bits >> 23) & 0xFF) as i32 - 127;
    // Mantissa in [0.0, 1.0)
    let mantissa_bits = bits & 0x007F_FFFF;
    // Fast linear approximation of log2(1 + m) ~ m * (1.442695 - 0.442695 * m)
    // For integer precision, m itself is already within 0.08 dB of log2(1+m).
    let m = mantissa_bits as f32 / 8388608.0;
    let log2_val = exponent as f32 + m * (1.34 - 0.34 * m);

    // 20 * log10(2) = 6.0205999
    let db = (log2_val * 6.0206) as i32;

    if db < -120 {
        -120
    } else if db > 24 {
        24
    } else {
        db as i16
    }
}

/// Per-channel metering status snapshot.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChannelMeter {
    /// Instantaneous peak amplitude in linear scale (0.0..=1.0+).
    pub peak: f32,
    /// Instantaneous peak in dBFS.
    pub peak_dbfs: f32,
    /// Integer approximation of peak in dBFS.
    pub peak_dbfs_approx: i16,
    /// Held peak amplitude in linear scale with decay.
    pub held_peak: f32,
    /// Held peak in dBFS.
    pub held_peak_dbfs: f32,
    /// RMS amplitude in linear scale.
    pub rms: f32,
    /// RMS level in dBFS.
    pub rms_dbfs: f32,
    /// Cumulative count of samples that clipped (>= 0.9999 or <= -0.9999).
    pub clip_count: u64,
}

impl Default for ChannelMeter {
    fn default() -> Self {
        Self {
            peak: 0.0,
            peak_dbfs: MIN_DBFS,
            peak_dbfs_approx: -120,
            held_peak: 0.0,
            held_peak_dbfs: MIN_DBFS,
            rms: 0.0,
            rms_dbfs: MIN_DBFS,
            clip_count: 0,
        }
    }
}

/// Sample-accurate stereo/mono Peak and RMS level meter with peak-hold decay
/// and clipping detection.
#[derive(Clone, Debug)]
pub struct LevelMeter {
    channels: u16,
    sample_rate: u32,
    peak_hold_frames: u32,
    decay_rate_per_frame: f32,

    // Per-channel state (up to 2 channels supported natively)
    current_peak: [f32; 2],
    held_peak: [f32; 2],
    hold_remaining_frames: [u32; 2],
    rms_sum_squares: [f64; 2],
    rms_sample_count: [usize; 2],
    last_rms: [f32; 2],
    clip_count: [u64; 2],
}

impl LevelMeter {
    /// Creates a new level meter.
    ///
    /// - `channels`: 1 (mono) or 2 (stereo).
    /// - `sample_rate`: e.g. 48000 Hz.
    /// - `hold_ms`: peak-hold duration in milliseconds before decay begins (e.g. 1500 ms).
    /// - `decay_db_per_sec`: decay rate in dB/sec once hold expires (e.g. 20.0 dB/s).
    pub fn new(channels: u16, sample_rate: u32, hold_ms: u32, decay_db_per_sec: f32) -> Self {
        let ch = if channels <= 1 { 1 } else { 2 };
        let sr = if sample_rate == 0 { 48000 } else { sample_rate };
        let hold_frames = (sr as u64 * hold_ms as u64 / 1000) as u32;

        let decay = if decay_db_per_sec.is_finite() && decay_db_per_sec >= 0.0 {
            decay_db_per_sec
        } else {
            20.0
        };
        let db_per_frame = decay / (sr as f32);
        let decay_rate_per_frame = libm::powf(10.0, -db_per_frame / 20.0);

        Self {
            channels: ch,
            sample_rate: sr,
            peak_hold_frames: hold_frames,
            decay_rate_per_frame,
            current_peak: [0.0; 2],
            held_peak: [0.0; 2],
            hold_remaining_frames: [0; 2],
            rms_sum_squares: [0.0; 2],
            rms_sample_count: [0; 2],
            last_rms: [0.0; 2],
            clip_count: [0; 2],
        }
    }

    /// Returns the sample rate configured for this meter.
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Process a single frame of audio (1 sample for mono, 2 for stereo).
    pub fn process_frame(&mut self, frame: &[f32]) {
        let ch_count = self.channels as usize;
        let count = if frame.len() < ch_count { frame.len() } else { ch_count };

        for ch in 0..count {
            let sample = if frame[ch].is_finite() { frame[ch] } else { 0.0 };
            let abs_val = if sample < 0.0 { -sample } else { sample };

            // Clipping detection (standard threshold 0.9999 or 1.0)
            if abs_val >= 0.9999 {
                self.clip_count[ch] = self.clip_count[ch].saturating_add(1);
            }

            // Current peak
            if abs_val > self.current_peak[ch] {
                self.current_peak[ch] = abs_val;
            }

            // Peak hold & decay
            if abs_val >= self.held_peak[ch] {
                self.held_peak[ch] = abs_val;
                self.hold_remaining_frames[ch] = self.peak_hold_frames;
            } else if self.hold_remaining_frames[ch] > 0 {
                self.hold_remaining_frames[ch] -= 1;
            } else {
                self.held_peak[ch] *= self.decay_rate_per_frame;
                if self.held_peak[ch] < MIN_DBFS_LINEAR {
                    self.held_peak[ch] = 0.0;
                }
            }

            // RMS accumulation
            self.rms_sum_squares[ch] += (abs_val as f64) * (abs_val as f64);
            self.rms_sample_count[ch] += 1;
        }

        // For mono configured with 1 channel, copy channel 0 to channel 1 for consistent stereo readout
        if self.channels == 1 {
            self.current_peak[1] = self.current_peak[0];
            self.held_peak[1] = self.held_peak[0];
            self.hold_remaining_frames[1] = self.hold_remaining_frames[0];
            self.clip_count[1] = self.clip_count[0];
        }
    }

    /// Process a block of interleaved samples.
    pub fn process_block(&mut self, samples: &[f32]) {
        const CHUNK: usize = 256;
        let hold_frames = self.peak_hold_frames;
        let decay = self.decay_rate_per_frame;
        // Precompute decay^CHUNK in f64 to avoid compounding f32 squaring rounding error.
        let decay_chunk = if samples.len() >= CHUNK {
            let mut d = decay as f64;
            // CHUNK = 256 = 2^8 -> 8 squarings (0 libm calls)
            for _ in 0..8 {
                d *= d;
            }
            d as f32
        } else {
            1.0
        };

        if self.channels == 1 {
            let mut cur_peak = self.current_peak[0];
            let mut held_peak = self.held_peak[0];
            let mut hold_rem = self.hold_remaining_frames[0];
            let mut sum_sq = self.rms_sum_squares[0];
            let mut clips = self.clip_count[0];

            let chunks = samples.chunks_exact(CHUNK);
            let rem_slice = chunks.remainder();

            for chunk in chunks {
                let mut c_max = 0.0f32;
                let mut c_clips = 0u64;
                let mut s0 = 0.0f64;
                let mut s1 = 0.0f64;
                let mut s2 = 0.0f64;
                let mut s3 = 0.0f64;
                for quad in chunk.chunks_exact(4) {
                    let a0 = if quad[0].is_finite() { abs_f32(quad[0]) } else { 0.0 };
                    let a1 = if quad[1].is_finite() { abs_f32(quad[1]) } else { 0.0 };
                    let a2 = if quad[2].is_finite() { abs_f32(quad[2]) } else { 0.0 };
                    let a3 = if quad[3].is_finite() { abs_f32(quad[3]) } else { 0.0 };
                    c_clips += (a0 >= 0.9999) as u64
                        + (a1 >= 0.9999) as u64
                        + (a2 >= 0.9999) as u64
                        + (a3 >= 0.9999) as u64;
                    let m01 = if a0 > a1 { a0 } else { a1 };
                    let m23 = if a2 > a3 { a2 } else { a3 };
                    let m = if m01 > m23 { m01 } else { m23 };
                    if m > c_max {
                        c_max = m;
                    }
                    s0 += (a0 as f64) * (a0 as f64);
                    s1 += (a1 as f64) * (a1 as f64);
                    s2 += (a2 as f64) * (a2 as f64);
                    s3 += (a3 as f64) * (a3 as f64);
                }
                clips = clips.saturating_add(c_clips);
                if c_max > cur_peak {
                    cur_peak = c_max;
                }
                sum_sq += (s0 + s1) + (s2 + s3);

                // Fast-skip per-sample peak-hold state machine when no sample in chunk can beat held_peak
                if hold_rem >= CHUNK as u32 && c_max < held_peak {
                    hold_rem -= CHUNK as u32;
                } else if hold_rem == 0 && c_max < held_peak * decay_chunk {
                    held_peak *= decay_chunk;
                    if held_peak < MIN_DBFS_LINEAR {
                        held_peak = 0.0;
                    }
                } else {
                    for &raw in chunk {
                        let a = if raw.is_finite() { abs_f32(raw) } else { 0.0 };
                        if a >= held_peak {
                            held_peak = a;
                            hold_rem = hold_frames;
                        } else if hold_rem > 0 {
                            hold_rem -= 1;
                        } else {
                            held_peak *= decay;
                            if held_peak < MIN_DBFS_LINEAR {
                                held_peak = 0.0;
                            }
                        }
                    }
                }
            }

            for &raw in rem_slice {
                let abs_val = if raw.is_finite() { abs_f32(raw) } else { 0.0 };
                if abs_val >= 0.9999 {
                    clips = clips.saturating_add(1);
                }
                if abs_val > cur_peak {
                    cur_peak = abs_val;
                }
                if abs_val >= held_peak {
                    held_peak = abs_val;
                    hold_rem = hold_frames;
                } else if hold_rem > 0 {
                    hold_rem -= 1;
                } else {
                    held_peak *= decay;
                    if held_peak < MIN_DBFS_LINEAR {
                        held_peak = 0.0;
                    }
                }
                let a64 = abs_val as f64;
                sum_sq += a64 * a64;
            }

            self.current_peak[0] = cur_peak;
            self.held_peak[0] = held_peak;
            self.hold_remaining_frames[0] = hold_rem;
            self.rms_sum_squares[0] = sum_sq;
            self.rms_sample_count[0] += samples.len();
            self.clip_count[0] = clips;

            if !samples.is_empty() {
                self.current_peak[1] = cur_peak;
                self.held_peak[1] = held_peak;
                self.hold_remaining_frames[1] = hold_rem;
                self.clip_count[1] = clips;
            }
        } else {
            let mut cur0 = self.current_peak[0];
            let mut held0 = self.held_peak[0];
            let mut rem0 = self.hold_remaining_frames[0];
            let mut sq0 = self.rms_sum_squares[0];
            let mut clips0 = self.clip_count[0];

            let mut cur1 = self.current_peak[1];
            let mut held1 = self.held_peak[1];
            let mut rem1 = self.hold_remaining_frames[1];
            let mut sq1 = self.rms_sum_squares[1];
            let mut clips1 = self.clip_count[1];

            let num_frames = samples.len() / 2;
            let chunks = samples[..num_frames * 2].chunks_exact(CHUNK * 2);
            let rem_slice = chunks.remainder();

            for chunk in chunks {
                let mut c_max0 = 0.0f32;
                let mut c_max1 = 0.0f32;
                let mut c_clips0 = 0u64;
                let mut c_clips1 = 0u64;
                let mut s0a = 0.0f64;
                let mut s0b = 0.0f64;
                let mut s1a = 0.0f64;
                let mut s1b = 0.0f64;

                for quad in chunk.chunks_exact(4) {
                    let l0 = if quad[0].is_finite() { abs_f32(quad[0]) } else { 0.0 };
                    let r0 = if quad[1].is_finite() { abs_f32(quad[1]) } else { 0.0 };
                    let l1 = if quad[2].is_finite() { abs_f32(quad[2]) } else { 0.0 };
                    let r1 = if quad[3].is_finite() { abs_f32(quad[3]) } else { 0.0 };
                    c_clips0 += (l0 >= 0.9999) as u64 + (l1 >= 0.9999) as u64;
                    c_clips1 += (r0 >= 0.9999) as u64 + (r1 >= 0.9999) as u64;
                    let ml = if l0 > l1 { l0 } else { l1 };
                    let mr = if r0 > r1 { r0 } else { r1 };
                    if ml > c_max0 { c_max0 = ml; }
                    if mr > c_max1 { c_max1 = mr; }
                    s0a += (l0 as f64) * (l0 as f64);
                    s1a += (r0 as f64) * (r0 as f64);
                    s0b += (l1 as f64) * (l1 as f64);
                    s1b += (r1 as f64) * (r1 as f64);
                }

                clips0 = clips0.saturating_add(c_clips0);
                clips1 = clips1.saturating_add(c_clips1);
                if c_max0 > cur0 { cur0 = c_max0; }
                if c_max1 > cur1 { cur1 = c_max1; }
                sq0 += s0a + s0b;
                sq1 += s1a + s1b;

                if rem0 >= CHUNK as u32 && c_max0 < held0 {
                    rem0 -= CHUNK as u32;
                } else if rem0 == 0 && c_max0 < held0 * decay_chunk {
                    held0 *= decay_chunk;
                    if held0 < MIN_DBFS_LINEAR {
                        held0 = 0.0;
                    }
                } else {
                    for pair in chunk.chunks_exact(2) {
                        let a0 = if pair[0].is_finite() { abs_f32(pair[0]) } else { 0.0 };
                        if a0 >= held0 {
                            held0 = a0;
                            rem0 = hold_frames;
                        } else if rem0 > 0 {
                            rem0 -= 1;
                        } else {
                            held0 *= decay;
                            if held0 < MIN_DBFS_LINEAR {
                                held0 = 0.0;
                            }
                        }
                    }
                }

                if rem1 >= CHUNK as u32 && c_max1 < held1 {
                    rem1 -= CHUNK as u32;
                } else if rem1 == 0 && c_max1 < held1 * decay_chunk {
                    held1 *= decay_chunk;
                    if held1 < MIN_DBFS_LINEAR {
                        held1 = 0.0;
                    }
                } else {
                    for pair in chunk.chunks_exact(2) {
                        let a1 = if pair[1].is_finite() { abs_f32(pair[1]) } else { 0.0 };
                        if a1 >= held1 {
                            held1 = a1;
                            rem1 = hold_frames;
                        } else if rem1 > 0 {
                            rem1 -= 1;
                        } else {
                            held1 *= decay;
                            if held1 < MIN_DBFS_LINEAR {
                                held1 = 0.0;
                            }
                        }
                    }
                }
            }

            for pair in rem_slice.chunks_exact(2) {
                let a0 = if pair[0].is_finite() { abs_f32(pair[0]) } else { 0.0 };
                if a0 >= 0.9999 { clips0 = clips0.saturating_add(1); }
                if a0 > cur0 { cur0 = a0; }
                if a0 >= held0 {
                    held0 = a0;
                    rem0 = hold_frames;
                } else if rem0 > 0 {
                    rem0 -= 1;
                } else {
                    held0 *= decay;
                    if held0 < MIN_DBFS_LINEAR { held0 = 0.0; }
                }
                sq0 += (a0 as f64) * (a0 as f64);

                let a1 = if pair[1].is_finite() { abs_f32(pair[1]) } else { 0.0 };
                if a1 >= 0.9999 { clips1 = clips1.saturating_add(1); }
                if a1 > cur1 { cur1 = a1; }
                if a1 >= held1 {
                    held1 = a1;
                    rem1 = hold_frames;
                } else if rem1 > 0 {
                    rem1 -= 1;
                } else {
                    held1 *= decay;
                    if held1 < MIN_DBFS_LINEAR { held1 = 0.0; }
                }
                sq1 += (a1 as f64) * (a1 as f64);
            }

            self.current_peak = [cur0, cur1];
            self.held_peak = [held0, held1];
            self.hold_remaining_frames = [rem0, rem1];
            self.rms_sum_squares = [sq0, sq1];
            self.rms_sample_count[0] += num_frames;
            self.rms_sample_count[1] += num_frames;
            self.clip_count = [clips0, clips1];
        }
    }

    /// Finalizes the RMS calculation for the current window and returns channel snapshots.
    pub fn snapshot(&mut self) -> [ChannelMeter; 2] {
        let mut result = [ChannelMeter::default(), ChannelMeter::default()];

        for ch in 0..2 {
            let rms = if self.rms_sample_count[ch] > 0 {
                let mean_sq = self.rms_sum_squares[ch] / (self.rms_sample_count[ch] as f64);
                let val = libm::sqrt(mean_sq) as f32;
                self.last_rms[ch] = val;
                // Reset RMS window accumulator
                self.rms_sum_squares[ch] = 0.0;
                self.rms_sample_count[ch] = 0;
                val
            } else {
                self.last_rms[ch]
            };

            let peak = self.current_peak[ch];
            let held = self.held_peak[ch];

            result[ch] = ChannelMeter {
                peak,
                peak_dbfs: linear_to_dbfs(peak),
                peak_dbfs_approx: linear_to_dbfs_approx(peak),
                held_peak: held,
                held_peak_dbfs: linear_to_dbfs(held),
                rms,
                rms_dbfs: linear_to_dbfs(rms),
                clip_count: self.clip_count[ch],
            };

            // Reset current instantaneous peak for the next block window
            self.current_peak[ch] = 0.0;
        }

        result
    }

    /// Resets the clipping counter.
    pub fn reset_clip_counts(&mut self) {
        self.clip_count = [0, 0];
    }

    /// Full meter reset.
    pub fn reset(&mut self) {
        self.current_peak = [0.0; 2];
        self.held_peak = [0.0; 2];
        self.hold_remaining_frames = [0; 2];
        self.rms_sum_squares = [0.0; 2];
        self.rms_sample_count = [0; 2];
        self.last_rms = [0.0; 2];
        self.clip_count = [0; 2];
    }
}
