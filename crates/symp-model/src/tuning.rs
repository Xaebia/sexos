// SPDX-License-Identifier: GPL-3.0-only
//! Zero-allocation `#![no_std]` Scala (`.scl`) microtuning parser and 128-note frequency table.

#[cfg(all(not(feature = "std"), not(test)))]
use crate::no_std_math::FloatExt;

/// Maximum scale degrees supported in a `.scl` file (128 MIDI notes).
pub const MAX_SCL_DEGREES: usize = 128;

/// Precomputed 128-note MIDI-to-Hz lookup table (zero heap allocation, `Copy`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TuningTable {
    freqs: [f32; 128],
}

impl Default for TuningTable {
    fn default() -> Self {
        Self::twelve_tet()
    }
}

/// Exact integer exponentiation (works identically in `std` and `no_std`).
#[inline]
fn pow_int(base: f32, exp: i32) -> f32 {
    if exp == 0 {
        return 1.0;
    }
    let mut result = 1.0_f32;
    let mut b = if exp < 0 { 1.0 / base } else { base };
    let mut e = exp.unsigned_abs();
    while e > 0 {
        if (e & 1) != 0 {
            result *= b;
        }
        b *= b;
        e >>= 1;
    }
    result
}

/// Parse a single `.scl` pitch line (already trimmed of leading whitespace) into a frequency ratio.
///
/// Per the Scala `.scl` specification:
/// - Anything after the first whitespace on a pitch line is ignored.
/// - A value containing `.` is interpreted as cents (`2^(cents / 1200)`).
/// - A value containing `/` is interpreted as a positive integer ratio `num/den`.
/// - Otherwise it is interpreted as a positive integer ratio `num/1`.
fn parse_scl_pitch(line: &str) -> Result<f32, &'static str> {
    let token = line
        .split(|c: char| c.is_ascii_whitespace())
        .next()
        .unwrap_or("");
    if token.is_empty() {
        return Err("empty pitch entry in .scl");
    }

    if token.contains('.') {
        let cents: f32 = token.parse().map_err(|_| "invalid cents value in .scl")?;
        if !cents.is_finite() {
            return Err("non-finite cents value in .scl");
        }
        let ratio = 2.0_f32.powf(cents / 1200.0);
        if !ratio.is_finite() || ratio <= 0.0 {
            return Err("invalid cents ratio in .scl");
        }
        Ok(ratio)
    } else if let Some(slash) = token.find('/') {
        let num_str = &token[..slash];
        let den_str = &token[slash + 1..];
        let num: u64 = num_str.parse().map_err(|_| "invalid ratio numerator in .scl")?;
        let den: u64 = den_str.parse().map_err(|_| "invalid ratio denominator in .scl")?;
        if num == 0 || den == 0 {
            return Err("ratio numerator and denominator must be > 0 in .scl");
        }
        let ratio = (num as f64 / den as f64) as f32;
        if !ratio.is_finite() || ratio <= 0.0 {
            return Err("invalid ratio in .scl");
        }
        Ok(ratio)
    } else {
        let num: u64 = token.parse().map_err(|_| "invalid integer ratio in .scl")?;
        if num == 0 {
            return Err("integer ratio must be > 0 in .scl");
        }
        Ok(num as f32)
    }
}

impl TuningTable {
    /// Standard 12-TET tuning with A4 (MIDI 69) = 440.0 Hz.
    pub fn twelve_tet() -> Self {
        Self::twelve_tet_a4(440.0)
    }

    /// Standard 12-TET tuning with custom A4 reference frequency.
    pub fn twelve_tet_a4(a4_hz: f32) -> Self {
        let mut freqs = [0.0_f32; 128];
        let mut i = 0usize;
        while i < 128 {
            freqs[i] = a4_hz * 2.0_f32.powf((i as f32 - 69.0) / 12.0);
            i += 1;
        }
        Self { freqs }
    }

    /// Parse a Scala `.scl` microtuning definition into a 128-note frequency table
    /// with zero heap allocations.
    ///
    /// - `base_note`: MIDI note number anchored to `base_hz` (e.g., `69` for A4 or `60` for C4).
    /// - `base_hz`: Reference frequency in Hz for `base_note` (e.g., `440.0` or `261.6256`).
    pub fn from_scl(scl_text: &str, base_note: u8, base_hz: f32) -> Result<Self, &'static str> {
        if base_note > 127 {
            return Err("base_note must be in 0..=127");
        }
        if !base_hz.is_finite() || base_hz <= 0.0 {
            return Err("base_hz must be finite and > 0");
        }

        let mut lines = scl_text.lines();

        // 1. First non-comment line is the scale description (may be blank).
        let mut found_desc = false;
        for raw in lines.by_ref() {
            let trimmed = raw.trim_start();
            if trimmed.starts_with('!') {
                continue;
            }
            found_desc = true;
            break;
        }
        if !found_desc {
            return Err("missing description line in .scl");
        }

        // 2. Next non-comment line is the number of notes in the scale.
        let mut count_opt: Option<usize> = None;
        for raw in lines.by_ref() {
            let trimmed = raw.trim();
            if trimmed.starts_with('!') || trimmed.is_empty() {
                continue;
            }
            let count_token = trimmed
                .split(|c: char| c.is_ascii_whitespace())
                .next()
                .unwrap_or("");
            let n: usize = count_token
                .parse()
                .map_err(|_| "invalid note count in .scl")?;
            count_opt = Some(n);
            break;
        }

        let count = count_opt.ok_or("missing note count in .scl")?;
        if count == 0 || count > MAX_SCL_DEGREES {
            return Err("scale note count must be in 1..=128");
        }

        // 3. Parse `count` pitch entries into stack-allocated buffer (zero heap alloc).
        let mut ratios = [1.0_f32; MAX_SCL_DEGREES];
        let mut parsed = 0usize;
        for raw in lines {
            let trimmed = raw.trim();
            if trimmed.is_empty() || trimmed.starts_with('!') {
                continue;
            }
            ratios[parsed] = parse_scl_pitch(trimmed)?;
            parsed += 1;
            if parsed == count {
                break;
            }
        }

        if parsed < count {
            return Err("fewer pitch entries than declared count in .scl");
        }

        // The last pitch entry defines the period (typically 2/1 or 1200.0 cents).
        let period_ratio = ratios[count - 1];
        if !period_ratio.is_finite() || period_ratio <= 0.0 {
            return Err("invalid period ratio in .scl");
        }

        // 4. Populate all 128 MIDI notes by period wrapping around `base_note`.
        let mut freqs = [0.0_f32; 128];
        let count_i32 = count as i32;
        let base_i32 = base_note as i32;
        let mut m = 0usize;
        while m < 128 {
            let diff = m as i32 - base_i32;
            let periods = diff.div_euclid(count_i32);
            let degree = diff.rem_euclid(count_i32) as usize;
            let deg_ratio = if degree == 0 { 1.0 } else { ratios[degree - 1] };
            let hz = base_hz * pow_int(period_ratio, periods) * deg_ratio;
            freqs[m] = hz;
            m += 1;
        }

        Ok(Self { freqs })
    }

    /// Look up the frequency in Hz for a MIDI note (`0..=127`).
    #[inline]
    pub fn note_to_hz(&self, note: u8) -> f32 {
        self.freqs[(note.min(127)) as usize]
    }

    /// Continuous note-to-Hz lookup supporting fractional MIDI notes (e.g. portamento/glide).
    /// Interpolates geometrically (log-linearly in pitch) between adjacent table entries.
    #[inline]
    pub fn note_to_hz_f32(&self, note: f32) -> f32 {
        if note <= 0.0 {
            return self.freqs[0] * 2.0_f32.powf(note / 12.0);
        }
        if note >= 127.0 {
            return self.freqs[127] * 2.0_f32.powf((note - 127.0) / 12.0);
        }
        let idx = note as usize;
        let frac = note - idx as f32;
        if frac <= 1e-6 {
            return self.freqs[idx];
        }
        let f0 = self.freqs[idx];
        let f1 = self.freqs[idx + 1];
        if f0 > 0.0 && f1 > 0.0 {
            f0 * (f1 / f0).powf(frac)
        } else {
            f0 + frac * (f1 - f0)
        }
    }

    /// Read-only access to the underlying 128-note Hz table.
    #[inline]
    pub fn freqs(&self) -> &[f32; 128] {
        &self.freqs
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_is_twelve_tet_a4_440() {
        let t = TuningTable::default();
        assert!((t.note_to_hz(69) - 440.0).abs() < 1e-4);
        assert!((t.note_to_hz(57) - 220.0).abs() < 1e-4);
        assert!((t.note_to_hz(81) - 880.0).abs() < 1e-4);
        // Middle C (MIDI 60) ~ 261.62558 Hz
        assert!((t.note_to_hz(60) - 261.62558).abs() < 1e-3);
        // Fractional lookup matches midi_note_to_hz
        assert!((t.note_to_hz_f32(69.5) - crate::midi_note_to_hz(69.5)).abs() < 1e-3);
    }

    #[test]
    fn scl_twelve_tet_matches_default() {
        let scl = "\
! 12tet.scl
! Standard 12-tone equal temperament
12-TET
 12
!
 100.0
 200.0
 300.0
 400.0
 500.0
 600.0
 700.0
 800.0
 900.0
 1000.0
 1100.0
 2/1
";
        let t = TuningTable::from_scl(scl, 69, 440.0).expect("12-TET .scl should parse");
        let def = TuningTable::twelve_tet();
        for note in 0..128u8 {
            let a = t.note_to_hz(note);
            let b = def.note_to_hz(note);
            let rel_err = (a - b).abs() / b;
            assert!(
                rel_err < 1e-5,
                "note {note}: scl={a} vs 12-TET={b} (rel_err={rel_err})"
            );
        }
    }

    #[test]
    fn scl_five_limit_just_intonation() {
        let scl = "\
! ji_5limit.scl
5-limit Just Intonation (Ptolemy's Intense Diatonic)
 7
!
 9/8   ! major second
 5/4   ! major third
 4/3   ! perfect fourth
 3/2   ! perfect fifth
 5/3   ! major sixth
 15/8  ! major seventh
 2/1   ! octave
";
        let base_hz = 261.62558_f32;
        let t = TuningTable::from_scl(scl, 60, base_hz).expect("5-limit JI .scl should parse");

        let expected_ratios = [
            (60, 1.0_f32),
            (61, 9.0 / 8.0),
            (62, 5.0 / 4.0),
            (63, 4.0 / 3.0),
            (64, 3.0 / 2.0),
            (65, 5.0 / 3.0),
            (66, 15.0 / 8.0),
            (67, 2.0),         // +1 period (7 degrees above 60)
            (53, 0.5),         // -1 period (7 degrees below 60)
            (59, 0.5 * 15.0 / 8.0), // 1 degree below 60 = 15/16
            (74, 4.0),         // +2 periods
        ];

        for (note, ratio) in expected_ratios {
            let expected = base_hz * ratio;
            let actual = t.note_to_hz(note);
            let rel_err = (actual - expected).abs() / expected;
            assert!(
                rel_err < 1e-5,
                "JI note {note}: actual={actual} expected={expected} (rel_err={rel_err})"
            );
        }
    }

    #[test]
    fn scl_nineteen_tet() {
        // 19-TET: each step is 1200/19 = 63.1578947 cents
        let scl = "\
! 19tet.scl
19-tone equal temperament
 19
!
 63.15789
 126.31579
 189.47368
 252.63158
 315.78947
 378.94737
 442.10526
 505.26316
 568.42105
 631.57895
 694.73684
 757.89474
 821.05263
 884.21053
 947.36842
 1010.52632
 1073.68421
 1136.84211
 1200.0
";
        let t = TuningTable::from_scl(scl, 60, 261.62558).expect("19-TET .scl should parse");
        // 19 steps up = exact octave (2x)
        assert!((t.note_to_hz(79) / t.note_to_hz(60) - 2.0).abs() < 1e-5);
        // 19 steps down = exact octave down (0.5x)
        assert!((t.note_to_hz(41) / t.note_to_hz(60) - 0.5).abs() < 1e-5);
        // 11 steps up in 19-TET = 694.73684 cents (very close to pure 3/2 fifth ~701.955 cents)
        let fifth_ratio = t.note_to_hz(71) / t.note_to_hz(60);
        let expected_fifth = 2.0_f32.powf(11.0 / 19.0);
        assert!((fifth_ratio - expected_fifth).abs() < 1e-4);
        // Monotonically increasing across all 128 notes
        for n in 0..127u8 {
            assert!(t.note_to_hz(n + 1) > t.note_to_hz(n));
        }
    }

    #[test]
    fn scl_rejects_invalid_inputs() {
        assert!(TuningTable::from_scl("", 69, 440.0).is_err());
        assert!(TuningTable::from_scl("desc\n0\n", 69, 440.0).is_err());
        assert!(TuningTable::from_scl("desc\n2\n3/0\n2/1\n", 69, 440.0).is_err());
        assert!(TuningTable::from_scl("desc\n3\n100.0\n200.0\n", 69, 440.0).is_err());
        assert!(TuningTable::from_scl("desc\n1\n2/1\n", 128, 440.0).is_err());
        assert!(TuningTable::from_scl("desc\n1\n2/1\n", 69, 0.0).is_err());
    }
}
