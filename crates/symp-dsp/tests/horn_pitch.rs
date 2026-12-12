use symp_dsp::{BrassEngine, BrassProfile, SympEvent, SympEventKind};

fn steady_pitch_hz(note: u8) -> f64 {
    const SAMPLE_RATE: f32 = 48_000.0;
    let mut horn = BrassEngine::new(SAMPLE_RATE, BrassProfile::FrenchHorn);
    let events = [
        SympEvent {
            sample_offset: 0,
            kind: SympEventKind::ControlChange { cc: 11, value: 0.45 },
        },
        SympEvent {
            sample_offset: 0,
            kind: SympEventKind::NoteOn {
                note,
                velocity: 0.8,
            },
        },
    ];
    let mut left = [0.0_f32; 64];
    let mut right = [0.0_f32; 64];
    let mut tail = Vec::with_capacity(8192);
    for block in 0..750 {
        horn.process(if block == 0 { &events } else { &[] }, &mut left, &mut right);
        if block >= 622 {
            tail.extend_from_slice(&left);
        }
    }

    let expected = 440.0 * 2.0_f64.powf((note as f64 - 69.0) / 12.0);
    let min_lag = (SAMPLE_RATE as f64 / (expected * 1.2)) as usize;
    let max_lag = (SAMPLE_RATE as f64 / (expected * 0.8)) as usize;
    let mut best_lag = min_lag;
    let mut best_score = f64::NEG_INFINITY;
    for lag in min_lag..=max_lag {
        let score: f64 = tail[..tail.len() - lag]
            .iter()
            .zip(&tail[lag..])
            .map(|(&a, &b)| a as f64 * b as f64)
            .sum();
        if score > best_score {
            best_score = score;
            best_lag = lag;
        }
    }
    SAMPLE_RATE as f64 / best_lag as f64
}

#[test]
fn french_horn_low_register_tracks_midi_pitch() {
    for note in [53, 55, 57, 60] {
        let actual = steady_pitch_hz(note);
        let expected = 440.0 * 2.0_f64.powf((note as f64 - 69.0) / 12.0);
        let cents = 1200.0 * (actual / expected).log2();
        assert!(
            cents.abs() < 110.0,
            "note {note}: {actual:.1} Hz, {cents:+.1} cents"
        );
    }
}
