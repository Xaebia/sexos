//! Curated Factory Preset Bank (`FACTORY_PRESETS`) — 60 named presets (4 expressive
//! presets per family × 15 families) applying `instrument_idx`, `room_mix`, 5-domain
//! `Wear`, `velocity_curve`, and `temperament` with zero heap allocations on apply.

use crate::wear::{Wear, WEAR_DOMAINS};

/// One static curated factory preset for [`crate::Suite`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FactoryPreset {
    pub name: &'static str,
    pub family: &'static str,
    /// Index into [`crate::CATALOG`].
    pub instrument_idx: usize,
    /// Stage/room ambience amount (`0.0..=1.0`).
    pub room_mix: f64,
    /// Master wear amount (`0.0..=1.0`).
    pub wear_amount: f64,
    /// Five-domain wear trims `[Tuning, Exciter, Loss, Noise, Structure]` (`0.0..=2.0`).
    pub wear_trim: [f64; WEAR_DOMAINS],
    /// Deterministic per-instrument wear seed.
    pub wear_seed: u64,
    /// Velocity response exponent (`< 1.0` = sensitive/soft, `1.0` = linear, `> 1.0` = heavy).
    pub velocity_curve: f64,
    /// Index into `Suite`'s `TEMPERAMENTS` table (`0` = 12-TET).
    pub temperament: usize,
}

impl FactoryPreset {
    #[inline]
    pub const fn wear(&self) -> Wear {
        Wear {
            amount: self.wear_amount,
            seed: self.wear_seed,
            trim: self.wear_trim,
        }
    }
}

const fn p(
    name: &'static str,
    family: &'static str,
    instrument_idx: usize,
    room_mix: f64,
    wear_amount: f64,
    wear_trim: [f64; WEAR_DOMAINS],
    wear_seed: u64,
    velocity_curve: f64,
    temperament: usize,
) -> FactoryPreset {
    FactoryPreset {
        name,
        family,
        instrument_idx,
        room_mix,
        wear_amount,
        wear_trim,
        wear_seed,
        velocity_curve,
        temperament,
    }
}

/// 60 curated named presets: 4 expressive archetypes per family × 15 families.
pub static FACTORY_PRESETS: &[FactoryPreset] = &[
    // 1. strings (0..8)
    p("Solo Violin — Close Studio", "strings", 0, 0.14, 0.0, [1.0; 5], 101, 1.0, 0),
    p("Solo Cello — Concert Hall", "strings", 2, 0.68, 0.0, [1.0; 5], 102, 0.92, 0),
    p("Antique Cremona — Vintage Aged", "strings", 0, 0.42, 0.48, [0.9, 1.2, 0.8, 1.3, 1.1], 103, 1.08, 1),
    p("Viola Section — Intimate Chamber", "strings", 5, 0.36, 0.12, [0.7, 0.8, 0.6, 0.7, 0.5], 104, 0.95, 2),

    // 2. brass (8..23)
    p("Bb Trumpet — Close Studio", "brass", 8, 0.12, 0.0, [1.0; 5], 201, 1.0, 0),
    p("French Horn F — Concert Hall", "brass", 18, 0.72, 0.0, [1.0; 5], 202, 0.90, 0),
    p("Jazz Flugelhorn — Vintage Aged", "brass", 11, 0.32, 0.42, [0.8, 1.2, 1.1, 1.3, 0.9], 203, 0.88, 0),
    p("Tenor Trombone — Intimate Chamber", "brass", 14, 0.35, 0.10, [0.6, 0.8, 0.7, 0.8, 0.6], 204, 1.05, 0),

    // 3. reeds (23..34)
    p("Bb Clarinet — Close Studio", "reeds", 23, 0.15, 0.0, [1.0; 5], 301, 1.0, 0),
    p("Concert Oboe — Concert Hall", "reeds", 30, 0.64, 0.0, [1.0; 5], 302, 0.95, 0),
    p("Smoky Tenor Sax — Vintage Aged", "reeds", 28, 0.28, 0.50, [0.7, 1.3, 1.2, 1.4, 0.8], 303, 0.85, 0),
    p("Bassoon — Intimate Chamber", "reeds", 32, 0.34, 0.15, [0.6, 0.9, 0.8, 0.9, 0.6], 304, 1.02, 1),

    // 4. flutes (34..39)
    p("Concert Flute — Close Studio", "flutes", 34, 0.16, 0.0, [1.0; 5], 401, 1.0, 0),
    p("Alto Flute — Concert Hall", "flutes", 36, 0.70, 0.0, [1.0; 5], 402, 0.90, 0),
    p("Silver Flute — Vintage Aged", "flutes", 34, 0.30, 0.38, [0.8, 1.1, 1.0, 1.3, 0.7], 403, 0.95, 2),
    p("Bass Flute — Intimate Chamber", "flutes", 37, 0.38, 0.12, [0.7, 0.8, 0.7, 1.0, 0.6], 404, 0.92, 0),

    // 5. basses (39..46)
    p("P-Bass — Close Studio", "basses", 39, 0.08, 0.0, [1.0; 5], 501, 1.0, 0),
    p("Upright Bass — Concert Hall", "basses", 43, 0.56, 0.0, [1.0; 5], 502, 0.95, 0),
    p("Flatwound J-Bass — Vintage Aged", "basses", 40, 0.18, 0.46, [0.7, 1.1, 1.3, 1.2, 0.9], 503, 1.10, 0),
    p("Fretless Bass — Intimate Chamber", "basses", 42, 0.28, 0.14, [0.6, 0.8, 0.9, 0.7, 0.6], 504, 0.90, 0),

    // 6. plucked (46..50)
    p("Classical Guitar — Close Studio", "plucked", 48, 0.14, 0.0, [1.0; 5], 601, 1.0, 0),
    p("Concert Harp — Concert Hall", "plucked", 46, 0.72, 0.0, [1.0; 5], 602, 0.92, 0),
    p("Aged Nylon Guitar — Vintage Aged", "plucked", 48, 0.30, 0.45, [1.0, 1.1, 1.3, 1.1, 1.0], 603, 1.06, 1),
    p("Celtic Harp — Intimate Chamber", "plucked", 47, 0.40, 0.15, [0.8, 0.8, 0.9, 0.7, 0.7], 604, 0.94, 2),

    // 7. pianos (50..56 + 99)
    p("Concert Grand — Close Studio", "pianos", 50, 0.18, 0.0, [1.0; 5], 701, 1.0, 0),
    p("Concert Grand — Concert Hall", "pianos", 50, 0.70, 0.0, [1.0; 5], 702, 0.94, 0),
    p("Honky-Tonk Saloon — Vintage Aged", "pianos", 52, 0.32, 0.58, [1.4, 1.2, 1.1, 1.3, 1.0], 703, 1.12, 0),
    p("Felt Upright — Intimate Chamber", "pianos", 51, 0.34, 0.18, [0.8, 1.0, 0.9, 1.1, 0.7], 704, 0.88, 1),

    // 8. drums (56..61)
    p("Studio Maple Kit — Close Studio", "drums", 56, 0.12, 0.0, [1.0; 5], 801, 1.0, 0),
    p("Rock Birch Kit — Concert Hall", "drums", 57, 0.62, 0.0, [1.0; 5], 802, 0.90, 0),
    p("Dusty Jazz Bop — Vintage Aged", "drums", 59, 0.28, 0.52, [1.1, 1.2, 1.1, 1.4, 1.2], 803, 0.95, 0),
    p("Jazz Bop Kit — Intimate Chamber", "drums", 59, 0.30, 0.16, [0.7, 0.8, 0.8, 1.0, 0.7], 804, 1.05, 0),

    // 9. freereeds (61..65)
    p("Concert Accordion — Close Studio", "freereeds", 61, 0.16, 0.0, [1.0; 5], 901, 1.0, 0),
    p("Pump Reed Organ — Concert Hall", "freereeds", 64, 0.66, 0.0, [1.0; 5], 902, 0.96, 1),
    p("Tango Bandoneon — Vintage Aged", "freereeds", 62, 0.30, 0.46, [1.1, 1.1, 1.0, 1.3, 0.9], 903, 1.04, 0),
    p("Chromatic Harmonica — Intimate Chamber", "freereeds", 63, 0.28, 0.14, [0.8, 0.9, 0.8, 1.0, 0.6], 904, 0.92, 0),

    // 10. organs (65..67)
    p("Tonewheel Organ — Close Studio", "organs", 65, 0.14, 0.0, [1.0; 5], 1001, 1.0, 0),
    p("Cathedral Pipe Organ — Concert Hall", "organs", 66, 0.82, 0.0, [1.0; 5], 1002, 1.0, 1),
    p("Roadworn B3 — Vintage Aged", "organs", 65, 0.26, 0.54, [0.8, 1.3, 1.1, 1.5, 1.1], 1003, 1.0, 0),
    p("Chamber Pipe Organ — Intimate Chamber", "organs", 66, 0.44, 0.18, [0.9, 0.9, 0.8, 1.0, 0.8], 1004, 1.0, 2),

    // 11. mallets (67..74)
    p("Rosewood Marimba — Close Studio", "mallets", 67, 0.16, 0.0, [1.0; 5], 1101, 1.0, 0),
    p("Concert Celesta — Concert Hall", "mallets", 69, 0.68, 0.0, [1.0; 5], 1102, 0.92, 0),
    p("Club Vibraphone — Vintage Aged", "mallets", 68, 0.32, 0.44, [0.9, 1.1, 1.1, 1.3, 1.0], 1103, 0.96, 0),
    p("Steelpan — Intimate Chamber", "mallets", 71, 0.34, 0.14, [0.8, 0.9, 0.8, 0.9, 0.8], 1104, 1.04, 0),

    // 12. didgeridoo (74..77)
    p("Yidaki Didgeridoo — Close Studio", "didgeridoo", 74, 0.12, 0.0, [1.0; 5], 1201, 1.0, 0),
    p("Mago Flared — Concert Hall", "didgeridoo", 75, 0.64, 0.0, [1.0; 5], 1202, 0.95, 0),
    p("Termite Eucalyptus — Vintage Aged", "didgeridoo", 74, 0.28, 0.48, [1.0, 1.2, 1.1, 1.3, 1.2], 1203, 1.05, 0),
    p("Acid Didgeridoo — Intimate Chamber", "didgeridoo", 76, 0.36, 0.16, [0.7, 0.9, 0.8, 1.0, 0.8], 1204, 0.90, 0),

    // 13. world_plucked (77..85)
    p("Steel-String Guitar — Close Studio", "world_plucked", 77, 0.14, 0.0, [1.0; 5], 1301, 1.0, 0),
    p("Chinese Guzheng — Concert Hall", "world_plucked", 83, 0.66, 0.0, [1.0; 5], 1302, 0.92, 0),
    p("Bluegrass Banjo — Vintage Aged", "world_plucked", 79, 0.24, 0.42, [1.0, 1.1, 1.1, 1.2, 1.0], 1303, 1.08, 0),
    p("Concert Sitar — Intimate Chamber", "world_plucked", 81, 0.38, 0.16, [0.9, 1.0, 0.8, 0.9, 0.8], 1304, 0.94, 3),

    // 14. world_winds (85..91)
    p("Japanese Shakuhachi — Close Studio", "world_winds", 86, 0.18, 0.0, [1.0; 5], 1401, 1.0, 0),
    p("Chinese Erhu — Concert Hall", "world_winds", 88, 0.64, 0.0, [1.0; 5], 1402, 0.94, 0),
    p("Highland Bagpipes — Vintage Aged", "world_winds", 85, 0.48, 0.40, [1.1, 1.1, 1.0, 1.2, 0.9], 1403, 1.0, 0),
    p("Andean Pan Flute — Intimate Chamber", "world_winds", 87, 0.38, 0.15, [0.8, 0.9, 0.8, 1.1, 0.7], 1404, 0.92, 0),

    // 15. historic_keys (91..99)
    p("Funk Clavinet D6 — Close Studio", "historic_keys", 93, 0.10, 0.0, [1.0; 5], 1501, 1.0, 0),
    p("French Harpsichord — Concert Hall", "historic_keys", 92, 0.64, 0.0, [1.0; 5], 1502, 1.0, 1),
    p("Road Pianet T — Vintage Aged", "historic_keys", 91, 0.24, 0.48, [1.0, 1.2, 1.2, 1.3, 1.0], 1503, 1.08, 0),
    p("Handpan — Intimate Chamber", "historic_keys", 98, 0.42, 0.12, [0.7, 0.8, 0.8, 0.8, 0.7], 1504, 0.92, 0),
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::suite::{Suite, CATALOG};

    #[test]
    fn all_60_factory_presets_apply_and_render_finite_audible_stereo() {
        assert_eq!(FACTORY_PRESETS.len(), 60, "expected 60 factory presets");

        let mut suite = Suite::new("solo_violin", 48_000.0, 2026).expect("suite");
        let mut l = vec![0.0_f32; 4800];
        let mut r = vec![0.0_f32; 4800];

        for (idx, preset) in FACTORY_PRESETS.iter().enumerate() {
            assert!(
                preset.instrument_idx < CATALOG.len(),
                "preset {idx} ({}) has out-of-range instrument_idx",
                preset.name
            );
            assert!(
                suite.apply_factory_preset(idx),
                "apply_factory_preset({idx}) returned false"
            );
            let def = suite.def();
            assert_eq!(def.family, preset.family, "family mismatch on preset {}", preset.name);

            // Pick a safe playable MIDI note inside the instrument's catalog range
            let note = if def.family == "drums" {
                38 // snare
            } else {
                ((def.range.0 as u16 + def.range.1 as u16) / 2) as u8
            };
            suite.midi(&[0xB0, 11, 108]); // expression for sustained winds/strings
            suite.midi(&[0x90, note, 105]);
            l.fill(0.0);
            r.fill(0.0);
            suite.render(&mut l, &mut r);

            let peak = l
                .iter()
                .chain(&r)
                .map(|&s| {
                    assert!(s.is_finite(), "preset {idx} ({}) produced NaN/Inf", preset.name);
                    s.abs()
                })
                .fold(0.0_f32, f32::max);
            assert!(
                peak > 1e-4 && peak <= 2.0,
                "preset {idx} ({}) rendered silent or out-of-bounds audio: peak={peak}",
                preset.name
            );
            suite.midi(&[0x80, note, 64]);
        }

        assert!(!suite.apply_factory_preset(FACTORY_PRESETS.len()));
    }
}
