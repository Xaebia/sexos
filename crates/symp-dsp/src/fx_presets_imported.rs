//! Auto-generated open-source FX & Guitar Rig preset banks for Project SYMP.
//!
//! Generated deterministically from MIT-licensed studio FX parameter tables
//! and open-source guitar rig JSON patches. Zero external dependencies, zero
//! heap allocations, finite clamped parameter values, and 100% trademark-free
//! names and descriptions.

/// Compact zero-allocation imported preset descriptor applying sparse
/// `(param_id, value)` overrides to any SYMP effect or instrument.
#[derive(Debug, Clone, Copy)]
pub struct ImportedFxPreset {
    pub name: &'static str,
    pub category: &'static str,
    pub overrides: &'static [(u32, f32)],
}

impl ImportedFxPreset {
    /// Apply all parameter overrides to any `SympEffect` engine.
    #[inline]
    pub fn apply<E: symp_model::SympEffect>(&self, fx: &mut E) {
        for &(id, val) in self.overrides {
            fx.set_param(id, val);
        }
    }

    /// Apply all parameter overrides to any `SympInstrument` engine.
    #[inline]
    pub fn apply_to_instrument<I: symp_model::SympInstrument>(&self, inst: &mut I) {
        for &(id, val) in self.overrides {
            inst.set_param(id, val);
        }
    }

    /// Apply all parameter overrides directly to `SympGuitarEngine`.
    #[inline]
    pub fn apply_to_guitar(&self, g: &mut crate::keys_strings::SympGuitarEngine) {
        use symp_model::SympInstrument;
        for &(id, val) in self.overrides {
            g.set_param(id, val);
        }
    }
}


/// Imported reverb, spatial, ambient wash, and drone presets for `SympGateVerb` (37 presets).
pub const IMPORTED_GATEVERB_PRESETS: &[ImportedFxPreset] = &[
    ImportedFxPreset {
        name: "Hall Reverb Default",
        category: "Reverb",
        overrides: &[(0, 2.0), (1, 0.5), (2, 0.65), (3, 20.0), (4, 0.4), (5, 90.0), (6, -60.0), (7, 220.0), (8, 60.0), (10, 0.25), (11, 0.7), (12, 1.1), (13, 0.18), (14, 0.3), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "Vocal Plate",
        category: "Reverb",
        overrides: &[(0, 2.0), (1, 0.4), (2, 0.65), (3, 25.0), (4, 0.3), (5, 160.0), (6, -60.0), (7, 220.0), (8, 60.0), (10, 0.3), (11, 0.77), (12, 1.1), (13, 0.18), (14, 0.22), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "Drum Room",
        category: "Reverb",
        overrides: &[(0, 0.0), (1, 0.3333), (2, 0.5), (3, 8.0), (4, 0.45), (5, 90.0), (6, -42.0), (7, 180.0), (8, 28.0), (10, 0.1), (11, 0.49), (12, 0.935), (13, 0.18), (14, 0.18), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "Ambient Hall",
        category: "Reverb",
        overrides: &[(0, 2.0), (1, 0.8667), (2, 0.9), (3, 45.0), (4, 0.4), (5, 90.0), (6, -60.0), (7, 220.0), (8, 60.0), (10, 0.65), (11, 1.26), (12, 1.1), (13, 0.18), (14, 0.5), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "Bass Plate",
        category: "Reverb",
        overrides: &[(0, 2.0), (1, 0.4667), (2, 0.6), (3, 10.0), (4, 0.8), (5, 160.0), (6, -60.0), (7, 220.0), (8, 60.0), (10, 0.2), (11, 0.63), (12, 0.77), (13, 0.18), (14, 0.18), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "Cathedral",
        category: "Reverb",
        overrides: &[(0, 2.0), (1, 1.0), (2, 0.92), (3, 80.0), (4, 0.55), (5, 90.0), (6, -60.0), (7, 220.0), (8, 60.0), (10, 0.5), (11, 1.05), (12, 1.1), (13, 0.18), (14, 0.45), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "Slap Echo",
        category: "Reverb",
        overrides: &[(0, 0.0), (1, 0.2), (2, 0.4), (3, 110.0), (4, 0.4), (5, 90.0), (6, -42.0), (7, 180.0), (8, 28.0), (10, 0.05), (11, 0.42), (12, 0.99), (13, 0.18), (14, 0.35), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "EDM Ducked",
        category: "Reverb",
        overrides: &[(0, 0.0), (1, 0.6667), (2, 0.78), (3, 20.0), (4, 0.35), (5, 90.0), (6, -32.4), (7, 220.0), (8, 45.0), (10, 0.4), (11, 0.91), (12, 1.1), (13, 0.18), (14, 0.4), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "Vocal Send Ducked",
        category: "Reverb",
        overrides: &[(0, 0.0), (1, 0.6667), (2, 0.8), (3, 30.0), (4, 0.45), (5, 160.0), (6, -25.2), (7, 250.0), (8, 45.0), (10, 0.45), (11, 0.98), (12, 1.1), (13, 0.18), (14, 1.0), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "Post-Punk Atmosphere",
        category: "Reverb",
        overrides: &[(0, 2.0), (1, 0.8667), (2, 0.87), (3, 30.0), (4, 0.55), (5, 90.0), (6, -60.0), (7, 220.0), (8, 60.0), (10, 0.45), (11, 0.98), (12, 1.1), (13, 0.18), (14, 0.42), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "Dream-Pop Shimmer",
        category: "Reverb",
        overrides: &[(0, 2.0), (1, 0.9667), (2, 0.93), (3, 18.0), (4, 0.22), (5, 90.0), (6, -60.0), (7, 220.0), (8, 60.0), (10, 0.85), (11, 1.54), (12, 1.1), (13, 0.18), (14, 0.55), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "Cinematic Synth Hall",
        category: "Reverb",
        overrides: &[(0, 2.0), (1, 1.0), (2, 0.95), (3, 80.0), (4, 0.4), (5, 90.0), (6, -60.0), (7, 220.0), (8, 60.0), (10, 0.55), (11, 1.12), (12, 1.1), (13, 0.18), (14, 0.55), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "Analog Tape Room",
        category: "Reverb",
        overrides: &[(0, 2.0), (1, 0.3667), (2, 0.55), (3, 12.0), (4, 0.75), (5, 90.0), (6, -60.0), (7, 220.0), (8, 60.0), (10, 0.4), (11, 0.91), (12, 0.935), (13, 0.42), (14, 0.35), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "Init Front Field",
        category: "Spatial",
        overrides: &[(0, 2.0), (1, 0.525), (2, 0.6215), (3, 21.75), (4, 0.35), (5, 80.0), (10, 0.246), (11, 0.55), (12, 1.05), (13, 0.12), (14, 0.447), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "Front left",
        category: "Spatial",
        overrides: &[(0, 2.0), (1, 0.525), (2, 0.6215), (3, 21.75), (4, 0.35), (5, 80.0), (10, 0.246), (11, 0.55), (12, 1.2), (13, 0.12), (14, 0.447), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "Front right",
        category: "Spatial",
        overrides: &[(0, 2.0), (1, 0.525), (2, 0.6215), (3, 21.75), (4, 0.35), (5, 80.0), (10, 0.246), (11, 0.55), (12, 1.2), (13, 0.12), (14, 0.447), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "Behind",
        category: "Spatial",
        overrides: &[(0, 2.0), (1, 0.525), (2, 0.5165), (3, 45.75), (4, 0.7), (5, 80.0), (10, 0.176), (11, 0.55), (12, 1.05), (13, 0.12), (14, 0.367), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "Far corner",
        category: "Spatial",
        overrides: &[(0, 2.0), (1, 0.75), (2, 0.689), (3, 58.8), (4, 0.595), (5, 80.0), (10, 0.246), (11, 0.55), (12, 1.275), (13, 0.12), (14, 0.528), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "Overhead Dome",
        category: "Spatial",
        overrides: &[(0, 2.0), (1, 0.675), (2, 0.5585), (3, 21.75), (4, 0.35), (5, 80.0), (10, 0.204), (11, 0.55), (12, 1.05), (13, 0.12), (14, 0.399), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "Room wash",
        category: "Spatial",
        overrides: &[(0, 2.0), (1, 0.6), (2, 0.875), (3, 28.5), (4, 0.35), (5, 80.0), (10, 0.4), (11, 0.55), (12, 1.45), (13, 0.12), (14, 0.65), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "Sub Focus",
        category: "Spatial",
        overrides: &[(0, 2.0), (1, 0.525), (2, 0.6215), (3, 21.75), (4, 0.35), (5, 25.0), (10, 0.246), (11, 0.55), (12, 0.65), (13, 0.12), (14, 0.447), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "Stereo Monitor Field",
        category: "Spatial",
        overrides: &[(0, 2.0), (1, 0.525), (2, 0.6215), (3, 21.75), (4, 0.35), (5, 80.0), (10, 0.246), (11, 0.55), (12, 1.05), (13, 0.12), (14, 0.447), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "Massive Wash Default",
        category: "Ambient Wash",
        overrides: &[(0, 2.0), (1, 0.92), (2, 0.94), (3, 48.0), (4, 0.45), (5, 100.0), (6, -60.0), (7, 260.0), (8, 38.0), (9, 380.0), (10, 0.45), (11, 0.42), (12, 1.1875), (13, 0.18), (14, 0.48), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "Cinematic Pad",
        category: "Ambient Wash",
        overrides: &[(0, 2.0), (1, 0.92), (2, 0.94), (3, 46.25), (4, 0.3375), (5, 130.0), (6, -60.0), (7, 260.0), (8, 38.0), (9, 380.0), (10, 0.5375), (11, 0.42), (12, 1.25), (13, 0.18), (14, 0.55), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "Dark Cave",
        category: "Ambient Wash",
        overrides: &[(0, 2.0), (1, 0.92), (2, 0.94), (3, 47.5), (4, 0.675), (5, 100.0), (6, -60.0), (7, 260.0), (8, 38.0), (9, 380.0), (10, 0.45), (11, 0.42), (12, 1.0625), (13, 0.45), (14, 0.5), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "Vocal Wash",
        category: "Ambient Wash",
        overrides: &[(0, 2.0), (1, 0.92), (2, 0.94), (3, 52.0), (4, 0.405), (5, 112.0), (6, -60.0), (7, 260.0), (8, 38.0), (9, 380.0), (10, 0.485), (11, 0.42), (12, 0.875), (13, 0.0), (14, 0.32), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "Synth Shimmer",
        category: "Ambient Wash",
        overrides: &[(0, 2.0), (1, 0.92), (2, 0.94), (3, 48.75), (4, 0.18), (5, 172.0), (6, -60.0), (7, 260.0), (8, 38.0), (9, 380.0), (10, 0.66), (11, 0.42), (12, 1.25), (13, 0.27), (14, 0.45), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "EDM Ducked",
        category: "Ambient Wash",
        overrides: &[(0, 0.0), (1, 0.92), (2, 0.94), (3, 47.5), (4, 0.36), (5, 124.0), (6, -29.0), (7, 250.0), (8, 38.0), (9, 380.0), (10, 0.52), (11, 0.42), (12, 1.25), (13, 0.09), (14, 0.5), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "Drone Bed",
        category: "Ambient Wash",
        overrides: &[(0, 1.0), (1, 0.92), (2, 0.94), (3, 42.5), (4, 0.54), (5, 100.0), (6, -60.0), (7, 260.0), (8, 38.0), (9, 380.0), (10, 0.45), (11, 0.42), (12, 1.25), (13, 0.0), (14, 0.7), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "Vocal Send Ducked",
        category: "Ambient Wash",
        overrides: &[(0, 0.0), (1, 0.92), (2, 0.94), (3, 35.0), (4, 0.405), (5, 112.0), (6, -24.6), (7, 300.0), (8, 38.0), (9, 380.0), (10, 0.485), (11, 0.42), (12, 1.25), (13, 0.09), (14, 1.0), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "Ambient Bed Default",
        category: "Ambient Drone",
        overrides: &[(0, 2.0), (1, 0.88), (2, 0.92), (3, 42.0), (4, 0.6889), (5, 120.0), (9, 340.0), (10, 0.4), (11, 0.44), (12, 1.1), (13, 0.2), (14, 0.62), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "Cinematic Bed",
        category: "Ambient Drone",
        overrides: &[(0, 2.0), (1, 0.88), (2, 0.92), (3, 42.0), (4, 0.6), (5, 120.0), (9, 340.0), (10, 0.5), (11, 0.505), (12, 1.16), (13, 0.25), (14, 0.62), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "Dark Drone",
        category: "Ambient Drone",
        overrides: &[(0, 1.0), (1, 0.88), (2, 0.92), (3, 42.0), (4, 0.9111), (5, 120.0), (9, 340.0), (10, 0.2), (11, 0.31), (12, 0.95), (13, 0.1), (14, 0.62), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "Ethereal",
        category: "Ambient Drone",
        overrides: &[(0, 2.0), (1, 0.88), (2, 0.92), (3, 42.0), (4, 0.0889), (5, 120.0), (9, 340.0), (10, 0.9), (11, 0.765), (12, 1.34), (13, 0.2), (14, 0.62), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "Warm Sub",
        category: "Ambient Drone",
        overrides: &[(0, 1.0), (1, 0.88), (2, 0.92), (3, 42.0), (4, 0.92), (5, 65.0), (9, 340.0), (10, 0.15), (11, 0.2775), (12, 0.92), (13, 0.4), (14, 0.62), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "Sus Magic",
        category: "Ambient Drone",
        overrides: &[(0, 2.0), (1, 0.88), (2, 0.92), (3, 42.0), (4, 0.4667), (5, 120.0), (9, 340.0), (10, 0.6), (11, 0.57), (12, 1.1), (13, 0.2), (14, 0.62), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "Solo Drone",
        category: "Ambient Drone",
        overrides: &[(0, 1.0), (1, 0.88), (2, 0.92), (3, 42.0), (4, 0.6889), (5, 120.0), (9, 340.0), (10, 0.3), (11, 0.375), (12, 0.98), (13, 0.3), (14, 0.62), (15, 1.0)],
    },
];

/// Imported chorus, doubler, and modulated delay presets for `SympSwirl` (28 presets).
pub const IMPORTED_SWIRL_PRESETS: &[ImportedFxPreset] = &[
    ImportedFxPreset {
        name: "Chorus Init",
        category: "Chorus",
        overrides: &[(0, 3.0), (1, 0.55), (2, 0.55), (3, 12.0), (4, 0.15), (9, 4.0), (11, 144.0), (12, 0.38), (14, 80.0), (15, 0.45), (16, 0.12), (17, 0.0)],
    },
    ImportedFxPreset {
        name: "Post-Punk Atmosphere",
        category: "Chorus",
        overrides: &[(0, 3.0), (1, 0.45), (2, 0.72), (3, 14.0), (4, 0.0), (9, 6.0), (11, 180.0), (12, 0.38), (14, 80.0), (15, 0.55), (16, 0.12), (17, 0.0)],
    },
    ImportedFxPreset {
        name: "Dream-Pop Shimmer",
        category: "Chorus",
        overrides: &[(0, 3.0), (1, 2.8), (2, 0.85), (3, 10.0), (4, 0.55), (9, 6.0), (11, 180.0), (12, 0.38), (14, 80.0), (15, 0.6), (16, 0.12), (17, 0.0)],
    },
    ImportedFxPreset {
        name: "Lo-Fi Tape Chorus",
        category: "Chorus",
        overrides: &[(0, 3.0), (1, 0.18), (2, 0.95), (3, 20.0), (4, 0.25), (9, 4.0), (11, 126.0), (12, 0.65), (14, 80.0), (15, 0.45), (16, 0.25), (17, 0.0)],
    },
    ImportedFxPreset {
        name: "Cinematic Poly Chorus",
        category: "Chorus",
        overrides: &[(0, 3.0), (1, 0.35), (2, 0.9), (3, 20.0), (4, 0.18), (9, 6.0), (11, 180.0), (12, 0.38), (14, 80.0), (15, 0.65), (16, 0.12), (17, 0.0)],
    },
    ImportedFxPreset {
        name: "Shoegaze Tremolo Chorus",
        category: "Chorus",
        overrides: &[(0, 3.0), (1, 4.5), (2, 0.95), (3, 8.0), (4, 0.35), (9, 6.0), (11, 180.0), (12, 0.38), (14, 80.0), (15, 0.7), (16, 0.12), (17, 0.0)],
    },
    ImportedFxPreset {
        name: "80s Synth Lead",
        category: "Chorus",
        overrides: &[(0, 3.0), (1, 1.2), (2, 0.6), (3, 12.0), (4, 0.0), (9, 4.0), (11, 144.0), (12, 0.38), (14, 80.0), (15, 0.4), (16, 0.12), (17, 0.0)],
    },
    ImportedFxPreset {
        name: "Subtle Bus Glue",
        category: "Chorus",
        overrides: &[(0, 3.0), (1, 0.6), (2, 0.25), (3, 9.0), (4, 0.0), (9, 6.0), (11, 180.0), (12, 0.38), (14, 80.0), (15, 0.25), (16, 0.12), (17, 0.0)],
    },
    ImportedFxPreset {
        name: "Double Track",
        category: "Doubler",
        overrides: &[(0, 3.0), (1, 0.56), (2, 0.3636), (3, 8.4), (4, 0.12), (6, 0.0), (9, 4.0), (11, 120.0), (12, 0.32), (14, 120.0), (15, 0.5), (16, 0.1), (17, 0.0)],
    },
    ImportedFxPreset {
        name: "Tight Single",
        category: "Doubler",
        overrides: &[(0, 3.0), (1, 0.42), (2, 0.2273), (3, 6.3), (4, 0.12), (6, 0.0), (9, 4.0), (11, 0.0), (12, 0.32), (14, 120.0), (15, 0.44), (16, 0.1), (17, 0.0)],
    },
    ImportedFxPreset {
        name: "Gang Vocal",
        category: "Doubler",
        overrides: &[(0, 3.0), (1, 0.84), (2, 0.7273), (3, 19.25), (4, 0.12), (6, 0.0), (9, 6.0), (11, 160.0), (12, 0.32), (14, 120.0), (15, 0.62), (16, 0.1), (17, 0.0)],
    },
    ImportedFxPreset {
        name: "Other Singer",
        category: "Doubler",
        overrides: &[(0, 3.0), (1, 0.42), (2, 0.4545), (3, 12.25), (4, 0.12), (6, 0.0), (9, 4.0), (11, 96.0), (12, 0.32), (14, 120.0), (15, 0.44), (16, 0.1), (17, 0.0)],
    },
    ImportedFxPreset {
        name: "Tuned Stack",
        category: "Doubler",
        overrides: &[(0, 3.0), (1, 0.56), (2, 0.3636), (3, 8.75), (4, 0.12), (6, 0.0), (9, 4.0), (11, 120.0), (12, 0.32), (14, 120.0), (15, 0.5), (16, 0.1), (17, 0.0)],
    },
    ImportedFxPreset {
        name: "Tuned Lead",
        category: "Doubler",
        overrides: &[(0, 0.0), (1, 0.56), (2, 0.3636), (3, 8.4), (4, 0.12), (6, 0.22), (9, 4.0), (11, 120.0), (12, 0.32), (14, 120.0), (15, 0.5), (16, 0.1), (17, 0.0)],
    },
    ImportedFxPreset {
        name: "Doubles Only",
        category: "Doubler",
        overrides: &[(0, 3.0), (1, 0.56), (2, 0.3636), (3, 8.4), (4, 0.12), (6, 0.0), (9, 4.0), (11, 120.0), (12, 0.32), (14, 120.0), (15, 1.0), (16, 0.1), (17, 0.0)],
    },
    ImportedFxPreset {
        name: "Chorus Swell",
        category: "Doubler",
        overrides: &[(0, 3.0), (1, 0.7), (2, 0.3636), (3, 8.4), (4, 0.12), (6, 0.0), (9, 6.0), (11, 120.0), (12, 0.32), (14, 120.0), (15, 0.56), (16, 0.1), (17, 0.0)],
    },
    ImportedFxPreset {
        name: "Mod Delay Default",
        category: "Mod Delay",
        overrides: &[(0, 3.0), (1, 1.2), (2, 0.3638), (3, 7.625), (4, 0.4), (6, 0.15), (11, 108.0), (12, 0.6), (14, 144.0), (15, 0.38), (16, 0.125), (17, 0.0)],
    },
    ImportedFxPreset {
        name: "Vocal Slap",
        category: "Mod Delay",
        overrides: &[(0, 0.0), (1, 3.3333), (2, 0.3856), (3, 4.025), (4, 0.18), (6, 0.45), (11, 0.0), (12, 0.75), (14, 105.0), (15, 0.25), (16, 0.1875), (17, 0.0)],
    },
    ImportedFxPreset {
        name: "Dotted 8th",
        category: "Mod Delay",
        overrides: &[(0, 3.0), (1, 0.8), (2, 0.3725), (3, 10.4375), (4, 0.42), (6, 0.15), (11, 45.0), (12, 0.65), (14, 131.0), (15, 0.32), (16, 0.15), (17, 0.0)],
    },
    ImportedFxPreset {
        name: "Dub Echo",
        category: "Mod Delay",
        overrides: &[(0, 1.0), (1, 0.6), (2, 0.495), (3, 13.25), (4, 0.72), (6, 0.15), (11, 0.0), (12, 0.92), (14, 60.8), (15, 0.45), (16, 0.5), (17, 0.0)],
    },
    ImportedFxPreset {
        name: "Tape Wash",
        category: "Mod Delay",
        overrides: &[(0, 1.0), (1, 0.375), (2, 0.5825), (3, 20.0), (4, 0.85), (6, 0.15), (11, 81.0), (12, 0.95), (14, 53.0), (15, 0.4), (16, 0.75), (17, 0.0)],
    },
    ImportedFxPreset {
        name: "Haas Width",
        category: "Mod Delay",
        overrides: &[(0, 0.0), (1, 4.5), (2, 0.32), (3, 2.5625), (4, 0.0), (6, 0.45), (11, 108.0), (12, 0.1), (14, 274.0), (15, 0.5), (16, 0.0), (17, 0.0)],
    },
    ImportedFxPreset {
        name: "Ping Bright",
        category: "Mod Delay",
        overrides: &[(0, 3.0), (1, 0.9009), (2, 0.3419), (3, 9.4925), (4, 0.55), (6, 0.15), (11, 108.0), (12, 0.3), (14, 222.0), (15, 0.38), (16, 0.0625), (17, 0.0)],
    },
    ImportedFxPreset {
        name: "Vocal Send Ducked",
        category: "Mod Delay",
        overrides: &[(0, 3.0), (1, 0.75), (2, 0.3638), (3, 11.0), (4, 0.55), (6, 0.15), (11, 54.0), (12, 0.65), (14, 131.0), (15, 1.0), (16, 0.125), (17, 0.0)],
    },
    ImportedFxPreset {
        name: "Post-Punk Slap",
        category: "Mod Delay",
        overrides: &[(0, 0.0), (1, 1.5), (2, 0.4294), (3, 6.5), (4, 0.32), (6, 0.45), (11, 36.0), (12, 0.82), (14, 86.8), (15, 0.4), (16, 0.3125), (17, 0.0)],
    },
    ImportedFxPreset {
        name: "Arena Dotted 8th",
        category: "Mod Delay",
        overrides: &[(0, 3.0), (1, 0.8), (2, 0.3638), (3, 10.4375), (4, 0.42), (6, 0.15), (11, 90.0), (12, 0.72), (14, 112.8), (15, 0.4), (16, 0.125), (17, 0.0)],
    },
    ImportedFxPreset {
        name: "Cinematic Synth Hall",
        category: "Mod Delay",
        overrides: &[(0, 3.0), (1, 0.5), (2, 0.3856), (3, 15.5), (4, 0.55), (6, 0.15), (11, 180.0), (12, 0.9), (14, 66.0), (15, 0.5), (16, 0.1875), (17, 0.0)],
    },
    ImportedFxPreset {
        name: "Lo-Fi Tape Echo",
        category: "Mod Delay",
        overrides: &[(0, 1.0), (1, 0.7059), (2, 0.5825), (3, 11.5625), (4, 0.55), (6, 0.15), (11, 54.0), (12, 0.95), (14, 53.0), (15, 0.4), (16, 0.75), (17, 0.0)],
    },
];

/// Imported mid-side, pitch-shift, and granular spatial presets for `SympSwarm` (29 presets).
pub const IMPORTED_SWARM_PRESETS: &[ImportedFxPreset] = &[
    ImportedFxPreset {
        name: "Mid-Side Init",
        category: "Mid-Side",
        overrides: &[(0, 3.0), (4, 0.5), (8, 120.0), (9, 1.0), (10, 1.0), (11, 0.0), (13, 0.0), (14, 1.0), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "Mono fold",
        category: "Mid-Side",
        overrides: &[(0, 3.0), (4, 0.0), (8, 120.0), (9, 1.0), (10, 0.0), (11, 0.0), (13, 0.0), (14, 1.0), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "Wide Stereo 1.5x",
        category: "Mid-Side",
        overrides: &[(0, 3.0), (4, 0.75), (8, 120.0), (9, 1.0), (10, 1.5), (11, 0.15), (13, 0.0), (14, 1.0), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "Super-Wide Stereo 2x",
        category: "Mid-Side",
        overrides: &[(0, 3.0), (4, 1.0), (8, 120.0), (9, 1.0), (10, 2.0), (11, 0.15), (13, 0.0), (14, 1.0), (15, 0.8913)],
    },
    ImportedFxPreset {
        name: "Center Focus Mid +3dB",
        category: "Mid-Side",
        overrides: &[(0, 3.0), (4, 0.4207), (8, 120.0), (9, 1.4125), (10, 0.8414), (11, 0.0), (13, 0.0), (14, 1.0), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "Vocal Up-front",
        category: "Mid-Side",
        overrides: &[(0, 3.0), (4, 0.425), (8, 120.0), (9, 1.3335), (10, 0.85), (11, 0.0), (13, 0.0), (14, 1.0), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "Mid-Side Encode",
        category: "Mid-Side",
        overrides: &[(0, 3.0), (4, 0.5), (8, 120.0), (9, 1.0), (10, 1.0), (11, 0.0), (13, 0.0), (14, 1.0), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "Mid-Side Decode",
        category: "Mid-Side",
        overrides: &[(0, 3.0), (4, 0.5), (8, 120.0), (9, 1.0), (10, 1.0), (11, 0.0), (13, 0.0), (14, 1.0), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "Pitch Shift Default",
        category: "Pitch Shift",
        overrides: &[(0, 1.0), (1, 4.0), (2, 0.25), (3, 0.08), (4, 0.72), (5, 0.28), (6, 0.0), (7, 1.0), (13, 0.0), (14, 0.85), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "Chipmunk",
        category: "Pitch Shift",
        overrides: &[(0, 1.0), (1, 4.0), (2, 0.25), (3, 0.85), (4, 0.72), (5, 0.28), (6, 18.0), (7, 0.0), (13, 0.0), (14, 0.85), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "Cartoon Squeak",
        category: "Pitch Shift",
        overrides: &[(0, 1.0), (1, 4.0), (2, 0.97), (3, 0.5714), (4, 0.72), (5, 0.28), (6, 13.6), (7, 0.0), (13, 0.24), (14, 0.85), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "Bass",
        category: "Pitch Shift",
        overrides: &[(0, 1.0), (1, 4.0), (2, 0.25), (3, 0.85), (4, 0.72), (5, 0.28), (6, -18.0), (7, 0.0), (13, 0.0), (14, 0.85), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "Demon",
        category: "Pitch Shift",
        overrides: &[(0, 1.0), (1, 4.0), (2, 1.15), (3, 0.5714), (4, 0.72), (5, 0.28), (6, -14.0), (7, 0.0), (13, 0.3), (14, 0.85), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "Gender Flip",
        category: "Pitch Shift",
        overrides: &[(0, 1.0), (1, 4.0), (2, 1.15), (3, 0.08), (4, 0.72), (5, 0.28), (6, 2.0), (7, 1.0), (13, 0.3), (14, 0.85), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "Deeper",
        category: "Pitch Shift",
        overrides: &[(0, 1.0), (1, 4.0), (2, 0.61), (3, 0.2857), (4, 0.72), (5, 0.28), (6, -6.8), (7, 0.0), (13, 0.12), (14, 1.0), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "Key +2",
        category: "Pitch Shift",
        overrides: &[(0, 1.0), (1, 4.0), (2, 0.25), (3, 0.08), (4, 0.72), (5, 0.28), (6, 0.0), (7, 1.0), (13, 0.0), (14, 0.85), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "Key -2",
        category: "Pitch Shift",
        overrides: &[(0, 1.0), (1, 4.0), (2, 0.25), (3, 0.08), (4, 0.72), (5, 0.28), (6, 0.0), (7, 1.0), (13, 0.0), (14, 0.85), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "Key +5",
        category: "Pitch Shift",
        overrides: &[(0, 1.0), (1, 4.0), (2, 0.25), (3, 0.08), (4, 0.72), (5, 0.28), (6, 0.0), (7, 1.0), (13, 0.0), (14, 0.85), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "Key -5",
        category: "Pitch Shift",
        overrides: &[(0, 1.0), (1, 4.0), (2, 0.25), (3, 0.08), (4, 0.72), (5, 0.28), (6, 0.0), (7, 1.0), (13, 0.0), (14, 0.85), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "Granular Swarm Default",
        category: "Granular",
        overrides: &[(0, 0.0), (1, 4.0), (2, 1.2855), (3, 0.4425), (4, 0.75), (5, 0.465), (6, 0.0), (11, 0.4575), (12, 0.0), (13, 0.3), (14, 0.55), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "Freeze Pad",
        category: "Granular",
        overrides: &[(0, 0.0), (1, 4.0), (2, 1.7345), (3, 0.5525), (4, 0.85), (5, 0.503), (6, 0.0), (11, 0.5475), (12, 0.0), (13, 0.3), (14, 1.0), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "Voice Cloud",
        category: "Granular",
        overrides: &[(0, 0.0), (1, 4.0), (2, 1.2855), (3, 0.415), (4, 0.6), (5, 0.408), (6, 0.0), (11, 0.435), (12, 0.0), (13, 0.3), (14, 0.7), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "Shimmer +12",
        category: "Granular",
        overrides: &[(0, 0.0), (1, 5.0), (2, 1.9073), (3, 0.4425), (4, 0.9), (5, 0.522), (6, 16.8), (11, 0.4575), (12, 0.0), (13, 0.3), (14, 0.45), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "Sub Drone -12st",
        category: "Granular",
        overrides: &[(0, 0.0), (1, 3.0), (2, 0.94), (3, 0.47), (4, 0.75), (5, 0.465), (6, -16.8), (11, 0.48), (12, 0.0), (13, 0.3), (14, 0.6), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "Pointillist",
        category: "Granular",
        overrides: &[(0, 0.0), (1, 4.0), (2, 1.2855), (3, 0.525), (4, 1.0), (5, 0.56), (6, 0.0), (11, 0.525), (12, 0.0), (13, 0.3), (14, 0.55), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "Grid Stutter",
        category: "Granular",
        overrides: &[(0, 2.0), (1, 4.0), (2, 1.2855), (3, 0.261), (4, 0.75), (5, 0.465), (6, 0.0), (11, 0.309), (12, 0.0), (13, 0.3), (14, 0.55), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "Reverse Wash",
        category: "Granular",
        overrides: &[(0, 2.0), (1, 4.0), (2, 1.2164), (3, 0.525), (4, 0.7), (5, 0.446), (6, 0.0), (11, 0.525), (12, 1.0), (13, 0.3), (14, 0.65), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "Smear",
        category: "Granular",
        overrides: &[(0, 0.0), (1, 8.0), (2, 3.98), (3, 0.6625), (4, 0.8), (5, 0.484), (6, 0.0), (11, 0.6375), (12, 0.0), (13, 0.55), (14, 0.55), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "Texture Bloom",
        category: "Granular",
        overrides: &[(0, 0.0), (1, 6.0), (2, 2.4255), (3, 0.6075), (4, 1.0), (5, 0.56), (6, 0.0), (11, 0.5925), (12, 0.0), (13, 0.8), (14, 0.55), (15, 1.0)],
    },
];

/// Imported compressor, limiter, multiband bus, and saturator presets for `SympDynamics` (26 presets).
pub const IMPORTED_DYNAMICS_PRESETS: &[ImportedFxPreset] = &[
    ImportedFxPreset {
        name: "Compressor Default",
        category: "Compressor",
        overrides: &[(0, 0.0), (1, -18.0), (2, 4.0), (3, 5.0), (4, 140.0), (5, 6.0), (6, 0.0), (7, 0.375), (8, 20.0), (9, 1.0), (10, 0.25), (11, 2.0), (12, 0.0), (13, 1.0), (14, 1.0), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "Vocal Lead",
        category: "Compressor",
        overrides: &[(0, 2.0), (1, -18.0), (2, 3.5), (3, 8.0), (4, 120.0), (5, 8.0), (6, 0.0), (7, 0.375), (8, 80.0), (9, 1.0), (10, 0.25), (11, 3.0), (12, 0.0), (13, 1.0), (14, 1.0), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "Bus Glue",
        category: "Compressor",
        overrides: &[(0, 3.0), (1, -12.0), (2, 2.0), (3, 30.0), (4, 200.0), (5, 12.0), (6, 0.0), (7, 0.25), (8, 150.0), (9, 1.0), (10, 0.15), (11, 1.5), (12, 1.0), (13, 1.0), (14, 1.0), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "Drum Smash",
        category: "Compressor",
        overrides: &[(0, 0.0), (1, -16.0), (2, 8.0), (3, 1.0), (4, 60.0), (5, 0.0), (6, 0.0), (7, 0.3333), (8, 20.0), (9, 1.0), (10, 0.25), (11, 4.0), (12, 0.0), (13, 0.7), (14, 1.0), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "Bass Tame",
        category: "Compressor",
        overrides: &[(0, 1.0), (1, -20.0), (2, 5.0), (3, 15.0), (4, 80.0), (5, 4.0), (6, 0.0), (7, 0.4167), (8, 20.0), (9, 1.0), (10, 0.15), (11, 2.5), (12, 1.0), (13, 1.0), (14, 1.0), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "Sidechain Pump",
        category: "Compressor",
        overrides: &[(0, 0.0), (1, -24.0), (2, 12.0), (3, 0.5), (4, 180.0), (5, 0.0), (6, 1.0), (7, 0.5), (8, 20.0), (9, 1.0), (10, 0.25), (11, 0.0), (12, 0.0), (13, 1.0), (14, 1.0), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "Voice Duck",
        category: "Compressor",
        overrides: &[(0, 1.0), (1, -30.0), (2, 10.0), (3, 12.0), (4, 350.0), (5, 6.0), (6, 1.0), (7, 0.625), (8, 150.0), (9, 1.0), (10, 0.15), (11, 0.0), (12, 1.0), (13, 1.0), (14, 1.0), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "NY Parallel",
        category: "Compressor",
        overrides: &[(0, 0.0), (1, -28.0), (2, 10.0), (3, 2.0), (4, 100.0), (5, 2.0), (6, 1.0), (7, 0.5833), (8, 80.0), (9, 1.0), (10, 0.25), (11, 8.0), (12, 0.0), (13, 0.5), (14, 1.0), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "Limiter Default",
        category: "Limiter",
        overrides: &[(0, 0.0), (1, -6.3), (2, 20.0), (3, 0.05), (4, 60.0), (5, 1.0), (6, 0.0), (8, 25.0), (9, 1.0), (10, 0.05), (11, 0.0), (12, 0.0), (13, 1.0), (14, 1.0), (15, 0.9661)],
    },
    ImportedFxPreset {
        name: "Mastering",
        category: "Limiter",
        overrides: &[(0, 0.0), (1, -7.0), (2, 20.0), (3, 0.05), (4, 80.0), (5, 1.0), (6, 0.0), (8, 25.0), (9, 1.0), (10, 0.05), (11, 0.0), (12, 1.0), (13, 1.0), (14, 1.0), (15, 0.8913)],
    },
    ImportedFxPreset {
        name: "Loud Master",
        category: "Limiter",
        overrides: &[(0, 0.0), (1, -15.3), (2, 20.0), (3, 0.05), (4, 30.0), (5, 1.0), (6, 0.0), (8, 25.0), (9, 1.0), (10, 0.5), (11, 3.9), (12, 0.0), (13, 1.0), (14, 1.0), (15, 0.9661)],
    },
    ImportedFxPreset {
        name: "Transparent",
        category: "Limiter",
        overrides: &[(0, 0.0), (1, -6.3), (2, 20.0), (3, 0.05), (4, 150.0), (5, 1.0), (6, 0.0), (8, 25.0), (9, 1.0), (10, 0.05), (11, 0.0), (12, 1.0), (13, 1.0), (14, 1.0), (15, 0.9661)],
    },
    ImportedFxPreset {
        name: "Broadcast -1 dBTP",
        category: "Limiter",
        overrides: &[(0, 0.0), (1, -7.0), (2, 20.0), (3, 0.05), (4, 50.0), (5, 1.0), (6, 0.0), (8, 25.0), (9, 1.0), (10, 0.05), (11, 0.0), (12, 0.0), (13, 1.0), (14, 1.0), (15, 0.8913)],
    },
    ImportedFxPreset {
        name: "Drum Bus",
        category: "Limiter",
        overrides: &[(0, 0.0), (1, -9.3), (2, 20.0), (3, 0.05), (4, 20.0), (5, 1.0), (6, 0.0), (8, 25.0), (9, 1.0), (10, 0.1667), (11, 1.3), (12, 0.0), (13, 1.0), (14, 1.0), (15, 0.9661)],
    },
    ImportedFxPreset {
        name: "Multiband Default",
        category: "Bus Dynamics",
        overrides: &[(0, 3.0), (1, -20.0), (2, 2.0), (3, 15.0), (4, 180.0), (5, 8.0), (8, 60.0), (9, 1.0), (10, 0.18), (11, 1.0), (12, 1.0), (13, 1.0), (14, 1.0), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "Mastering Glue",
        category: "Bus Dynamics",
        overrides: &[(0, 3.0), (1, -24.0), (2, 1.5), (3, 30.0), (4, 200.0), (5, 12.0), (8, 60.0), (9, 1.0), (10, 0.18), (11, 1.0), (12, 1.0), (13, 1.0), (14, 1.0), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "De-Mud Low-Mid",
        category: "Bus Dynamics",
        overrides: &[(0, 3.0), (1, -30.0), (2, 3.0), (3, 10.0), (4, 120.0), (5, 6.0), (8, 100.0), (9, 1.0), (10, 0.18), (11, 1.0), (12, 1.0), (13, 1.0), (14, 1.0), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "Vocal De-Harsh",
        category: "Bus Dynamics",
        overrides: &[(0, 3.0), (1, -32.0), (2, 4.0), (3, 2.0), (4, 80.0), (5, 6.0), (8, 250.0), (9, 1.0), (10, 0.18), (11, 1.0), (12, 1.0), (13, 1.0), (14, 1.0), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "Duck Under Key",
        category: "Bus Dynamics",
        overrides: &[(0, 3.0), (1, -48.0), (2, 4.0), (3, 5.0), (4, 180.0), (5, 6.0), (8, 125.0), (9, 1.0), (10, 0.18), (11, 1.0), (12, 1.0), (13, 1.0), (14, 1.0), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "Bass Control",
        category: "Bus Dynamics",
        overrides: &[(0, 3.0), (1, -22.0), (2, 4.0), (3, 20.0), (4, 150.0), (5, 6.0), (8, 60.0), (9, 1.0), (10, 0.18), (11, 1.0), (12, 1.0), (13, 1.0), (14, 1.0), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "Saturator Default",
        category: "Saturation",
        overrides: &[(0, 1.0), (1, -17.3333), (2, 4.0), (3, 6.0), (4, 220.0), (5, 6.0), (6, 0.0), (7, 0.5), (8, 45.0), (9, 1.0), (10, 0.3333), (11, 1.0), (12, 1.0), (13, 0.75), (14, 1.0), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "Vocal Warm",
        category: "Saturation",
        overrides: &[(0, 1.0), (1, -17.3333), (2, 4.0), (3, 6.0), (4, 220.0), (5, 6.0), (6, 0.0), (7, 0.5), (8, 45.0), (9, 1.0), (10, 0.3333), (11, 1.0), (12, 1.0), (13, 0.7), (14, 1.0), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "Bass Thick",
        category: "Saturation",
        overrides: &[(0, 1.0), (1, -20.0), (2, 5.0), (3, 6.0), (4, 220.0), (5, 6.0), (6, 0.0), (7, 0.575), (8, 45.0), (9, 1.0), (10, 0.5), (11, 0.0), (12, 1.0), (13, 0.85), (14, 1.0), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "Drum Crush",
        category: "Saturation",
        overrides: &[(0, 0.0), (1, -28.0), (2, 8.0), (3, 0.5), (4, 90.0), (5, 6.0), (6, 1.0), (7, 0.8), (8, 45.0), (9, 1.0), (10, 1.0), (11, -4.0), (12, 0.0), (13, 0.4), (14, 1.0), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "Guitar Grit",
        category: "Saturation",
        overrides: &[(0, 0.0), (1, -24.4444), (2, 6.6667), (3, 0.5), (4, 90.0), (5, 6.0), (6, 1.0), (7, 0.7), (8, 45.0), (9, 1.0), (10, 0.7778), (11, -1.0), (12, 0.0), (13, 1.0), (14, 1.0), (15, 1.0)],
    },
    ImportedFxPreset {
        name: "Master Glue",
        category: "Saturation",
        overrides: &[(0, 1.0), (1, -14.6667), (2, 3.0), (3, 6.0), (4, 220.0), (5, 6.0), (6, 0.0), (7, 0.425), (8, 45.0), (9, 1.0), (10, 0.1667), (11, 2.0), (12, 1.0), (13, 1.0), (14, 1.0), (15, 1.0)],
    },
];

/// Imported resonant filter, formant, spectral morph, and tone-EQ presets for `SympFilterLab` (39 presets).
pub const IMPORTED_FILTERLAB_PRESETS: &[ImportedFxPreset] = &[
    ImportedFxPreset {
        name: "Filter Init",
        category: "Filter",
        overrides: &[(0, 0.0), (1, 1.0), (2, 1046.5023), (3, 0.35), (4, 0.15), (6, 0.25), (7, 0.65), (8, 0.0), (9, 90.0), (10, 0.0), (11, 0.0), (17, 1.0), (18, 0.255), (19, 1.0)],
    },
    ImportedFxPreset {
        name: "French Sweep 8-Bar",
        category: "Filter",
        overrides: &[(0, 0.0), (1, 1.0), (2, 3520.0), (3, 0.55), (4, 0.0), (6, 0.25), (7, 0.25), (8, 0.75), (9, 90.0), (10, 0.0), (11, 1.0), (17, 1.0), (18, 0.18), (19, 1.0)],
    },
    ImportedFxPreset {
        name: "French House Squelch",
        category: "Filter",
        overrides: &[(0, 0.0), (1, 5.0), (2, 739.9888), (3, 0.82), (4, 0.35), (6, 0.25), (7, 1.0), (8, 0.4167), (9, 90.0), (10, 0.0), (11, 1.0), (17, 1.0), (18, 0.355), (19, 1.0)],
    },
    ImportedFxPreset {
        name: "Auto-Wah Bass",
        category: "Filter",
        overrides: &[(0, 0.0), (1, 6.0), (2, 146.8324), (3, 0.7), (4, 0.2), (6, 0.25), (7, 0.65), (8, 0.0), (9, 90.0), (10, 0.8571), (11, 0.0), (17, 1.0), (18, 0.28), (19, 1.0)],
    },
    ImportedFxPreset {
        name: "Talk-Box BP",
        category: "Filter",
        overrides: &[(0, 0.0), (1, 2.0), (2, 622.254), (3, 0.85), (4, 0.15), (6, 0.25), (7, 0.65), (8, 0.0), (9, 90.0), (10, 0.5714), (11, 0.0), (17, 0.8), (18, 0.255), (19, 1.0)],
    },
    ImportedFxPreset {
        name: "Lo-Fi Radio Bandpass",
        category: "Filter",
        overrides: &[(0, 0.0), (1, 2.0), (2, 1975.5332), (3, 0.25), (4, 0.5), (6, 0.25), (7, 0.65), (8, 0.0), (9, 90.0), (10, 0.0), (11, 0.0), (17, 1.0), (18, 0.43), (19, 1.0)],
    },
    ImportedFxPreset {
        name: "Master Low-Pass Dome",
        category: "Filter",
        overrides: &[(0, 0.0), (1, 1.0), (2, 9397.2726), (3, 0.0), (4, 0.0), (6, 0.25), (7, 0.65), (8, 0.0), (9, 90.0), (10, 0.0), (11, 0.0), (17, 1.0), (18, 0.18), (19, 1.0)],
    },
    ImportedFxPreset {
        name: "Master High-Pass 30Hz",
        category: "Filter",
        overrides: &[(0, 0.0), (1, 3.0), (2, 29.1352), (3, 0.0), (4, 0.0), (6, 0.25), (7, 0.65), (8, 0.0), (9, 90.0), (10, 0.0), (11, 0.0), (17, 1.0), (18, 0.18), (19, 1.0)],
    },
    ImportedFxPreset {
        name: "Wobble Bass 1/8",
        category: "Filter",
        overrides: &[(0, 0.0), (1, 5.0), (2, 523.2511), (3, 0.8), (4, 0.4), (6, 0.25), (7, 8.0), (8, 0.625), (9, 90.0), (10, 0.0), (11, 0.0), (17, 1.0), (18, 0.38), (19, 1.0)],
    },
    ImportedFxPreset {
        name: "Notch Sweep Sine",
        category: "Filter",
        overrides: &[(0, 0.0), (1, 4.0), (2, 1479.9777), (3, 0.5), (4, 0.15), (6, 0.25), (7, 0.7), (8, 0.375), (9, 90.0), (10, 0.0), (11, 0.0), (17, 0.6), (18, 0.255), (19, 1.0)],
    },
    ImportedFxPreset {
        name: "Formant Default",
        category: "Formant",
        overrides: &[(0, 1.0), (1, 7.0), (2, 950.0), (3, 0.7), (4, 0.15), (5, 0.375), (6, 0.25), (7, 0.75), (8, 0.0), (9, 45.0), (10, 0.0), (15, 7.0), (17, 0.85), (18, 0.28), (19, 1.0)],
    },
    ImportedFxPreset {
        name: "Vowel A (open)",
        category: "Formant",
        overrides: &[(0, 1.0), (1, 7.0), (2, 910.0), (3, 0.7), (4, 0.15), (5, 0.0), (6, 0.25), (7, 0.75), (8, 0.0), (9, 45.0), (10, 0.0), (15, 7.0), (17, 0.85), (18, 0.28), (19, 1.0)],
    },
    ImportedFxPreset {
        name: "Vowel E",
        category: "Formant",
        overrides: &[(0, 1.0), (1, 7.0), (2, 1185.0), (3, 0.7), (4, 0.15), (5, 0.25), (6, 0.25), (7, 0.75), (8, 0.0), (9, 45.0), (10, 0.0), (15, 7.0), (17, 0.85), (18, 0.28), (19, 1.0)],
    },
    ImportedFxPreset {
        name: "Vowel I (closed)",
        category: "Formant",
        overrides: &[(0, 1.0), (1, 7.0), (2, 1280.0), (3, 0.7), (4, 0.15), (5, 0.5), (6, 0.25), (7, 0.75), (8, 0.0), (9, 45.0), (10, 0.0), (15, 7.0), (17, 0.85), (18, 0.28), (19, 1.0)],
    },
    ImportedFxPreset {
        name: "Vowel O",
        category: "Formant",
        overrides: &[(0, 1.0), (1, 7.0), (2, 705.0), (3, 0.7), (4, 0.15), (5, 0.75), (6, 0.25), (7, 0.75), (8, 0.0), (9, 45.0), (10, 0.0), (15, 7.0), (17, 0.85), (18, 0.28), (19, 1.0)],
    },
    ImportedFxPreset {
        name: "Vowel U (dark)",
        category: "Formant",
        overrides: &[(0, 1.0), (1, 7.0), (2, 585.0), (3, 0.7), (4, 0.15), (5, 1.0), (6, 0.25), (7, 0.75), (8, 0.0), (9, 45.0), (10, 0.0), (15, 7.0), (17, 0.85), (18, 0.28), (19, 1.0)],
    },
    ImportedFxPreset {
        name: "Resonant Jaw Harp",
        category: "Formant",
        overrides: &[(0, 1.0), (1, 7.0), (2, 1003.0), (3, 0.6), (4, 0.15), (5, 0.3131), (6, 0.25), (7, 0.75), (8, 0.0), (9, 45.0), (10, 0.0), (15, 7.0), (17, 0.85), (18, 0.28), (19, 1.0)],
    },
    ImportedFxPreset {
        name: "Voice to Jaw Harp",
        category: "Formant",
        overrides: &[(0, 1.0), (1, 7.0), (2, 950.0), (3, 0.7), (4, 0.15), (5, 0.375), (6, 0.25), (7, 0.75), (8, 0.0), (9, 45.0), (10, 0.0), (15, 7.0), (17, 0.9), (18, 0.28), (19, 1.0)],
    },
    ImportedFxPreset {
        name: "Voice Colour",
        category: "Formant",
        overrides: &[(0, 1.0), (1, 7.0), (2, 950.0), (3, 0.45), (4, 0.15), (5, 0.375), (6, 0.25), (7, 0.75), (8, 0.0), (9, 45.0), (10, 0.0), (15, 7.0), (17, 0.5), (18, 0.28), (19, 1.0)],
    },
    ImportedFxPreset {
        name: "Talking Drone",
        category: "Formant",
        overrides: &[(0, 1.0), (1, 7.0), (2, 950.0), (3, 0.725), (4, 0.15), (5, 0.375), (6, 0.25), (7, 1.2), (8, 0.7), (9, 45.0), (10, 0.0), (15, 7.0), (17, 0.85), (18, 0.28), (19, 1.0)],
    },
    ImportedFxPreset {
        name: "Wah in Time",
        category: "Formant",
        overrides: &[(0, 1.0), (1, 7.0), (2, 950.0), (3, 0.85), (4, 0.15), (5, 0.375), (6, 0.25), (7, 0.75), (8, 0.85), (9, 45.0), (10, 0.0), (15, 7.0), (17, 0.85), (18, 0.28), (19, 1.0)],
    },
    ImportedFxPreset {
        name: "Wide Mouth",
        category: "Formant",
        overrides: &[(0, 2.0), (1, 7.0), (2, 950.0), (3, 0.7), (4, 0.15), (5, 0.375), (6, 0.65), (7, 0.35), (8, 0.6), (9, 120.0), (10, 0.0), (15, 7.0), (17, 0.85), (18, 0.28), (19, 1.0)],
    },
    ImportedFxPreset {
        name: "Growl",
        category: "Formant",
        overrides: &[(0, 1.0), (1, 7.0), (2, 800.0), (3, 0.9), (4, 0.65), (5, 0.125), (6, 0.25), (7, 0.75), (8, 0.0), (9, 45.0), (10, 0.0), (15, 7.0), (17, 0.85), (18, 0.28), (19, 1.0)],
    },
    ImportedFxPreset {
        name: "Spectral Morph Init",
        category: "Morph",
        overrides: &[(0, 1.0), (1, 7.0), (2, 2240.0), (3, 0.6775), (4, 0.24), (5, 0.65), (6, 0.42), (7, 0.85), (8, 0.08), (10, 0.15), (15, 5.0), (17, 0.7775), (18, 0.3), (19, 1.0)],
    },
    ImportedFxPreset {
        name: "Voice to Jaw Harp",
        category: "Morph",
        overrides: &[(0, 1.0), (1, 8.0), (2, 2800.0), (3, 0.8), (4, 0.24), (5, 1.0), (6, 0.42), (7, 0.85), (8, 0.08), (10, 0.15), (15, 12.0), (17, 0.9), (18, 0.3), (19, 1.0)],
    },
    ImportedFxPreset {
        name: "Talking Jaw Harp",
        category: "Morph",
        overrides: &[(0, 1.0), (1, 8.0), (2, 2800.0), (3, 0.8), (4, 0.24), (5, 1.0), (6, 0.42), (7, 0.85), (8, 0.22), (10, 0.15), (15, 12.0), (17, 0.9), (18, 0.3), (19, 1.0)],
    },
    ImportedFxPreset {
        name: "Half Jaw Harp",
        category: "Morph",
        overrides: &[(0, 1.0), (1, 8.0), (2, 2000.0), (3, 0.625), (4, 0.42), (5, 0.5), (6, 0.42), (7, 0.85), (8, 0.08), (10, 0.15), (15, 12.0), (17, 0.725), (18, 0.3), (19, 1.0)],
    },
    ImportedFxPreset {
        name: "Voice to Reed Pipe",
        category: "Morph",
        overrides: &[(0, 1.0), (1, 8.0), (2, 2300.0), (3, 0.8), (4, 0.24), (5, 1.0), (6, 0.42), (7, 0.85), (8, 0.08), (10, 0.15), (15, 12.0), (17, 0.9), (18, 0.3), (19, 1.0)],
    },
    ImportedFxPreset {
        name: "Sidechain Morph",
        category: "Morph",
        overrides: &[(0, 1.0), (1, 7.0), (2, 2800.0), (3, 0.8), (4, 0.24), (5, 1.0), (6, 0.42), (7, 0.85), (8, 0.08), (10, 0.65), (15, 5.0), (17, 0.9), (18, 0.3), (19, 1.0)],
    },
    ImportedFxPreset {
        name: "Captured Morph",
        category: "Morph",
        overrides: &[(0, 1.0), (1, 7.0), (2, 2800.0), (3, 0.8), (4, 0.24), (5, 1.0), (6, 0.42), (7, 0.85), (8, 0.08), (10, 0.15), (15, 5.0), (17, 0.9), (18, 0.3), (19, 1.0)],
    },
    ImportedFxPreset {
        name: "Envelope Morph",
        category: "Morph",
        overrides: &[(0, 1.0), (1, 7.0), (2, 2800.0), (3, 0.8), (4, 0.24), (5, 1.0), (6, 0.42), (7, 0.85), (8, 0.08), (10, 0.65), (15, 5.0), (17, 0.9), (18, 0.3), (19, 1.0)],
    },
    ImportedFxPreset {
        name: "Tone EQ Default",
        category: "Tone EQ",
        overrides: &[(0, 1.0), (1, 0.0), (2, 3000.0), (3, 0.12), (4, 0.05), (6, 0.15), (15, -7.0), (16, 0.5), (17, 0.35), (18, 0.22), (19, 1.0)],
    },
    ImportedFxPreset {
        name: "Vocal Sheen",
        category: "Tone EQ",
        overrides: &[(0, 1.0), (1, 3.0), (2, 90.0), (3, 0.18), (4, 0.05), (6, 0.15), (15, 12.0), (16, 0.5), (17, 0.45), (18, 0.22), (19, 1.0)],
    },
    ImportedFxPreset {
        name: "De-Mud",
        category: "Tone EQ",
        overrides: &[(0, 1.0), (1, 4.0), (2, 280.0), (3, 0.49), (4, 0.05), (6, 0.15), (15, -7.0), (16, 0.5), (17, 0.5), (18, 0.22), (19, 1.0)],
    },
    ImportedFxPreset {
        name: "Bass Weight",
        category: "Tone EQ",
        overrides: &[(0, 1.0), (1, 0.0), (2, 2000.0), (3, 0.12), (4, 0.05), (6, 0.15), (15, -7.0), (16, 0.5), (17, 0.62), (18, 0.58), (19, 1.0)],
    },
    ImportedFxPreset {
        name: "Drum Punch",
        category: "Tone EQ",
        overrides: &[(0, 1.0), (1, 0.0), (2, 10000.0), (3, 0.28), (4, 0.12), (6, 0.15), (15, -7.0), (16, 0.5), (17, 0.71), (18, 0.52), (19, 1.0)],
    },
    ImportedFxPreset {
        name: "Bandlimited Radio",
        category: "Tone EQ",
        overrides: &[(0, 1.0), (1, 2.0), (2, 1095.4451), (3, 0.45), (4, 0.05), (6, 0.15), (15, -7.0), (16, 0.5), (17, 0.85), (18, 0.22), (19, 1.0)],
    },
    ImportedFxPreset {
        name: "Air & Space",
        category: "Tone EQ",
        overrides: &[(0, 3.0), (1, 0.0), (2, 3000.0), (3, 0.12), (4, 0.05), (6, 0.35), (15, 12.0), (16, 0.65), (17, 0.59), (18, 0.22), (19, 1.0)],
    },
    ImportedFxPreset {
        name: "Master Tilt",
        category: "Tone EQ",
        overrides: &[(0, 3.0), (1, 0.0), (2, 3000.0), (3, 0.12), (4, 0.05), (6, 0.15), (15, -7.0), (16, 0.5), (17, 0.5), (18, 0.34), (19, 1.0)],
    },
];

/// Imported clean, blues, chime, crunch, lead, metal, acoustic, and bass rig presets for `SympGuitarEngine` (48 presets).
pub const IMPORTED_THR_GUITAR_PRESETS: &[ImportedFxPreset] = &[
    ImportedFxPreset {
        name: "American Clean Combo",
        category: "Clean Guitar",
        overrides: &[(0, 0.0), (1, 1.0), (2, 0.0), (3, 0.56), (4, 0.18), (5, 0.26), (6, 0.06), (7, 0.81), (8, 0.0), (9, 0.0), (10, 0.0), (11, 0.0), (12, 0.0), (13, 0.68)],
    },
    ImportedFxPreset {
        name: "Clean Boutique",
        category: "Blues Guitar",
        overrides: &[(0, 0.0), (1, 0.0), (2, 0.0), (3, 0.69), (4, -0.14), (5, -0.06), (6, -0.26), (7, 0.39), (8, 0.0), (9, 0.19), (10, 0.0), (11, 0.11), (12, 0.0), (13, 0.96)],
    },
    ImportedFxPreset {
        name: "Studio Clean",
        category: "Clean Guitar",
        overrides: &[(0, 0.0), (1, 1.0), (2, 0.0), (3, 0.55), (4, -0.66), (5, -0.18), (6, 1.0), (7, 0.53), (8, 0.0), (9, 0.0), (10, 0.0), (11, 0.32), (12, 0.0), (13, 1.0)],
    },
    ImportedFxPreset {
        name: "Super Clean",
        category: "Clean Guitar",
        overrides: &[(0, 0.0), (1, 1.0), (2, 0.0), (3, 0.67), (4, 0.26), (5, -0.12), (6, 0.26), (7, 0.53), (8, 0.0), (9, 0.32), (10, 0.27), (11, 0.28), (12, 0.0), (13, 0.77)],
    },
    ImportedFxPreset {
        name: "Tube Clean",
        category: "Clean Guitar",
        overrides: &[(0, 0.0), (1, 1.0), (2, 0.0), (3, 0.49), (4, 0.12), (5, -0.02), (6, 0.16), (7, 0.6), (8, 0.0), (9, 0.0), (10, 0.0), (11, 0.76), (12, 0.0), (13, 0.89)],
    },
    ImportedFxPreset {
        name: "Emerald Clean",
        category: "Chime Guitar",
        overrides: &[(0, 0.0), (1, 2.0), (2, 1.0), (3, 0.45), (4, 0.28), (5, -0.02), (6, 0.02), (7, 0.88), (8, 0.0), (9, 0.38), (10, 0.39), (11, 0.61), (12, 0.0), (13, 0.68)],
    },
    ImportedFxPreset {
        name: "Jazz Cleans",
        category: "Clean Guitar",
        overrides: &[(0, 1.0), (1, 1.0), (2, 0.0), (3, 0.62), (4, 0.52), (5, 0.22), (6, 0.4), (7, 0.39), (8, 0.0), (9, 0.43), (10, 0.32), (11, 0.26), (12, 0.0), (13, 0.48)],
    },
    ImportedFxPreset {
        name: "Warm Jazz Hollow",
        category: "Clean Guitar",
        overrides: &[(0, 1.0), (1, 1.0), (2, 0.0), (3, 0.33), (4, 0.24), (5, 0.2), (6, -0.36), (7, 0.39), (8, 0.23), (9, 0.0), (10, 0.18), (11, 0.3), (12, 0.0), (13, 0.46)],
    },
    ImportedFxPreset {
        name: "Funky Rhythm",
        category: "Clean Guitar",
        overrides: &[(0, 0.0), (1, 1.0), (2, 0.0), (3, 0.58), (4, 0.48), (5, -0.1), (6, 0.26), (7, 0.6), (8, 0.0), (9, 0.0), (10, 0.0), (11, 0.0), (12, 0.0), (13, 0.52)],
    },
    ImportedFxPreset {
        name: "Twang Rhythm",
        category: "Boutique Crunch",
        overrides: &[(0, 0.0), (1, 3.0), (2, 1.0), (3, 0.5), (4, 0.04), (5, 0.34), (6, -0.2), (7, 0.74), (8, 0.0), (9, 0.0), (10, 0.36), (11, 0.0), (12, 0.0), (13, 0.79)],
    },
    ImportedFxPreset {
        name: "Blues Clean",
        category: "Blues Guitar",
        overrides: &[(0, 0.0), (1, 0.0), (2, 0.0), (3, 0.91), (4, 0.3), (5, 0.28), (6, 0.0), (7, 0.6), (8, 0.0), (9, 0.0), (10, 0.42), (11, 0.25), (12, 0.0), (13, 0.61)],
    },
    ImportedFxPreset {
        name: "Fuzzy Blues",
        category: "Crunch Guitar",
        overrides: &[(0, 0.0), (1, 4.0), (2, 2.0), (3, 1.0), (4, -0.16), (5, 0.62), (6, 0.96), (7, 0.32), (8, 0.0), (9, 0.0), (10, 0.0), (11, 0.4), (12, 0.22), (13, 1.0)],
    },
    ImportedFxPreset {
        name: "Class A Chime",
        category: "Chime Guitar",
        overrides: &[(0, 0.0), (1, 2.0), (2, 1.0), (3, 0.35), (4, 0.24), (5, -0.16), (6, 0.74), (7, 0.39), (8, 0.0), (9, 0.0), (10, 0.0), (11, 0.07), (12, 0.0), (13, 1.0)],
    },
    ImportedFxPreset {
        name: "Warm Breakup",
        category: "Chime Guitar",
        overrides: &[(0, 0.0), (1, 2.0), (2, 1.0), (3, 0.8), (4, -0.36), (5, -0.34), (6, 0.0), (7, 0.6), (8, 0.0), (9, 0.0), (10, 0.0), (11, 0.23), (12, 0.0), (13, 0.8)],
    },
    ImportedFxPreset {
        name: "Boutique Crunch",
        category: "Boutique Crunch",
        overrides: &[(0, 0.0), (1, 3.0), (2, 1.0), (3, 0.81), (4, 0.0), (5, 0.0), (6, 0.0), (7, 0.74), (8, 0.0), (9, 0.0), (10, 0.19), (11, 0.73), (12, 0.0), (13, 0.64)],
    },
    ImportedFxPreset {
        name: "Boutique Lead",
        category: "Rock Guitar",
        overrides: &[(0, 0.0), (1, 3.0), (2, 2.0), (3, 0.67), (4, 0.06), (5, 0.34), (6, 0.64), (7, 0.74), (8, 0.0), (9, 0.0), (10, 0.0), (11, 0.73), (12, 0.0), (13, 0.59)],
    },
    ImportedFxPreset {
        name: "Crispy Crunch",
        category: "Metal Guitar",
        overrides: &[(0, 0.0), (1, 4.0), (2, 3.0), (3, 0.38), (4, -0.06), (5, 0.0), (6, 0.3), (7, 0.39), (8, 0.0), (9, 0.0), (10, 0.0), (11, 0.0), (12, 0.0), (13, 0.62)],
    },
    ImportedFxPreset {
        name: "Classic Crunch",
        category: "Chime Guitar",
        overrides: &[(0, 0.0), (1, 2.0), (2, 1.0), (3, 0.96), (4, 0.04), (5, -0.1), (6, 0.28), (7, 0.32), (8, 0.0), (9, 0.1), (10, 0.3), (11, 0.41), (12, 0.0), (13, 0.59)],
    },
    ImportedFxPreset {
        name: "Single-Coil Crunch",
        category: "Rock Guitar",
        overrides: &[(0, 0.0), (1, 3.0), (2, 2.0), (3, 0.49), (4, -0.34), (5, -0.38), (6, 0.26), (7, 0.53), (8, 0.0), (9, 0.0), (10, 0.18), (11, 0.0), (12, 0.0), (13, 0.73)],
    },
    ImportedFxPreset {
        name: "Cranked Mini Combo",
        category: "Boutique Crunch",
        overrides: &[(0, 0.0), (1, 3.0), (2, 1.0), (3, 1.0), (4, -0.02), (5, -0.02), (6, 0.02), (7, 0.74), (8, 0.0), (9, 0.0), (10, 0.0), (11, 0.0), (12, 0.0), (13, 1.0)],
    },
    ImportedFxPreset {
        name: "Bitey Special",
        category: "Chime Guitar",
        overrides: &[(0, 0.0), (1, 2.0), (2, 1.0), (3, 0.51), (4, -0.28), (5, 0.9), (6, 0.88), (7, 0.53), (8, 0.0), (9, 0.0), (10, 0.25), (11, 0.11), (12, 0.0), (13, 0.59)],
    },
    ImportedFxPreset {
        name: "Big Stack Drive",
        category: "Metal Guitar",
        overrides: &[(0, 0.0), (1, 4.0), (2, 3.0), (3, 0.43), (4, 0.08), (5, -0.14), (6, 0.46), (7, 0.67), (8, 0.0), (9, 0.25), (10, 0.0), (11, 0.03), (12, 0.0), (13, 0.72)],
    },
    ImportedFxPreset {
        name: "Fat Solo Lead",
        category: "Lead Guitar",
        overrides: &[(0, 0.0), (1, 4.0), (2, 3.0), (3, 0.58), (4, -0.12), (5, 0.44), (6, -0.46), (7, 0.6), (8, 0.0), (9, 0.0), (10, 0.19), (11, 0.0), (12, 0.0), (13, 0.76)],
    },
    ImportedFxPreset {
        name: "Fusion Solo",
        category: "Modern Metal",
        overrides: &[(0, 0.0), (1, 4.0), (2, 3.0), (3, 0.7), (4, 0.42), (5, 0.46), (6, -0.22), (7, 0.74), (8, 0.0), (9, 0.0), (10, 0.2), (11, 0.12), (12, 0.0), (13, 0.62)],
    },
    ImportedFxPreset {
        name: "Fusion Metal Solo",
        category: "Hard Rock",
        overrides: &[(0, 3.0), (1, 4.0), (2, 3.0), (3, 1.0), (4, 0.06), (5, -0.04), (6, 0.2), (7, 0.67), (8, 0.0), (9, 0.0), (10, 0.3), (11, 0.18), (12, 0.0), (13, 0.81)],
    },
    ImportedFxPreset {
        name: "Sunrise Lead",
        category: "Metal Guitar",
        overrides: &[(0, 0.0), (1, 4.0), (2, 3.0), (3, 0.63), (4, -0.28), (5, 0.34), (6, 0.22), (7, 0.53), (8, 0.0), (9, 0.0), (10, 0.35), (11, 0.18), (12, 0.0), (13, 0.67)],
    },
    ImportedFxPreset {
        name: "Ambient Wet Solo",
        category: "Modern Metal",
        overrides: &[(0, 2.0), (1, 4.0), (2, 3.0), (3, 0.62), (4, -0.24), (5, 0.54), (6, 0.0), (7, 0.39), (8, 0.0), (9, 0.0), (10, 0.36), (11, 0.34), (12, 0.0), (13, 0.75)],
    },
    ImportedFxPreset {
        name: "Classic Metal",
        category: "Metal Guitar",
        overrides: &[(0, 3.0), (1, 4.0), (2, 3.0), (3, 0.85), (4, 0.06), (5, 0.62), (6, 0.3), (7, 0.32), (8, 0.0), (9, 0.0), (10, 0.0), (11, 0.0), (12, 0.0), (13, 0.78)],
    },
    ImportedFxPreset {
        name: "90s High-Gain Metal",
        category: "Hard Rock",
        overrides: &[(0, 3.0), (1, 4.0), (2, 3.0), (3, 1.0), (4, 1.0), (5, -0.4), (6, 1.0), (7, 0.46), (8, 0.0), (9, 0.07), (10, 0.0), (11, 0.5), (12, 0.0), (13, 0.69)],
    },
    ImportedFxPreset {
        name: "90s Brown Stack",
        category: "Metal Guitar",
        overrides: &[(0, 0.0), (1, 4.0), (2, 3.0), (3, 0.63), (4, 0.22), (5, -0.5), (6, -0.34), (7, 0.46), (8, 0.0), (9, 0.37), (10, 0.3), (11, 0.14), (12, 0.0), (13, 0.66)],
    },
    ImportedFxPreset {
        name: "7-String Riff",
        category: "Modern Metal",
        overrides: &[(0, 3.0), (1, 4.0), (2, 3.0), (3, 0.36), (4, 0.1), (5, -0.32), (6, 0.56), (7, 0.6), (8, 0.0), (9, 0.0), (10, 0.0), (11, 0.07), (12, 0.0), (13, 0.7)],
    },
    ImportedFxPreset {
        name: "Tight Djent Gate",
        category: "Modern Metal",
        overrides: &[(0, 3.0), (1, 4.0), (2, 3.0), (3, 0.8), (4, 0.42), (5, 0.0), (6, 0.56), (7, 0.67), (8, 0.0), (9, 0.0), (10, 0.0), (11, 0.0), (12, 0.0), (13, 0.83)],
    },
    ImportedFxPreset {
        name: "Modern Djent Lead",
        category: "Metal Guitar",
        overrides: &[(0, 3.0), (1, 4.0), (2, 3.0), (3, 0.76), (4, -0.22), (5, 0.28), (6, 0.3), (7, 0.39), (8, 0.0), (9, 0.0), (10, 0.0), (11, 0.0), (12, 0.0), (13, 0.69)],
    },
    ImportedFxPreset {
        name: "Hardcore Rhythm",
        category: "High Gain",
        overrides: &[(0, 3.0), (1, 4.0), (2, 3.0), (3, 1.0), (4, 0.06), (5, 0.62), (6, 0.3), (7, 0.6), (8, 0.0), (9, 0.0), (10, 0.0), (11, 0.0), (12, 0.0), (13, 0.8)],
    },
    ImportedFxPreset {
        name: "Surf Spring Reverb",
        category: "Chime Guitar",
        overrides: &[(0, 0.0), (1, 2.0), (2, 1.0), (3, 0.24), (4, -0.4), (5, 0.18), (6, 0.2), (7, 0.53), (8, 0.0), (9, 0.0), (10, 0.0), (11, 0.67), (12, 0.0), (13, 0.9)],
    },
    ImportedFxPreset {
        name: "Vintage Tremolo Chord",
        category: "Clean Guitar",
        overrides: &[(0, 0.0), (1, 1.0), (2, 0.0), (3, 0.67), (4, 0.32), (5, 0.08), (6, 0.52), (7, 0.6), (8, 0.7), (9, 0.0), (10, 0.0), (11, 0.14), (12, 0.0), (13, 0.64)],
    },
    ImportedFxPreset {
        name: "Solid Stereo Chorus",
        category: "Clean Guitar",
        overrides: &[(0, 0.0), (1, 1.0), (2, 0.0), (3, 0.75), (4, -0.24), (5, -0.2), (6, 0.16), (7, 0.81), (8, 0.0), (9, 0.5), (10, 0.36), (11, 0.59), (12, 0.0), (13, 0.84)],
    },
    ImportedFxPreset {
        name: "Chill Tape Echo",
        category: "Boutique Crunch",
        overrides: &[(0, 2.0), (1, 3.0), (2, 1.0), (3, 0.33), (4, 0.04), (5, -0.1), (6, 0.24), (7, 0.67), (8, 0.0), (9, 0.41), (10, 0.2), (11, 0.5), (12, 0.0), (13, 0.98)],
    },
    ImportedFxPreset {
        name: "Following Tape Echo",
        category: "Rock Guitar",
        overrides: &[(0, 0.0), (1, 3.0), (2, 2.0), (3, 0.54), (4, -0.24), (5, -0.2), (6, 0.0), (7, 0.53), (8, 0.0), (9, 0.0), (10, 0.48), (11, 0.07), (12, 0.0), (13, 0.75)],
    },
    ImportedFxPreset {
        name: "Sparkly Math Clean",
        category: "Clean Guitar",
        overrides: &[(0, 0.0), (1, 1.0), (2, 0.0), (3, 0.38), (4, 0.0), (5, -0.02), (6, 0.24), (7, 0.6), (8, 0.0), (9, 0.0), (10, 0.0), (11, 0.19), (12, 0.0), (13, 0.45)],
    },
    ImportedFxPreset {
        name: "Acoustic Condenser",
        category: "Acoustic Guitar",
        overrides: &[(0, 1.0), (1, 0.0), (2, 0.0), (3, 0.65), (4, 0.1), (5, -0.04), (6, 0.0), (7, 0.81), (8, 0.0), (9, 0.0), (10, 0.0), (11, 0.59), (12, 0.0), (13, 0.82)],
    },
    ImportedFxPreset {
        name: "Acoustic Tube Warm",
        category: "Acoustic Guitar",
        overrides: &[(0, 1.0), (1, 0.0), (2, 0.0), (3, 0.54), (4, -0.24), (5, -0.2), (6, 0.0), (7, 0.81), (8, 0.0), (9, 0.0), (10, 0.0), (11, 0.59), (12, 0.0), (13, 0.88)],
    },
    ImportedFxPreset {
        name: "Acoustic Dynamic",
        category: "Acoustic Guitar",
        overrides: &[(0, 1.0), (1, 0.0), (2, 0.0), (3, 0.82), (4, -0.62), (5, 0.16), (6, -0.36), (7, 0.81), (8, 0.0), (9, 0.0), (10, 0.0), (11, 0.59), (12, 0.0), (13, 0.85)],
    },
    ImportedFxPreset {
        name: "Fingerstyle Bass",
        category: "Bass Guitar",
        overrides: &[(0, 1.0), (1, 0.0), (2, 0.0), (3, 0.61), (4, -0.18), (5, 0.38), (6, -0.3), (7, 0.81), (8, 0.0), (9, 0.0), (10, 0.0), (11, 0.0), (12, 0.0), (13, 0.68)],
    },
    ImportedFxPreset {
        name: "Rock Pick Bass",
        category: "Bass Guitar",
        overrides: &[(0, 0.0), (1, 0.0), (2, 0.0), (3, 0.7), (4, 0.08), (5, -0.54), (6, 0.74), (7, 0.81), (8, 0.0), (9, 0.0), (10, 0.0), (11, 0.0), (12, 0.0), (13, 0.61)],
    },
    ImportedFxPreset {
        name: "Session Clean",
        category: "Boutique Clean",
        overrides: &[(0, 0.0), (1, 1.0), (2, 1.0), (3, 0.61), (4, -0.32), (5, -0.08), (6, 0.14), (7, 0.53), (8, 0.0), (9, 0.0), (10, 0.27), (11, 0.35), (12, 0.0), (13, 0.82)],
    },
    ImportedFxPreset {
        name: "Session Crunch",
        category: "Chime Guitar",
        overrides: &[(0, 0.0), (1, 2.0), (2, 1.0), (3, 0.78), (4, -0.48), (5, -0.2), (6, 0.04), (7, 0.88), (8, 0.0), (9, 0.0), (10, 0.0), (11, 0.19), (12, 0.0), (13, 0.67)],
    },
    ImportedFxPreset {
        name: "Session Lead",
        category: "Lead Guitar",
        overrides: &[(0, 0.0), (1, 4.0), (2, 2.0), (3, 1.0), (4, -0.5), (5, 0.24), (6, 0.42), (7, 0.53), (8, 0.0), (9, 0.0), (10, 0.31), (11, 0.22), (12, 0.0), (13, 1.0)],
    },
];
