//! Many-to-Many Macro Matrix, 8 Conductor Actions, 12-Degree Microtuning & Acoustic Stage.
//!
//! Models PolySWAM's MIDI CC mapping (`CC11` Expression, `CC1` Macro 1 Vibrato Depth,
//! `CC19` Macro 2 Vibrato Rate, `CC23..28` Macros 3–8), 8 Conductor Actions (`I–VIII`),
//! 12-degree root-relative microtuning (`Master Tune 410–470 Hz`, `Root C..B`,
//! `Temperament` blend), and the 2D `Ambiente` Acoustic Stage & Mix layouts.

/// Standard MIDI CC assignments matching PolySWAM's MIDI Mapping page.
pub const CC_MACRO_1_VIBRATO_DEPTH: u8 = 1;
pub const CC_EXPRESSION: u8 = 11;
pub const CC_MACRO_2_VIBRATO_RATE: u8 = 19;
pub const CC_MACRO_3: u8 = 23;
pub const CC_MACRO_4: u8 = 24;
pub const CC_MACRO_5: u8 = 25;
pub const CC_MACRO_6: u8 = 26;
pub const CC_MACRO_7: u8 = 27;
pub const CC_MACRO_8: u8 = 28;
pub const CC_SUSTAIN: u8 = 64;
pub const CC_SOSTENUTO: u8 = 66;

/// Response curve applied to a macro routing entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResponseCurve {
    Linear,
    Exponential,
    Logarithmic,
    SCurve,
    Inverted,
}

impl ResponseCurve {
    pub fn apply(self, x: f32) -> f32 {
        let u = x.clamp(0.0, 1.0);
        match self {
            ResponseCurve::Linear => u,
            ResponseCurve::Exponential => u * u,
            ResponseCurve::Logarithmic => u.sqrt(),
            ResponseCurve::SCurve => u * u * (3.0 - 2.0 * u),
            ResponseCurve::Inverted => 1.0 - u,
        }
    }
}

/// Destination parameter ID for many-to-many macro routing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MacroTarget {
    VibratoDepth,
    VibratoRate,
    BowPressureOrBreath,
    BrightnessOrMuteWah,
    GrowlOrFlutter,
    HarmonicShift,
    ReleaseDamping,
    Custom(u8),
}

/// Single entry in the many-to-many macro matrix.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MacroRoute {
    /// Macro index `0..8` (Macro 1..8).
    pub macro_index: usize,
    /// Optional group filter (`None` = all groups).
    pub group_filter: Option<usize>,
    pub target: MacroTarget,
    pub curve: ResponseCurve,
    pub min_out: f32,
    pub max_out: f32,
}

/// 8 Conductor Action switches (`I..VIII`) for strings/brass/winds articulations & mutes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConductorAction {
    SordinoOrStraightMute = 0,
    PizzicatoOrHarmWahMute = 1,
    ColLegnoOrCupWahMute = 2,
    ReleaseOffOrHandMute = 3,
    TremoloOrFlutter = 4,
    Harmonics2OrGrowl = 5,
    Harmonics3OrSubtone = 6,
    Harmonics4OrFall = 7,
}

/// Macro & Conductor Action controller state.
#[derive(Debug, Clone)]
pub struct MacroMatrix {
    /// Normalized macro values `0.0 ..= 1.0` for Macros 1..8.
    pub macros: [f32; 8],
    /// Latching states for Conductor Actions `I..VIII`.
    pub actions: [bool; 8],
    /// Many-to-many routing table.
    pub routes: Vec<MacroRoute>,
}

impl Default for MacroMatrix {
    fn default() -> Self {
        Self {
            macros: [0.0; 8],
            actions: [false; 8],
            routes: vec![
                // Default Macro 1 (CC1) -> Vibrato Depth
                MacroRoute {
                    macro_index: 0,
                    group_filter: None,
                    target: MacroTarget::VibratoDepth,
                    curve: ResponseCurve::Linear,
                    min_out: 0.0,
                    max_out: 1.0,
                },
                // Default Macro 2 (CC19) -> Vibrato Rate (4.5 .. 7.5 Hz normalized)
                MacroRoute {
                    macro_index: 1,
                    group_filter: None,
                    target: MacroTarget::VibratoRate,
                    curve: ResponseCurve::Linear,
                    min_out: 0.0,
                    max_out: 1.0,
                },
                // Default Macro 3 (CC23) -> Bow Pressure / Breath Noise
                MacroRoute {
                    macro_index: 2,
                    group_filter: None,
                    target: MacroTarget::BowPressureOrBreath,
                    curve: ResponseCurve::SCurve,
                    min_out: 0.0,
                    max_out: 1.0,
                },
                // Default Macro 4 (CC24) -> Brightness / Mute Wah
                MacroRoute {
                    macro_index: 3,
                    group_filter: None,
                    target: MacroTarget::BrightnessOrMuteWah,
                    curve: ResponseCurve::Linear,
                    min_out: 0.0,
                    max_out: 1.0,
                },
            ],
        }
    }
}

impl MacroMatrix {
    /// Set macro `idx` (`0..8`) from normalized value `0.0..=1.0`.
    pub fn set_macro(&mut self, idx: usize, val: f32) {
        if idx < 8 {
            self.macros[idx] = val.clamp(0.0, 1.0);
        }
    }

    /// Map incoming MIDI CC to a macro if it matches the standard PolySWAM mapping.
    /// Returns `Some(macro_index)` if handled.
    pub fn handle_cc(&mut self, cc_num: u8, cc_val: u8) -> Option<usize> {
        let norm = (cc_val as f32 / 127.0).clamp(0.0, 1.0);
        let idx = match cc_num {
            CC_MACRO_1_VIBRATO_DEPTH => 0,
            CC_MACRO_2_VIBRATO_RATE => 1,
            CC_MACRO_3 => 2,
            CC_MACRO_4 => 3,
            CC_MACRO_5 => 4,
            CC_MACRO_6 => 5,
            CC_MACRO_7 => 6,
            CC_MACRO_8 => 7,
            _ => return None,
        };
        self.macros[idx] = norm;
        Some(idx)
    }

    /// Set Conductor Action `idx` (`0..8`).
    pub fn set_action(&mut self, idx: usize, active: bool) {
        if idx < 8 {
            self.actions[idx] = active;
        }
    }

    /// Evaluate the combined routed value for `(group_id, target)`.
    /// Sums contributions from all matching routes and clamps to `[0.0, 1.0]`.
    pub fn evaluate(&self, group_id: usize, target: MacroTarget) -> f32 {
        let mut acc = 0.0_f32;
        let mut matched = false;
        for r in &self.routes {
            if r.target == target && (r.group_filter.is_none() || r.group_filter == Some(group_id)) {
                let shaped = r.curve.apply(self.macros[r.macro_index]);
                acc += r.min_out + shaped * (r.max_out - r.min_out);
                matched = true;
            }
        }
        if matched {
            acc.clamp(0.0, 1.0)
        } else {
            0.0
        }
    }
}

/// 12-degree root-relative microtuning (`MORE -> TUNING` page).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MicroTuningConfig {
    /// Reference A4 frequency in Hz (`410.0 ..= 470.0`, default `440.0`).
    pub master_tune_hz: f32,
    /// Root pitch class (`0 = C, 1 = C#, ..., 11 = B`).
    pub root_pc: u8,
    /// Per-degree detune in cents (`-50.0 ..= +50.0`) for
    /// `[I, IIm, II, IIIm, III, IV, Vm, V, VIm, VI, VIIm, VII]`.
    pub degree_cents: [f32; 12],
    /// Temperament blend (`0.0` = 12-TET, `1.0` = full `degree_cents`).
    pub temperament_blend: f32,
}

impl Default for MicroTuningConfig {
    fn default() -> Self {
        Self {
            master_tune_hz: 440.0,
            root_pc: 0,
            degree_cents: [0.0; 12],
            temperament_blend: 0.5,
        }
    }
}

impl MicroTuningConfig {
    /// Pure Just Intonation preset relative to `root_pc`.
    pub fn just_intonation(root_pc: u8) -> Self {
        Self {
            master_tune_hz: 440.0,
            root_pc: root_pc % 12,
            // Standard 5-limit JI offsets in cents relative to 12-TET
            degree_cents: [
                0.0, 11.73, 3.91, 15.64, -13.69, -1.96, -9.78, 1.96, 13.69, -15.64, 17.60, -11.73,
            ],
            temperament_blend: 1.0,
        }
    }

    /// Compute total frequency (Hz) for `midi_note` plus extra `cents_offset` (e.g. Human Touch).
    pub fn note_to_hz(&self, midi_note: u8, cents_offset: f32) -> f32 {
        let deg = ((midi_note as i32 - self.root_pc as i32).rem_euclid(12)) as usize;
        let micro_c = self.degree_cents[deg].clamp(-50.0, 50.0)
            * self.temperament_blend.clamp(0.0, 1.0);
        let total_semis = (midi_note as f32 - 69.0) + (micro_c + cents_offset) / 100.0;
        let ref_hz = self.master_tune_hz.clamp(410.0, 470.0);
        ref_hz * 2.0_f32.powf(total_semis / 12.0)
    }
}

/// Named 2D Stage Scene Layouts (`STAGE & SCENES` page).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StageLayout {
    FullStereo,
    OrchestralPosition,
    Rows,
    RowsDark,
    DryCloseStudio,
    MirroredStereoStage,
}

/// Source propagation delay mode (`Ambiente` Clump 5).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SourceDelayMode {
    NoDelay,
    RealDelay,
    Nearest,
}

/// Room wall absorption preset (`Ambiente` Clump 5).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AbsorptionMaterial {
    High,
    Medium,
    Low,
}

/// 2D stage position & mix trim for a single virtual player.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlayerStagePlacement {
    /// Lateral position in meters (`-6.0` far left .. `+6.0` far right).
    pub x_m: f32,
    /// Depth behind stage front in meters (`0.5 .. 10.0`).
    pub y_m: f32,
    /// Individual player level trim in dB (`-24.0 .. +12.0`).
    pub trim_db: f32,
}

/// Complete `Ambiente` Acoustic Stage & Mix configuration.
#[derive(Debug, Clone)]
pub struct StageConfig {
    pub layout: StageLayout,
    pub placements: Vec<PlayerStagePlacement>,
    /// Stereo mic pair distance in front of stage (`3.0 ..= 8.5 m`, def `4.4 m`).
    pub mic_distance_m: f32,
    /// Stereo mic capsule spacing (`0.10 ..= 1.50 m`, def `0.17 m` ORTF).
    pub mics_spread_m: f32,
    /// Ambience return level in dB (`-9.0 ..= 0.0 dB`, def `-3.0 dB`).
    pub ambience_db: f32,
    pub source_delay_mode: SourceDelayMode,
    pub absorption: AbsorptionMaterial,
    /// Normalized room size `0.0` (Medium-Small 1) .. `1.0` (Extra-Large 3).
    pub room_size: f32,
    pub master_volume_db: f32,
}

impl StageConfig {
    /// Build a named stage layout for `num_players` (`<= 16`).
    pub fn from_layout(layout: StageLayout, num_players: usize) -> Self {
        let mut placements = Vec::with_capacity(num_players);
        let n = num_players.max(1) as f32;
        for i in 0..num_players {
            let frac = if num_players <= 1 {
                0.5
            } else {
                i as f32 / (n - 1.0)
            };
            let (x, y) = match layout {
                StageLayout::FullStereo => (-4.0 + 8.0 * frac, 2.0),
                StageLayout::OrchestralPosition => {
                    // Semicircular arc from left-front (Violins) to right-back (Cellos/Basses)
                    let angle = core::f32::consts::PI * (0.85 - 0.70 * frac);
                    (3.5 * angle.cos(), 1.8 + 2.2 * angle.sin())
                }
                StageLayout::Rows => {
                    let row = (i / 4) as f32;
                    let col = (i % 4) as f32;
                    (-2.4 + 1.6 * col, 1.5 + 1.4 * row)
                }
                StageLayout::RowsDark => {
                    let row = (i / 4) as f32;
                    let col = (i % 4) as f32;
                    (-2.0 + 1.33 * col, 2.5 + 1.6 * row)
                }
                StageLayout::DryCloseStudio => (-1.5 + 3.0 * frac, 1.0),
                StageLayout::MirroredStereoStage => (4.0 - 8.0 * frac, 2.0),
            };
            placements.push(PlayerStagePlacement {
                x_m: x,
                y_m: y,
                trim_db: 0.0,
            });
        }

        let (mic_dist, amb_db, abs, room) = match layout {
            StageLayout::DryCloseStudio => (3.0, -9.0, AbsorptionMaterial::High, 0.1),
            StageLayout::RowsDark => (5.5, -2.5, AbsorptionMaterial::High, 0.55),
            _ => (4.4, -3.0, AbsorptionMaterial::Medium, 0.45),
        };

        Self {
            layout,
            placements,
            mic_distance_m: mic_dist,
            mics_spread_m: 0.17,
            ambience_db: amb_db,
            source_delay_mode: SourceDelayMode::NoDelay,
            absorption: abs,
            room_size: room,
            master_volume_db: 0.0,
        }
    }

    /// Compute `(gain_left, gain_right, prop_delay_ms)` for `player_id` from
    /// 2D stage geometry, mic distance, spread, and `SourceDelayMode`.
    pub fn player_spatial_params(&self, player_id: usize) -> (f32, f32, f32) {
        let Some(pl) = self.placements.get(player_id) else {
            return (0.707, 0.707, 0.0);
        };
        let half_s = 0.5 * self.mics_spread_m.clamp(0.10, 1.50);
        let mic_y = -self.mic_distance_m.clamp(3.0, 8.5);
        let dy = pl.y_m - mic_y;
        let dl = ((pl.x_m + half_s).powi(2) + dy * dy).sqrt().max(0.5);
        let dr = ((pl.x_m - half_s).powi(2) + dy * dy).sqrt().max(0.5);
        let d_center = (pl.x_m * pl.x_m + dy * dy).sqrt().max(0.5);

        // Constant-power pan from azimuth angle + mild inverse-distance attenuation
        let azimuth = (pl.x_m / dy.max(0.5)).atan(); // rad
        let pan = (azimuth / (core::f32::consts::FRAC_PI_4)).clamp(-1.0, 1.0); // -1..+1
        let angle = (pan + 1.0) * core::f32::consts::FRAC_PI_4;
        let trim = 10.0_f32.powf((pl.trim_db + self.master_volume_db) / 20.0);
        let dist_atten = (4.4 / d_center).clamp(0.35, 1.4);
        // Subtle ILD from capsule distances
        let ild = (dr / dl).clamp(0.85, 1.18);
        let gl = angle.cos() * dist_atten * trim * ild;
        let gr = angle.sin() * dist_atten * trim / ild;

        let delay_ms = match self.source_delay_mode {
            SourceDelayMode::NoDelay => 0.0,
            SourceDelayMode::RealDelay => (d_center / 343.0) * 1000.0,
            SourceDelayMode::Nearest => {
                let d_min = self
                    .placements
                    .iter()
                    .map(|p| (p.x_m * p.x_m + (p.y_m - mic_y).powi(2)).sqrt())
                    .fold(f32::INFINITY, f32::min);
                ((d_center - d_min).max(0.0) / 343.0) * 1000.0
            }
        };

        (gl, gr, delay_ms)
    }
}
