//! Physics-Based 3D Acoustic Stage, Multipole Radiator Bus, Image-Source Early
//! Reflections, Virtual Microphone Arrays, Stage-Floor Riser & Room-Pressure Return.
//!
//! Designed as the shared physical acoustic space for **PMS**, **SYMP**, **VRIL**,
//! and **Moan**:
//! - Zero external dependencies; zero heap allocations in audio processing.
//! - Accepts 4-channel 1st-order spherical harmonic / multipole radiation
//!   [`Radiator4`] (`[W, X, Y, Z]`) or stereo fallback.
//! - Computes physical 3D Image-Source Method (ISM) early reflections (6 first-order
//!   surfaces + 6 second-order corner bounces), querying each instrument's directional
//!   radiation along the true departure vector of every reflection.
//! - Models physical microphone arrays (ORTF, XY, Blumlein, Spaced A/B, Decca Tree,
//!   Binaural ITD/ILD) with exact per-capsule propagation delays and polar patterns.
//! - Includes ISO-style distance air absorption, near-field dipole proximity lift,
//!   wooden stage-floor endpin/caster coupling, axial low-frequency room modes,
//!   Eyring/Sabine-coupled 8-line Hadamard FDN late tail, and a band-limited
//!   `room_pressure_out` return bus for cross-instrument sympathetic string bleed
//!   and cab-to-string acoustic feedback.

use core::f32::consts::{PI, TAU};

use crate::dsp::{flush_denormal, Biquad, BiquadKind, DelayLine, Smoother};

/// Speed of sound in dry air at 20 °C (m/s).
pub const SPEED_OF_SOUND: f32 = 343.2;

/// Number of 3D image sources (6 first-order walls/floor/ceiling + 6 key 2nd-order corners).
const NUM_IMAGES: usize = 12;

/// Maximum number of capsules in a virtual microphone array (Decca Tree uses 3).
const MAX_CAPSULES: usize = 3;

/// Number of discrete axial/tangential low-frequency room modes.
const NUM_ROOM_MODES: usize = 6;

/// Number of wooden stage-riser structural modes (for cello/bass endpin & piano casters).
const NUM_STAGE_MODES: usize = 4;

/// 1st-order spherical harmonic / multipole acoustic radiation frame `[W, X, Y, Z]`.
///
/// - `w`: Omnidirectional monopole pressure (e.g. violin/cello/guitar `A0` Helmholtz air mode).
/// - `x`: Front (+X) / Back (-X) dipole radiation (top plate vs. back plate).
/// - `y`: Left (+Y) / Right (-Y) dipole radiation (f-holes / bridge rocking / bass-treble).
/// - `z`: Up (+Z) / Down (-Z) dipole radiation (soundboard / piano lid / floor projection).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Radiator4 {
    pub w: f32,
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Radiator4 {
    #[inline(always)]
    pub const fn new(w: f32, x: f32, y: f32, z: f32) -> Self {
        Self { w, x, y, z }
    }

    /// Construct a reasonable multipole approximation from a conventional stereo signal.
    #[inline(always)]
    pub fn from_stereo(l: f32, r: f32) -> Self {
        let mid = 0.5 * (l + r);
        let side = 0.5 * (l - r);
        Self {
            w: mid * 0.85,
            x: mid * 0.45,
            y: side * 0.90,
            z: mid * 0.25,
        }
    }

    /// Evaluate the radiated acoustic pressure along a unit world-space departure vector
    /// `(dx, dy, dz)` given the instrument's facing `yaw` (radians around +Z; `0` faces +X).
    #[inline(always)]
    pub fn sample_direction(self, dx: f32, dy: f32, dz: f32, cos_yaw: f32, sin_yaw: f32) -> f32 {
        // Rotate world departure vector into instrument-local coordinates.
        let lx = dx * cos_yaw + dy * sin_yaw;
        let ly = -dx * sin_yaw + dy * cos_yaw;
        let lz = dz;
        self.w + self.x * lx + self.y * ly + self.z * lz
    }
}

/// 3D stage position and orientation of an acoustic instrument (in meters).
///
/// Coordinate convention:
/// - `x`: depth from rear stage wall toward audience (`0..depth`)
/// - `y`: lateral position across stage (`-width/2..+width/2`, `+y` is stage-left / listener-left)
/// - `z`: height above stage floor (`0..height`)
/// - `yaw`: facing angle in radians (`0.0` = facing `+x` toward the mics/audience)
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StagePose {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub yaw: f32,
    /// Mechanical coupling into the wooden stage floor (`0.0` violin, `0.45` cello/bass, `0.65` grand piano).
    pub endpin_coupling: f32,
}

impl Default for StagePose {
    fn default() -> Self {
        Self {
            x: 3.5,
            y: 0.0,
            z: 1.15,
            yaw: 0.0,
            endpin_coupling: 0.20,
        }
    }
}

/// Acoustic room dimensions (meters) and boundary absorption preset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RoomMaterial {
    WoodConcertHall,
    WarmChamber,
    StoneCathedral,
    StudioLiveRoom,
    DryBooth,
}

impl RoomMaterial {
    /// Returns `(alpha_low, alpha_mid, alpha_high)` average wall absorption coefficients (`0..1`).
    #[inline]
    pub const fn absorption(self) -> (f32, f32, f32) {
        match self {
            Self::WoodConcertHall => (0.14, 0.16, 0.28),
            Self::WarmChamber => (0.18, 0.22, 0.36),
            Self::StoneCathedral => (0.05, 0.07, 0.16),
            Self::StudioLiveRoom => (0.24, 0.28, 0.42),
            Self::DryBooth => (0.45, 0.62, 0.78),
        }
    }

    pub const fn from_index(idx: usize) -> Self {
        match idx {
            0 => Self::WoodConcertHall,
            1 => Self::WarmChamber,
            2 => Self::StoneCathedral,
            3 => Self::StudioLiveRoom,
            _ => Self::DryBooth,
        }
    }
}

/// Physical 3D room geometry in meters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RoomGeometry {
    pub width: f32,
    pub depth: f32,
    pub height: f32,
    pub material: RoomMaterial,
}

impl Default for RoomGeometry {
    fn default() -> Self {
        Self {
            width: 14.0,
            depth: 20.0,
            height: 9.0,
            material: RoomMaterial::WoodConcertHall,
        }
    }
}

impl RoomGeometry {
    pub fn warm_chamber() -> Self {
        Self {
            width: 8.5,
            depth: 11.5,
            height: 4.8,
            material: RoomMaterial::WarmChamber,
        }
    }

    pub fn studio_live() -> Self {
        Self {
            width: 6.5,
            depth: 8.0,
            height: 3.4,
            material: RoomMaterial::StudioLiveRoom,
        }
    }

    pub fn cathedral() -> Self {
        Self {
            width: 22.0,
            depth: 38.0,
            height: 18.0,
            material: RoomMaterial::StoneCathedral,
        }
    }

    #[inline]
    pub fn volume(&self) -> f32 {
        (self.width * self.depth * self.height).max(8.0)
    }

    #[inline]
    pub fn surface_area(&self) -> f32 {
        2.0 * (self.width * self.depth + self.width * self.height + self.depth * self.height)
            .max(24.0)
    }

    /// Eyring reverberation time `RT60` (seconds) at mid frequencies.
    #[inline]
    pub fn rt60_mid(&self) -> f32 {
        let (_, a_mid, _) = self.material.absorption();
        let denom = (-self.surface_area() * (1.0 - a_mid).max(0.05).ln()).max(1.0);
        (0.161 * self.volume() / denom).clamp(0.18, 6.5)
    }
}

/// Physical virtual microphone array topology.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MicArrayKind {
    Ortf,
    XyCoincident,
    Blumlein,
    SpacedAb,
    DeccaTree,
    Binaural,
}

impl MicArrayKind {
    pub const fn from_index(idx: usize) -> Self {
        match idx {
            0 => Self::Ortf,
            1 => Self::XyCoincident,
            2 => Self::Blumlein,
            3 => Self::SpacedAb,
            4 => Self::DeccaTree,
            _ => Self::Binaural,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct MicCapsule {
    /// World-space coordinates `(x, y, z)` in meters.
    x: f32,
    y: f32,
    z: f32,
    /// Unit facing vector (pointing toward the stage, typically `-x`).
    fx: f32,
    fy: f32,
    fz: f32,
    /// Polar pattern parameter: `0.0` omni, `0.5` cardioid, `1.0` figure-8.
    polar_alpha: f32,
    /// Mix weights to stereo `(left, right)`.
    gain_l: f32,
    gain_r: f32,
}

impl MicCapsule {
    #[inline(always)]
    fn polar_response(&self, inc_x: f32, inc_y: f32, inc_z: f32) -> f32 {
        // `inc` points from capsule toward source/image.
        let cos_theta = inc_x * self.fx + inc_y * self.fy + inc_z * self.fz;
        (1.0 - self.polar_alpha) + self.polar_alpha * cos_theta
    }
}

/// Precomputed geometry for one acoustic path (direct or image-source reflection)
/// to each active microphone capsule.
#[derive(Debug, Clone, Copy, Default)]
struct PathGeometry {
    /// Unit departure vector from source (world coordinates).
    dep_x: f32,
    dep_y: f32,
    dep_z: f32,
    /// Number of wall bounces (`0` = direct, `1` = 1st order, `2` = 2nd order).
    bounces: u8,
    /// Per-capsule delay in samples.
    delay_samps: [f32; MAX_CAPSULES],
    /// Per-capsule total scalar gain (1/r * polar * wall_refl * air).
    gain_l: [f32; MAX_CAPSULES],
    gain_r: [f32; MAX_CAPSULES],
    /// One-pole lowpass coefficient modeling distance air absorption + wall HF damping.
    hf_coeff: f32,
    /// Near-field dipole proximity factor (`1 / r^2` term, active on direct path only).
    proximity_gain: f32,
}

#[inline]
fn hadamard8_inplace(x: &mut [f32; 8]) {
    let a0 = x[0] + x[1];
    let a1 = x[0] - x[1];
    let a2 = x[2] + x[3];
    let a3 = x[2] - x[3];
    let a4 = x[4] + x[5];
    let a5 = x[4] - x[5];
    let a6 = x[6] + x[7];
    let a7 = x[6] - x[7];

    let b0 = a0 + a2;
    let b1 = a1 + a3;
    let b2 = a0 - a2;
    let b3 = a1 - a3;
    let b4 = a4 + a6;
    let b5 = a5 + a7;
    let b6 = a4 - a6;
    let b7 = a5 - a7;

    const INV_SQRT8: f32 = 0.35355338;
    x[0] = (b0 + b4) * INV_SQRT8;
    x[1] = (b1 + b5) * INV_SQRT8;
    x[2] = (b2 + b6) * INV_SQRT8;
    x[3] = (b3 + b7) * INV_SQRT8;
    x[4] = (b0 - b4) * INV_SQRT8;
    x[5] = (b1 - b5) * INV_SQRT8;
    x[6] = (b2 - b6) * INV_SQRT8;
    x[7] = (b3 - b7) * INV_SQRT8;
}

/// Transparent below 0.8, then rounds peaks toward 1.0 so a huge wet room never hard-clips.
#[inline(always)]
fn soft_ceiling(x: f32) -> f32 {
    let a = x.abs();
    if a <= 0.8 {
        x
    } else {
        let t = (a - 0.8) * 5.0;
        let y = 0.8 + 0.2 * (t / (1.0 + t));
        y.copysign(x)
    }
}

/// Base prime-spaced FDN delay lengths in ms (scaled by room mean free path).
const STAGE_FDN_MS: [f32; 8] = [23.3, 29.7, 37.1, 44.3, 52.9, 61.7, 71.9, 83.3];

/// Physics-based 3D acoustic stage & virtual microphone array processor.
pub struct AcousticStage {
    sr: f32,
    room: RoomGeometry,
    source: StagePose,
    mic_pos: [f32; 3],
    mic_kind: MicArrayKind,
    /// Per-boundary absorption `(low, mid, high)`, ordered floor, ceiling, left (+Y),
    /// right (-Y), rear (X = 0), front (X = depth). Lets every wall carry its own material.
    surface_abs: [[f32; 3]; 6],
    /// Reflection-strength multiplier on each boundary's pressure reflectance (`0..1.6`).
    bounce: f32,
    capsules: [MicCapsule; MAX_CAPSULES],
    num_capsules: usize,

    // Precomputed direct + 12 ISM reflection geometries
    direct_path: PathGeometry,
    image_paths: [PathGeometry; NUM_IMAGES],

    // Source radiation delay lines (4 channels for W, X, Y, Z) so every reflection
    // can look up its own propagation delay & departure vector with zero heap allocs.
    rad_delay_w: DelayLine,
    rad_delay_x: DelayLine,
    rad_delay_y: DelayLine,
    rad_delay_z: DelayLine,

    // Per-path 1-pole HF air/wall damping states (direct + 12 images)
    direct_lp: [f32; MAX_CAPSULES],
    image_lp: [f32; NUM_IMAGES],
    // Near-field proximity LF shelf state
    prox_lp: f32,

    // Wooden stage-floor riser modes (for cello/bass endpin & piano casters)
    stage_modes: [Biquad; NUM_STAGE_MODES],

    // Discrete axial/tangential low-frequency room modes
    room_modes: [Biquad; NUM_ROOM_MODES],

    // Binaural head-shadow lowpass filters (L/R)
    head_lp_l: f32,
    head_lp_r: f32,

    // 8-line Eyring/Sabine-coupled modulated Hadamard FDN late tail
    fdn_delays: [DelayLine; 8],
    fdn_damp: [f32; 8],
    fdn_dc: [f32; 8],
    fdn_lfo_phase: [f32; 8],
    fdn_fb_base: f32,
    fdn_damp_coeff: f32,
    fdn_size_scale: f32,

    // Band-limited room-pressure return for cross-instrument sympathetic bleed / feedback
    pressure_lp: f32,
    pressure_hp: f32,
    last_room_pressure: f32,

    // User mix controls
    pub direct_gain: f32,
    pub early_gain: f32,
    pub late_gain: f32,
    pub room_feedback_gain: f32,
    mix_sm: Smoother,
}

impl AcousticStage {
    pub fn new(sr: f32) -> Self {
        let sr = sr.max(8000.0);
        // Max propagation delay for up to ~85 m path (~250 ms)
        let max_prop = ((0.26 * sr) as usize).max(2048);
        let max_fdn = ((0.22 * sr) as usize).max(1024);

        let mut stage = Self {
            sr,
            room: RoomGeometry::default(),
            source: StagePose::default(),
            mic_pos: [6.8, 0.0, 2.2],
            mic_kind: MicArrayKind::Ortf,
            surface_abs: [[0.14, 0.16, 0.28]; 6],
            bounce: 1.0,
            capsules: [MicCapsule::default(); MAX_CAPSULES],
            num_capsules: 2,
            direct_path: PathGeometry::default(),
            image_paths: [PathGeometry::default(); NUM_IMAGES],
            rad_delay_w: DelayLine::new(max_prop),
            rad_delay_x: DelayLine::new(max_prop),
            rad_delay_y: DelayLine::new(max_prop),
            rad_delay_z: DelayLine::new(max_prop),
            direct_lp: [0.0; MAX_CAPSULES],
            image_lp: [0.0; NUM_IMAGES],
            prox_lp: 0.0,
            stage_modes: [
                Biquad::bypass(),
                Biquad::bypass(),
                Biquad::bypass(),
                Biquad::bypass(),
            ],
            room_modes: [
                Biquad::bypass(),
                Biquad::bypass(),
                Biquad::bypass(),
                Biquad::bypass(),
                Biquad::bypass(),
                Biquad::bypass(),
            ],
            head_lp_l: 0.0,
            head_lp_r: 0.0,
            fdn_delays: [
                DelayLine::new(max_fdn),
                DelayLine::new(max_fdn),
                DelayLine::new(max_fdn),
                DelayLine::new(max_fdn),
                DelayLine::new(max_fdn),
                DelayLine::new(max_fdn),
                DelayLine::new(max_fdn),
                DelayLine::new(max_fdn),
            ],
            fdn_damp: [0.0; 8],
            fdn_dc: [0.0; 8],
            fdn_lfo_phase: [0.0, 0.78, 1.57, 2.35, 3.14, 3.92, 4.71, 5.49],
            fdn_fb_base: 0.78,
            fdn_damp_coeff: 0.35,
            fdn_size_scale: 1.0,
            pressure_lp: 0.0,
            pressure_hp: 0.0,
            last_room_pressure: 0.0,
            direct_gain: 1.0,
            early_gain: 0.75,
            late_gain: 0.55,
            room_feedback_gain: 0.12,
            mix_sm: Smoother::new(1.0, 10.0, sr),
        };
        stage.rebuild_acoustics();
        stage
    }

    /// Set room size and a uniform boundary material (every surface takes the room's material).
    pub fn set_room(&mut self, room: RoomGeometry) {
        self.room = room;
        let (a, b, c) = room.material.absorption();
        self.surface_abs = [[a, b, c]; 6];
        self.rebuild_acoustics();
    }

    /// Resize the room while keeping each surface's own material.
    pub fn set_room_size(&mut self, width: f32, depth: f32, height: f32) {
        self.room.width = width;
        self.room.depth = depth;
        self.room.height = height;
        self.rebuild_acoustics();
    }

    /// Give one boundary its own absorption `(low, mid, high)`, each `0..1`.
    /// Index order: 0 floor, 1 ceiling, 2 left (+Y), 3 right (-Y), 4 rear (X = 0), 5 front (X = depth).
    pub fn set_surface_absorption(&mut self, idx: usize, lo: f32, mid: f32, hi: f32) {
        if idx < 6 {
            self.surface_abs[idx] = [lo.clamp(0.0, 1.0), mid.clamp(0.0, 1.0), hi.clamp(0.0, 1.0)];
            self.rebuild_room_modes();
            self.rebuild_fdn_params();
            self.rebuild_paths();
        }
    }

    /// Scale how strongly every boundary reflects sound (`1.0` = the materials as measured).
    pub fn set_bounce(&mut self, k: f32) {
        self.bounce = k.clamp(0.0, 1.6);
        self.rebuild_room_modes();
        self.rebuild_fdn_params();
        self.rebuild_paths();
    }

    pub fn surface_absorption(&self, idx: usize) -> [f32; 3] {
        self.surface_abs[idx.min(5)]
    }

    /// Pressure reflectance of boundary `idx` in `band` (0 low, 1 mid, 2 high), after the bounce scale.
    #[inline]
    fn reflectance(&self, idx: usize, band: usize) -> f32 {
        ((1.0 - self.surface_abs[idx][band]).max(0.0).sqrt() * self.bounce).clamp(0.0, 0.995)
    }

    /// Area-weighted effective absorption across all six boundaries in `band`.
    fn mean_absorption(&self, band: usize) -> f32 {
        let (w, d, h) = (self.room.width, self.room.depth, self.room.height);
        let areas = [w * d, w * d, d * h, d * h, w * h, w * h];
        let mut num = 0.0;
        let mut den = 0.0;
        for i in 0..6 {
            let r = self.reflectance(i, band);
            num += areas[i] * (1.0 - r * r);
            den += areas[i];
        }
        (num / den.max(1.0)).clamp(0.002, 1.0)
    }

    /// Eyring `RT60` (seconds) at mid frequencies from the per-surface materials.
    pub fn rt60(&self) -> f32 {
        let a = self.mean_absorption(1);
        // + air absorption 4·m·V (m ≈ 0.0012 Np/m near 1–2 kHz) so huge stone rooms stay physical
        let denom = (-self.room.surface_area() * (1.0 - a).max(0.0005).ln()
            + 4.0 * 0.0012 * self.room.volume())
        .max(0.5);
        (0.161 * self.room.volume() / denom).clamp(0.12, 14.0)
    }

    pub fn set_source_pose(&mut self, pose: StagePose) {
        self.source = pose;
        self.rebuild_paths();
    }

    pub fn set_mic_array(&mut self, kind: MicArrayKind, x: f32, y: f32, z: f32) {
        self.mic_kind = kind;
        self.mic_pos = [x, y, z];
        self.rebuild_capsules();
        self.rebuild_paths();
    }

    pub fn room(&self) -> RoomGeometry {
        self.room
    }

    pub fn source_pose(&self) -> StagePose {
        self.source
    }

    pub fn mic_kind(&self) -> MicArrayKind {
        self.mic_kind
    }

    /// Last band-limited room acoustic pressure sample (for sympathetic string bleed
    /// or cab-to-string acoustic feedback).
    #[inline(always)]
    pub fn last_room_pressure(&self) -> f32 {
        self.last_room_pressure
    }

    pub fn reset(&mut self) {
        self.rad_delay_w.reset();
        self.rad_delay_x.reset();
        self.rad_delay_y.reset();
        self.rad_delay_z.reset();
        self.direct_lp = [0.0; MAX_CAPSULES];
        self.image_lp = [0.0; NUM_IMAGES];
        self.prox_lp = 0.0;
        for m in &mut self.stage_modes {
            m.reset();
        }
        for m in &mut self.room_modes {
            m.reset();
        }
        self.head_lp_l = 0.0;
        self.head_lp_r = 0.0;
        for i in 0..8 {
            self.fdn_delays[i].reset();
            self.fdn_damp[i] = 0.0;
            self.fdn_dc[i] = 0.0;
        }
        self.pressure_lp = 0.0;
        self.pressure_hp = 0.0;
        self.last_room_pressure = 0.0;
    }

    fn rebuild_acoustics(&mut self) {
        self.rebuild_capsules();
        self.rebuild_stage_modes();
        self.rebuild_room_modes();
        self.rebuild_fdn_params();
        self.rebuild_paths();
    }

    fn rebuild_capsules(&mut self) {
        let [mx, my, mz] = self.mic_pos;
        let deg = PI / 180.0;
        match self.mic_kind {
            MicArrayKind::Ortf => {
                // 17 cm spacing, +/- 55 deg cardioids facing -X (stage)
                let a = 55.0 * deg;
                self.num_capsules = 2;
                self.capsules[0] = MicCapsule {
                    x: mx,
                    y: my + 0.085,
                    z: mz,
                    fx: -a.cos(),
                    fy: a.sin(),
                    fz: 0.0,
                    polar_alpha: 0.5,
                    gain_l: 1.0,
                    gain_r: 0.0,
                };
                self.capsules[1] = MicCapsule {
                    x: mx,
                    y: my - 0.085,
                    z: mz,
                    fx: -a.cos(),
                    fy: -a.sin(),
                    fz: 0.0,
                    polar_alpha: 0.5,
                    gain_l: 0.0,
                    gain_r: 1.0,
                };
            }
            MicArrayKind::XyCoincident => {
                let a = 45.0 * deg;
                self.num_capsules = 2;
                self.capsules[0] = MicCapsule {
                    x: mx,
                    y: my,
                    z: mz,
                    fx: -a.cos(),
                    fy: a.sin(),
                    fz: 0.0,
                    polar_alpha: 0.5,
                    gain_l: 1.0,
                    gain_r: 0.0,
                };
                self.capsules[1] = MicCapsule {
                    x: mx,
                    y: my,
                    z: mz,
                    fx: -a.cos(),
                    fy: -a.sin(),
                    fz: 0.0,
                    polar_alpha: 0.5,
                    gain_l: 0.0,
                    gain_r: 1.0,
                };
            }
            MicArrayKind::Blumlein => {
                let a = 45.0 * deg;
                self.num_capsules = 2;
                self.capsules[0] = MicCapsule {
                    x: mx,
                    y: my,
                    z: mz,
                    fx: -a.cos(),
                    fy: a.sin(),
                    fz: 0.0,
                    polar_alpha: 1.0,
                    gain_l: 1.0,
                    gain_r: 0.0,
                };
                self.capsules[1] = MicCapsule {
                    x: mx,
                    y: my,
                    z: mz,
                    fx: -a.cos(),
                    fy: -a.sin(),
                    fz: 0.0,
                    polar_alpha: 1.0,
                    gain_l: 0.0,
                    gain_r: 1.0,
                };
            }
            MicArrayKind::SpacedAb => {
                self.num_capsules = 2;
                self.capsules[0] = MicCapsule {
                    x: mx,
                    y: my + 0.25,
                    z: mz,
                    fx: -1.0,
                    fy: 0.0,
                    fz: 0.0,
                    polar_alpha: 0.0,
                    gain_l: 1.0,
                    gain_r: 0.0,
                };
                self.capsules[1] = MicCapsule {
                    x: mx,
                    y: my - 0.25,
                    z: mz,
                    fx: -1.0,
                    fy: 0.0,
                    fz: 0.0,
                    polar_alpha: 0.0,
                    gain_l: 0.0,
                    gain_r: 1.0,
                };
            }
            MicArrayKind::DeccaTree => {
                // Classic 3-omni Decca Tree: L/R 2.0 m apart, Center 1.2 m closer to stage
                self.num_capsules = 3;
                self.capsules[0] = MicCapsule {
                    x: mx,
                    y: my + 1.0,
                    z: mz,
                    fx: -1.0,
                    fy: 0.0,
                    fz: 0.0,
                    polar_alpha: 0.0,
                    gain_l: 0.85,
                    gain_r: 0.15,
                };
                self.capsules[1] = MicCapsule {
                    x: mx,
                    y: my - 1.0,
                    z: mz,
                    fx: -1.0,
                    fy: 0.0,
                    fz: 0.0,
                    polar_alpha: 0.0,
                    gain_l: 0.15,
                    gain_r: 0.85,
                };
                self.capsules[2] = MicCapsule {
                    x: (mx - 1.2).max(0.5),
                    y: my,
                    z: mz,
                    fx: -1.0,
                    fy: 0.0,
                    fz: 0.0,
                    polar_alpha: 0.0,
                    gain_l: 0.45,
                    gain_r: 0.45,
                };
            }
            MicArrayKind::Binaural => {
                // 18 cm head spacing, outward-angled ear pinna bias
                let a = 65.0 * deg;
                self.num_capsules = 2;
                self.capsules[0] = MicCapsule {
                    x: mx,
                    y: my + 0.09,
                    z: mz,
                    fx: -a.cos(),
                    fy: a.sin(),
                    fz: 0.0,
                    polar_alpha: 0.35,
                    gain_l: 1.0,
                    gain_r: 0.0,
                };
                self.capsules[1] = MicCapsule {
                    x: mx,
                    y: my - 0.09,
                    z: mz,
                    fx: -a.cos(),
                    fy: -a.sin(),
                    fz: 0.0,
                    polar_alpha: 0.35,
                    gain_l: 0.0,
                    gain_r: 1.0,
                };
            }
        }
    }

    fn rebuild_stage_modes(&mut self) {
        // Wooden concert-stage riser structural modes (Hz, Q)
        const STAGE_FREQS: [(f32, f32); NUM_STAGE_MODES] = [
            (58.0, 5.5),
            (92.0, 6.2),
            (134.0, 5.0),
            (178.0, 4.5),
        ];
        for (i, &(f, q)) in STAGE_FREQS.iter().enumerate() {
            self.stage_modes[i].set_params(BiquadKind::BandPass, f, q, 0.0, self.sr);
        }
    }

    fn rebuild_room_modes(&mut self) {
        let lx = self.room.depth.max(2.0);
        let ly = self.room.width.max(2.0);
        let lz = self.room.height.max(2.0);
        let a_lo = self.mean_absorption(0);
        let q = (14.0 * (1.0 - a_lo)).clamp(3.0, 22.0);

        // First 6 axial & tangential room standing waves (clamped to audible LF 28..260 Hz)
        let mode_indices: [(f32, f32, f32); NUM_ROOM_MODES] = [
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
            (1.0, 1.0, 0.0),
            (2.0, 0.0, 0.0),
            (0.0, 1.0, 1.0),
        ];
        for (i, &(nx, ny, nz)) in mode_indices.iter().enumerate() {
            let f = 0.5
                * SPEED_OF_SOUND
                * ((nx / lx).powi(2) + (ny / ly).powi(2) + (nz / lz).powi(2)).sqrt();
            let f_clamped = f.clamp(28.0, 260.0);
            self.room_modes[i].set_params(BiquadKind::BandPass, f_clamped, q, 0.0, self.sr);
        }
    }

    fn rebuild_fdn_params(&mut self) {
        let rt60 = self.rt60();
        let mfp = 4.0 * self.room.volume() / self.room.surface_area();
        // Normalize mean free path around a ~10 m concert hall
        self.fdn_size_scale = (mfp / 8.5).clamp(0.40, 1.85);
        let avg_delay_s = 0.048 * self.fdn_size_scale;
        // g = 10^(-3 * d / RT60)
        self.fdn_fb_base = (10.0_f32).powf(-3.0 * avg_delay_s / rt60).clamp(0.30, 0.985);

        let a_mid = self.mean_absorption(1);
        let a_hi = self.mean_absorption(2);
        let hf_fc = (11_500.0 * (1.0 - 0.85 * a_hi) / (1.0 + 0.4 * a_mid)).clamp(1400.0, 12_000.0);
        let w = (TAU * hf_fc / self.sr).clamp(0.02, 1.2);
        self.fdn_damp_coeff = (w / (1.0 + w)).clamp(0.05, 0.92);
    }

    fn compute_path(
        &self,
        img_x: f32,
        img_y: f32,
        img_z: f32,
        bounces: u8,
        walls: [usize; 2],
    ) -> PathGeometry {
        let mut p = PathGeometry::default();
        p.bounces = bounces;

        // Mean departure vector from source to image-mirrored mic centroid
        let cx = self.mic_pos[0];
        let cy = self.mic_pos[1];
        let cz = self.mic_pos[2];

        // Vector from image source to mic centroid
        let dx0 = cx - img_x;
        let dy0 = cy - img_y;
        let dz0 = cz - img_z;
        let dist0 = (dx0 * dx0 + dy0 * dy0 + dz0 * dz0).sqrt().max(0.25);

        // Departure vector in world space: for direct path it points source -> mic;
        // for mirrored images, reflecting back gives the true physical ray leaving the instrument.
        let mut dep_x = dx0 / dist0;
        let mut dep_y = dy0 / dist0;
        let mut dep_z = dz0 / dist0;
        if bounces > 0 {
            // Sign flip on axes where the image crossed a wall
            if (img_x - self.source.x).abs() > 1e-3 {
                dep_x = -dep_x;
            }
            if (img_y - self.source.y).abs() > 1e-3 {
                dep_y = -dep_y;
            }
            if (img_z - self.source.z).abs() > 1e-3 {
                dep_z = -dep_z;
            }
        }
        p.dep_x = dep_x;
        p.dep_y = dep_y;
        p.dep_z = dep_z;

        // Each boundary the ray touches scales it by its own reflectance and dulls it by its HF absorption
        let mut wall_refl = 1.0_f32;
        let mut wall_hf = 1.0_f32;
        for &s in walls.iter().take(bounces as usize) {
            if s < 6 {
                wall_refl *= self.reflectance(s, 1);
                let r_hi = self.reflectance(s, 2);
                wall_hf *= (0.35 + 0.65 * r_hi * r_hi).clamp(0.05, 1.0);
            }
        }

        // ISO-style air absorption + wall HF rolloff
        let air_fc = (18_000.0 / (1.0 + 0.065 * dist0) * wall_hf).clamp(500.0, 18_000.0);
        let w = (TAU * air_fc / self.sr).clamp(0.02, 1.4);
        p.hf_coeff = (w / (1.0 + w)).clamp(0.05, 0.95);

        // Near-field dipole proximity boost (significant below ~1.5 m)
        p.proximity_gain = if bounces == 0 {
            (0.45 / (dist0 * dist0)).min(0.65)
        } else {
            0.0
        };

        let max_d = (self.sr * 0.25).max(512.0);
        for c in 0..self.num_capsules {
            let cap = self.capsules[c];
            let rx = img_x - cap.x;
            let ry = img_y - cap.y;
            let rz = img_z - cap.z;
            let d = (rx * rx + ry * ry + rz * rz).sqrt().max(0.25);
            let inv_d = 1.0 / d;
            let polar = cap.polar_response(rx * inv_d, ry * inv_d, rz * inv_d);
            // Reference 1/r normalization at 2.5 m so concert stage stays near unity gain
            let atten = (2.5 * inv_d).min(2.2) * wall_refl * polar;
            p.delay_samps[c] = ((d / SPEED_OF_SOUND) * self.sr).clamp(2.0, max_d);
            p.gain_l[c] = atten * cap.gain_l;
            p.gain_r[c] = atten * cap.gain_r;
        }
        p
    }

    fn rebuild_paths(&mut self) {
        let sx = self.source.x.clamp(0.3, self.room.depth - 0.3);
        let sy = self
            .source
            .y
            .clamp(-0.5 * self.room.width + 0.3, 0.5 * self.room.width - 0.3);
        let sz = self.source.z.clamp(0.2, self.room.height - 0.3);

        self.direct_path = self.compute_path(sx, sy, sz, 0, [6, 6]);

        let w = self.room.width;
        let d = self.room.depth;
        let h = self.room.height;

        // 6 first-order specular image sources + 6 key second-order bounces
        // Surface ids: 0 floor, 1 ceiling, 2 left (+Y), 3 right (-Y), 4 rear (X = 0), 5 front (X = d)
        let images: [(f32, f32, f32, u8, [usize; 2]); NUM_IMAGES] = [
            // 1st-order: floor, ceiling, left wall (+w/2), right wall (-w/2), rear wall (0), front wall (d)
            (sx, sy, -sz, 1, [0, 6]),
            (sx, sy, 2.0 * h - sz, 1, [1, 6]),
            (sx, w - sy, sz, 1, [2, 6]),
            (sx, -w - sy, sz, 1, [3, 6]),
            (-sx, sy, sz, 1, [4, 6]),
            (2.0 * d - sx, sy, sz, 1, [5, 6]),
            // 2nd-order: floor+left, floor+right, ceiling+left, ceiling+right, rear+left, rear+right
            (sx, w - sy, -sz, 2, [0, 2]),
            (sx, -w - sy, -sz, 2, [0, 3]),
            (sx, w - sy, 2.0 * h - sz, 2, [1, 2]),
            (sx, -w - sy, 2.0 * h - sz, 2, [1, 3]),
            (-sx, w - sy, sz, 2, [4, 2]),
            (-sx, -w - sy, sz, 2, [4, 3]),
        ];

        for (i, &(ix, iy, iz, b, walls)) in images.iter().enumerate() {
            self.image_paths[i] = self.compute_path(ix, iy, iz, b, walls);
        }
    }

    /// Process a single 4-channel multipole sample into `(left, right, room_pressure)`.
    /// Zero allocations; safe for real-time audio threads.
    #[inline]
    pub fn process_radiator_sample(&mut self, rad: Radiator4) -> (f32, f32, f32) {
        let cos_y = self.source.yaw.cos();
        let sin_y = self.source.yaw.sin();

        // 1. Mechanical stage-floor endpin/caster excitation adds low-end floor radiation
        let floor_exc = if self.source.endpin_coupling > 1e-4 {
            let mut sum = 0.0_f32;
            for m in &mut self.stage_modes {
                sum += m.tick(rad.w);
            }
            sum * self.source.endpin_coupling * 0.22
        } else {
            0.0
        };

        let w_in = rad.w + floor_exc;
        self.rad_delay_w.push(flush_denormal(w_in));
        self.rad_delay_x.push(flush_denormal(rad.x));
        self.rad_delay_y.push(flush_denormal(rad.y));
        self.rad_delay_z.push(flush_denormal(rad.z - floor_exc * 0.5));

        // 2. Direct path per microphone capsule (with distance delay, directivity, air LP & proximity)
        let mut dir_l = 0.0_f32;
        let mut dir_r = 0.0_f32;
        let dp = self.direct_path;
        for c in 0..self.num_capsules {
            let d = dp.delay_samps[c];
            let rw = self.rad_delay_w.read_cubic(d);
            let rx = self.rad_delay_x.read_cubic(d);
            let ry = self.rad_delay_y.read_cubic(d);
            let rz = self.rad_delay_z.read_cubic(d);
            let sig = Radiator4::new(rw, rx, ry, rz)
                .sample_direction(dp.dep_x, dp.dep_y, dp.dep_z, cos_y, sin_y);
            self.direct_lp[c] =
                flush_denormal(self.direct_lp[c] + dp.hf_coeff * (sig - self.direct_lp[c]));
            let mut s = self.direct_lp[c];
            if dp.proximity_gain > 1e-4 && c == 0 {
                // Smooth ~180 Hz LF shelf for near-field dipole proximity effect
                self.prox_lp = flush_denormal(self.prox_lp + 0.024 * (s - self.prox_lp));
            }
            if dp.proximity_gain > 1e-4 {
                s += self.prox_lp * dp.proximity_gain;
            }
            dir_l += s * dp.gain_l[c];
            dir_r += s * dp.gain_r[c];
        }

        // 3. 3D Image-Source Early Reflections (each samples its own departure angle!)
        let mut er_l = 0.0_f32;
        let mut er_r = 0.0_f32;
        for i in 0..NUM_IMAGES {
            let ip = self.image_paths[i];
            // Sample radiator at mean capsule delay for the reflection's directional departure,
            // then read per-capsule ITD offsets accurately.
            let mut refl_mono = 0.0_f32;
            for c in 0..self.num_capsules {
                let d = ip.delay_samps[c];
                let rw = self.rad_delay_w.read_cubic(d);
                let rx = self.rad_delay_x.read_cubic(d);
                let ry = self.rad_delay_y.read_cubic(d);
                let rz = self.rad_delay_z.read_cubic(d);
                let raw = Radiator4::new(rw, rx, ry, rz)
                    .sample_direction(ip.dep_x, ip.dep_y, ip.dep_z, cos_y, sin_y);
                let filt = if c == 0 {
                    self.image_lp[i] = flush_denormal(
                        self.image_lp[i] + ip.hf_coeff * (raw - self.image_lp[i]),
                    );
                    self.image_lp[i]
                } else {
                    // Use the filtered spectral tilt with the exact capsule ITD
                    raw * ip.hf_coeff + self.image_lp[i] * (1.0 - ip.hf_coeff)
                };
                er_l += filt * ip.gain_l[c];
                er_r += filt * ip.gain_r[c];
                refl_mono += filt;
            }
            let _ = refl_mono;
        }
        er_l *= 0.42;
        er_r *= 0.42;

        // 4. Discrete axial/tangential low-frequency room modes
        let modal_in = 0.5 * (dir_l + dir_r) + 0.35 * (er_l + er_r);
        let mut lf_modes = 0.0_f32;
        for m in &mut self.room_modes {
            lf_modes += m.tick(modal_in);
        }
        lf_modes *= 0.045;

        // 5. 8-Line Modulated Hadamard FDN Late Tail (Eyring/Sabine-coupled)
        let fdn_in_l = er_l + dir_l * 0.22 + lf_modes;
        let fdn_in_r = er_r + dir_r * 0.22 + lf_modes;
        let mut x = [0.0_f32; 8];
        for i in 0..8 {
            self.fdn_lfo_phase[i] += TAU * (0.23 + i as f32 * 0.071) / self.sr;
            if self.fdn_lfo_phase[i] >= TAU {
                self.fdn_lfo_phase[i] -= TAU;
            }
            let mod_s = 2.5 * self.fdn_lfo_phase[i].sin();
            let d = (STAGE_FDN_MS[i] * 0.001 * self.fdn_size_scale * self.sr + mod_s).max(8.0);
            let raw = self.fdn_delays[i].read_cubic(d);
            // Frequency-dependent wall damping
            self.fdn_damp[i] =
                flush_denormal(self.fdn_damp[i] + self.fdn_damp_coeff * (raw - self.fdn_damp[i]));
            // Gentle DC blocker inside FDN loop
            self.fdn_dc[i] = flush_denormal(self.fdn_dc[i] + 0.0015 * (self.fdn_damp[i] - self.fdn_dc[i]));
            x[i] = self.fdn_damp[i] - self.fdn_dc[i];
        }
        hadamard8_inplace(&mut x);
        for i in 0..8 {
            let inj = if i % 2 == 0 { fdn_in_l } else { fdn_in_r };
            self.fdn_delays[i].push(flush_denormal(x[i] * self.fdn_fb_base + inj * 0.30));
        }

        let late_l = (x[0] - x[2] + x[4] - x[6]) * 0.34;
        let late_r = (x[1] - x[3] + x[5] - x[7]) * 0.34;

        let mut out_l =
            dir_l * self.direct_gain + er_l * self.early_gain + (late_l + lf_modes) * self.late_gain;
        let mut out_r =
            dir_r * self.direct_gain + er_r * self.early_gain + (late_r + lf_modes) * self.late_gain;

        // Binaural contralateral head-shadow filtering when Binaural mic array is active
        if self.mic_kind == MicArrayKind::Binaural {
            self.head_lp_l = flush_denormal(self.head_lp_l + 0.18 * (out_r - self.head_lp_l));
            self.head_lp_r = flush_denormal(self.head_lp_r + 0.18 * (out_l - self.head_lp_r));
            out_l = out_l * 0.88 + self.head_lp_l * 0.12;
            out_r = out_r * 0.88 + self.head_lp_r * 0.12;
        }

        // 6. Band-limited room-pressure return for sympathetic bleed / acoustic feedback
        let raw_p = 0.5 * (er_l + er_r + late_l + late_r) * self.room_feedback_gain;
        self.pressure_lp = flush_denormal(self.pressure_lp + 0.22 * (raw_p - self.pressure_lp));
        self.pressure_hp = flush_denormal(self.pressure_hp + 0.008 * (self.pressure_lp - self.pressure_hp));
        self.last_room_pressure = flush_denormal(self.pressure_lp - self.pressure_hp);

        let _ = self.mix_sm.next();
        (flush_denormal(soft_ceiling(out_l)), flush_denormal(soft_ceiling(out_r)), self.last_room_pressure)
    }

    /// Process a block of 4-channel multipole frames into stereo `out_l`, `out_r`,
    /// optionally writing the room-pressure return bus into `room_pressure_out`.
    pub fn process_radiator_block(
        &mut self,
        w: &[f32],
        x: &[f32],
        y: &[f32],
        z: &[f32],
        out_l: &mut [f32],
        out_r: &mut [f32],
        mut room_pressure_out: Option<&mut [f32]>,
    ) {
        let n = w
            .len()
            .min(x.len())
            .min(y.len())
            .min(z.len())
            .min(out_l.len())
            .min(out_r.len());
        for i in 0..n {
            let (l, r, p) =
                self.process_radiator_sample(Radiator4::new(w[i], x[i], y[i], z[i]));
            out_l[i] = l;
            out_r[i] = r;
            if let Some(ref mut pout) = room_pressure_out {
                if i < pout.len() {
                    pout[i] = p;
                }
            }
        }
    }

    /// Process a stereo block in-place (converting stereo to a multipole approximation).
    pub fn process_stereo_inplace(&mut self, left: &mut [f32], right: &mut [f32]) {
        let n = left.len().min(right.len());
        for i in 0..n {
            let rad = Radiator4::from_stereo(left[i], right[i]);
            let (l, r, _) = self.process_radiator_sample(rad);
            left[i] = l;
            right[i] = r;
        }
    }
}

/// Hard passive upper bound on closed-loop sympathetic room-pressure return gain.
/// Guarantees closed-loop string/cabinet acoustic feedback can never run away.
pub const MAX_STAGE_LINK_FEEDBACK: f32 = 0.45;

/// Zero-allocation closed-loop 3D Acoustic Stage Link accepting 4-channel 1st-order
/// spherical harmonic [`Radiator4`] (`[W, X, Y, Z]`, matching PMS/SYMP) and returning
/// stereo room audio plus a passively guarded `room_pressure_out` (`<= 0.45`) for
/// sympathetic string bleed or cab-to-string acoustic feedback.
pub struct AcousticStageLink {
    stage: AcousticStage,
    feedback_gain: f32,
    last_pressure: f32,
}

impl AcousticStageLink {
    /// Create a new closed-loop 3D Acoustic Stage Link at sample rate `sr`.
    pub fn new(sr: f32) -> Self {
        Self {
            stage: AcousticStage::new(sr),
            feedback_gain: 0.35,
            last_pressure: 0.0,
        }
    }

    /// Set the closed-loop room-pressure return gain, strictly clamped to
    /// `0.0..=MAX_STAGE_LINK_FEEDBACK` (`<= 0.45`) for unconditional passivity.
    #[inline]
    pub fn set_feedback_gain(&mut self, gain: f32) {
        self.feedback_gain = if gain.is_finite() {
            gain.clamp(0.0, MAX_STAGE_LINK_FEEDBACK)
        } else {
            0.0
        };
    }

    /// Active clamped closed-loop feedback gain (`0.0..=0.45`).
    #[inline]
    pub fn feedback_gain(&self) -> f32 {
        self.feedback_gain
    }

    #[inline]
    pub fn set_room(&mut self, room: RoomGeometry) {
        self.stage.set_room(room);
    }

    #[inline]
    pub fn set_source_pose(&mut self, pose: StagePose) {
        self.stage.set_source_pose(pose);
    }

    #[inline]
    pub fn set_mic_array(&mut self, kind: MicArrayKind, x: f32, y: f32, z: f32) {
        self.stage.set_mic_array(kind, x, y, z);
    }

    #[inline]
    pub fn stage(&self) -> &AcousticStage {
        &self.stage
    }

    #[inline]
    pub fn stage_mut(&mut self) -> &mut AcousticStage {
        &mut self.stage
    }

    #[inline]
    pub fn last_room_pressure(&self) -> f32 {
        self.last_pressure
    }

    pub fn reset(&mut self) {
        self.stage.reset();
        self.last_pressure = 0.0;
    }

    /// Zero-allocation single-sample 4-channel multipole tick returning
    /// `(out_l, out_r, room_pressure_out)` with passive `<= 0.45` feedback bounding.
    #[inline]
    pub fn tick(&mut self, rad: Radiator4) -> (f32, f32, f32) {
        let (l, r, raw_p) = self.stage.process_radiator_sample(rad);
        let g = self.feedback_gain.clamp(0.0, MAX_STAGE_LINK_FEEDBACK);
        let guarded_p = if g <= 0.0 {
            0.0
        } else {
            flush_denormal(g * crate::dsp::fast_tanh(raw_p))
        };
        self.last_pressure = guarded_p;
        (l, r, guarded_p)
    }

    /// Zero-allocation block processing of 4-channel `(W, X, Y, Z)` spherical harmonic
    /// radiator buffers into stereo `(out_l, out_r)` and guarded `room_pressure_out`.
    pub fn process(
        &mut self,
        w: &[f32],
        x: &[f32],
        y: &[f32],
        z: &[f32],
        out_l: &mut [f32],
        out_r: &mut [f32],
        room_pressure_out: &mut [f32],
    ) {
        let n = w
            .len()
            .min(x.len())
            .min(y.len())
            .min(z.len())
            .min(out_l.len())
            .min(out_r.len())
            .min(room_pressure_out.len());
        for i in 0..n {
            let (l, r, p) = self.tick(Radiator4::new(w[i], x[i], y[i], z[i]));
            out_l[i] = l;
            out_r[i] = r;
            room_pressure_out[i] = p;
        }
    }

    /// Zero-allocation block processing of packed [`Radiator4`] frames.
    pub fn process_frames(
        &mut self,
        rads: &[Radiator4],
        out_l: &mut [f32],
        out_r: &mut [f32],
        room_pressure_out: &mut [f32],
    ) {
        let n = rads
            .len()
            .min(out_l.len())
            .min(out_r.len())
            .min(room_pressure_out.len());
        for i in 0..n {
            let (l, r, p) = self.tick(rads[i]);
            out_l[i] = l;
            out_r[i] = r;
            room_pressure_out[i] = p;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn radiator4_directional_sampling_respects_yaw_and_dipole() {
        // Pure front-facing dipole (+X)
        let rad = Radiator4::new(0.0, 1.0, 0.0, 0.0);
        // Facing +X (yaw=0): front (+1,0,0) -> +1.0, rear (-1,0,0) -> -1.0
        assert!((rad.sample_direction(1.0, 0.0, 0.0, 1.0, 0.0) - 1.0).abs() < 1e-6);
        assert!((rad.sample_direction(-1.0, 0.0, 0.0, 1.0, 0.0) + 1.0).abs() < 1e-6);
        // Rotated 90 deg (+Y): +Y is now instrument front -> +1.0
        assert!((rad.sample_direction(0.0, 1.0, 0.0, 0.0, 1.0) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn acoustic_stage_impulse_is_finite_and_decays_cleanly() {
        let sr = 48_000.0;
        let mut stage = AcousticStage::new(sr);
        stage.set_room(RoomGeometry::warm_chamber());
        stage.set_source_pose(StagePose {
            x: 2.5,
            y: -1.0,
            z: 1.1,
            yaw: 0.25,
            endpin_coupling: 0.5,
        });
        stage.set_mic_array(MicArrayKind::DeccaTree, 5.5, 0.0, 2.2);

        let n = 48_000;
        let mut peak = 0.0_f32;
        let mut early_energy = 0.0_f32;
        let mut tail_energy = 0.0_f32;
        let mut pressure_energy = 0.0_f32;

        for i in 0..n {
            let rad = if i == 0 {
                Radiator4::new(1.0, 0.5, 0.2, 0.4)
            } else {
                Radiator4::default()
            };
            let (l, r, p) = stage.process_radiator_sample(rad);
            assert!(l.is_finite() && r.is_finite() && p.is_finite());
            peak = peak.max(l.abs()).max(r.abs());
            if i < 4800 {
                early_energy += l * l + r * r;
            } else if i > 40_000 {
                tail_energy += l * l + r * r;
            }
            pressure_energy += p * p;
        }
        assert!(peak > 0.05 && peak < 4.0, "unexpected peak {peak}");
        assert!(early_energy > tail_energy * 2.0, "tail did not decay");
        assert!(pressure_energy > 1e-6, "room pressure bus stayed silent");
    }

    fn tail_energy(stage: &mut AcousticStage) -> f32 {
        let mut e = 0.0;
        for i in 0..96_000 {
            let v = if i == 0 { 1.0 } else { 0.0 };
            let (l, r, _) = stage.process_radiator_sample(Radiator4::new(v, 0.0, 0.0, 0.0));
            assert!(l.is_finite() && r.is_finite());
            if i > 24_000 {
                e += l * l + r * r;
            }
        }
        e
    }

    #[test]
    fn per_surface_materials_and_bounce_change_the_room() {
        let mut stone = AcousticStage::new(48_000.0);
        stone.set_room(RoomGeometry::cathedral());
        let rt_stone = stone.rt60();
        let mut foam = AcousticStage::new(48_000.0);
        foam.set_room(RoomGeometry::cathedral());
        for s in 0..6 {
            foam.set_surface_absorption(s, 0.6, 0.85, 0.95);
        }
        assert!(foam.rt60() < rt_stone * 0.3, "foam {} vs stone {}", foam.rt60(), rt_stone);
        assert!(tail_energy(&mut stone) > 20.0 * tail_energy(&mut foam));

        let mut weak = AcousticStage::new(48_000.0);
        weak.set_room(RoomGeometry::default());
        let base = weak.rt60();
        weak.set_bounce(0.5);
        assert!(weak.rt60() < base * 0.5);
        weak.set_bounce(1.25);
        assert!(weak.rt60() > base);
    }

    #[test]
    fn acoustic_stage_all_mic_arrays_and_materials_stable() {
        for mat_idx in 0..5 {
            for mic_idx in 0..6 {
                let mut stage = AcousticStage::new(48_000.0);
                let mut room = RoomGeometry::default();
                room.material = RoomMaterial::from_index(mat_idx);
                stage.set_room(room);
                stage.set_mic_array(MicArrayKind::from_index(mic_idx), 6.0, 0.0, 2.0);
                let mut l = [0.0_f32; 256];
                let mut r = [0.0_f32; 256];
                l[0] = 0.8;
                r[0] = 0.7;
                stage.process_stereo_inplace(&mut l, &mut r);
                assert!(l.iter().chain(r.iter()).all(|x| x.is_finite()));
            }
        }
    }

    #[test]
    fn acoustic_stage_link_dipole_imaging_and_closed_loop_stability() {
        let sr = 48_000.0_f32;
        let mut link = AcousticStageLink::new(sr);
        link.set_room(RoomGeometry::warm_chamber());
        link.set_source_pose(StagePose {
            x: 2.5,
            y: -1.4, // off-axis left
            z: 1.2,
            yaw: 0.35,
            endpin_coupling: 0.5,
        });
        link.set_mic_array(MicArrayKind::Ortf, 5.2, 0.0, 2.0);

        // Passive feedback guard strictly clamps excessive requests to <= 0.45
        link.set_feedback_gain(5.0);
        assert!((link.feedback_gain() - MAX_STAGE_LINK_FEEDBACK).abs() < 1e-6);

        // 1. Dipole / cardioid Radiator4 produces distinct L vs R stereo imaging
        let mut w = [0.0_f32; 512];
        let mut x = [0.0_f32; 512];
        let mut y = [0.0_f32; 512];
        let mut z = [0.0_f32; 512];
        let mut out_l = [0.0_f32; 512];
        let mut out_r = [0.0_f32; 512];
        let mut press = [0.0_f32; 512];
        for i in 0..512 {
            let s = 0.5 * (2.0 * core::f32::consts::PI * 440.0 * i as f32 / sr).sin();
            w[i] = s * 0.5;
            x[i] = s * 0.6;
            y[i] = s * 0.8; // strong lateral dipole component
            z[i] = s * 0.2;
        }
        link.process(&w, &x, &y, &z, &mut out_l, &mut out_r, &mut press);
        let diff_rms = (out_l
            .iter()
            .zip(out_r.iter())
            .map(|(l, r)| (l - r) * (l - r))
            .sum::<f32>()
            / 512.0)
            .sqrt();
        assert!(
            diff_rms > 0.01,
            "expected distinct stereo imaging for off-axis dipole Radiator4, got diff_rms={diff_rms}"
        );

        // 2. Closed-loop sympathetic feedback over 10,000 samples stays non-zero, finite,
        //    strictly bounded (<= 0.45), and never runs away!
        link.reset();
        let mut fb_p = 0.0_f32;
        let mut peak_p = 0.0_f32;
        let mut peak_audio = 0.0_f32;
        let mut tail_p = 0.0_f32;
        for i in 0..10_000usize {
            let excite = if i < 64 {
                0.8 * (2.0 * core::f32::consts::PI * 220.0 * i as f32 / sr).sin()
            } else {
                0.0
            };
            let rad = Radiator4::new(excite + fb_p, excite * 0.5, excite * 0.3, excite * 0.2);
            let (l, r, p) = link.tick(rad);
            assert!(l.is_finite() && r.is_finite() && p.is_finite());
            fb_p = p;
            peak_p = peak_p.max(p.abs());
            peak_audio = peak_audio.max(l.abs()).max(r.abs());
            if i >= 9_000 {
                tail_p = tail_p.max(p.abs());
            }
        }
        assert!(peak_p > 1e-4, "expected non-zero room_pressure_out, got {peak_p}");
        assert!(
            peak_p <= MAX_STAGE_LINK_FEEDBACK + 1e-5,
            "room_pressure_out exceeded passive guard: {peak_p}"
        );
        assert!(peak_audio < 4.0, "closed-loop audio exceeded safe bound: {peak_audio}");
        assert!(
            tail_p < peak_p,
            "closed-loop feedback should decay passively instead of running away (tail={tail_p}, peak={peak_p})"
        );
    }
}
