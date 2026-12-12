//! Bowed, plucked and struck string: a two-segment travelling-wave model with a
//! hysteretic stick-slip junction (McIntyre, Schumacher & Woodhouse 1983), a
//! torsional admittance at the bow and per-period string losses, at 2x oversampling.

use crate::dsp::{midi_to_hz, Allpass1, Biquad, Decimator2x, DelayLine, OnePole, PinkNoise, Rng, TWO_PI};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InstrumentKind {
    Violin,
    Viola,
    Cello,
    Bass,
}

impl InstrumentKind {
    pub fn from_name(s: &str) -> Self {
        match s.to_lowercase().as_str() {
            "viola" => Self::Viola,
            "cello" => Self::Cello,
            "bass" | "double_bass" | "double-bass" | "contrabass" => Self::Bass,
            _ => Self::Violin,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Violin => "violin",
            Self::Viola => "viola",
            Self::Cello => "cello",
            Self::Bass => "bass",
        }
    }

    /// Open string MIDI notes (lowest to highest).
    pub fn open_midi(self) -> [f64; 4] {
        match self {
            Self::Violin => [55.0, 62.0, 69.0, 76.0], // G3, D4, A4, E5
            Self::Viola => [48.0, 55.0, 62.0, 69.0],  // C3, G3, D4, A4
            Self::Cello => [36.0, 43.0, 50.0, 57.0],  // C2, G2, D3, A3
            Self::Bass => [28.0, 33.0, 38.0, 43.0],   // E1, A1, D2, G2
        }
    }

    pub fn body_scale(self) -> f64 {
        match self {
            Self::Violin => 1.00,
            Self::Viola => 0.84,
            Self::Cello => 0.38,
            Self::Bass => 0.24,
        }
    }

    pub fn air_hp_hz(self) -> f64 {
        match self {
            // Fitted against 0-click 9-note SWAM Solo Strings captures
            Self::Violin => 285.0,
            Self::Viola => 195.0,
            Self::Cello => 70.0,
            Self::Bass => 28.0,
        }
    }

    /// Wave impedance of the four strings relative to the top string.
    pub fn string_impedance(self) -> [f64; 4] {
        let db: [f64; 4] = match self {
            Self::Violin => [5.5, 3.5, 2.0, 0.0],
            Self::Viola => [5.5, 3.5, 2.0, 0.0],
            Self::Cello => [5.5, 3.5, 2.0, 0.0],
            Self::Bass => [5.5, 3.5, 2.0, 0.0],
        };
        db.map(|x| 10f64.powf(x / 20.0))
    }

    /// Intonation habit of the reference players: the low strings sit a few cents
    /// high and the upper positions a few cents low (the flattening of a heavily
    /// bowed short string), within +-3.5 cents.
    pub fn intonation_cents(self, note: f64) -> f64 {
        let (c, mid, w) = match self {
            Self::Violin => return 0.0,
            Self::Viola => (3.0, 58.0, 6.0),
            Self::Cello => (3.5, 55.0, 9.0),
            Self::Bass => (3.5, 48.0, 8.0),
        };
        -c * ((note - mid) / w).tanh()
    }

    /// Main air/wood resonance that can wolf against the string.
    pub fn wolf_hz(self) -> f64 {
        match self {
            Self::Violin => 466.0,
            Self::Viola => 311.0,
            Self::Cello => 185.0,
            Self::Bass => 98.0,
        }
    }

    pub fn default_section_players(self) -> usize {
        match self {
            Self::Violin => 8,
            Self::Viola => 6,
            Self::Cello => 5,
            Self::Bass => 4,
        }
    }

    /// (loop_fc_scale, attack_time_scale, rosin_bp_hz)
    pub fn string_family_physics(self) -> (f64, f64, f64) {
        match self {
            Self::Violin => (1.00, 1.00, 2400.0),
            Self::Viola => (0.86, 1.15, 1950.0),
            Self::Cello => (0.60, 1.45, 1350.0),
            Self::Bass => (0.44, 1.75, 950.0),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Articulation {
    Arco,
    Spiccato,
    Pizzicato,
    /// Struck with the wood of the bow.
    ColLegno,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BowLift {
    /// Bow lifts off the string on note-off: string rings freely into the body/hall.
    OffString,
    /// Bow stays resting on the string on note-off: crisp damped stop.
    OnString,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HarmonicsMode {
    Off,
    /// Light finger at 1/2 of the string: octave flageolet.
    Octave,
    /// Light finger at 1/3: octave + fifth.
    Twelfth,
    /// Light finger at 1/4: double octave.
    DoubleOctave,
}

impl HarmonicsMode {
    pub fn multiple(self) -> f64 {
        match self {
            Self::Off => 1.0,
            Self::Octave => 2.0,
            Self::Twelfth => 3.0,
            Self::DoubleOctave => 4.0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MicroTuningPreset {
    Equal,
    JustMajor,
    Pythagorean,
    MaqamRast,
    MaqamBayati,
    MaqamHijaz,
}

impl MicroTuningPreset {
    /// Returns 12-note per-pitch-class cent offsets (C=0 .. B=11).
    pub fn cents(self) -> [f64; 12] {
        match self {
            Self::Equal => [0.0; 12],
            Self::JustMajor => [0.0, -29.3, 3.9, 15.6, -13.7, -2.0, -9.8, 2.0, 13.7, -15.6, 17.6, -11.7],
            Self::Pythagorean => [0.0, -9.8, 3.9, -5.9, 7.8, -2.0, 11.7, 2.0, -7.8, 5.9, -3.9, 9.8],
            // Rast on C: E and B half-flat.
            Self::MaqamRast => [0.0, 0.0, 0.0, 0.0, -50.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -50.0],
            // Bayati on D (D E-half-flat F G A Bb C): only the second degree moves.
            Self::MaqamBayati => [0.0, 0.0, 0.0, 0.0, -50.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            // Augmented second flavor (Db slightly low, F# slightly high)
            Self::MaqamHijaz => [0.0, -12.0, 0.0, 0.0, -14.0, 0.0, 0.0, 0.0, -12.0, 0.0, 0.0, -14.0],
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ViolinParams {
    /// Expression / bow speed [0.0..1.0]
    pub expression: f64,
    /// Bow normal force [0.0..1.0]; 0.5 rides the middle of the Schelleng wedge.
    pub bow_pressure: f64,
    /// Bow position as a fraction of the sounding length from the bridge
    /// (~0.04 sul ponticello, ~0.11 ordinario, ~0.22 sul tasto)
    pub bow_position: f64,
    /// String brightness [0.0..1.0]: how far up the harmonics the Helmholtz corner stays sharp.
    pub brightness: f64,
    /// Low-mid body fullness [0.0..1.0]
    pub fullness: f64,
    /// Vibrato rate in Hz
    pub vibrato_rate: f64,
    /// Vibrato depth in cents (0..50)
    pub vibrato_depth: f64,
    /// Seconds for the vibrato to open up after a note starts.
    pub vibrato_onset: f64,
    /// Tremolo (rapid bow reversals) depth [0.0..1.0]
    pub tremolo_depth: f64,
    /// Tremolo rate in Hz
    pub tremolo_rate: f64,
    /// Portamento / legato glide time in ms
    pub portamento_ms: f64,
    /// Sordino: mass added to the bridge [0.0..1.0] (rubber mute .. heavy practice mute)
    pub sordino: f64,
    /// Rosin / bow-hair noise amount [0.0..1.0]
    pub bow_noise: f64,
    /// Unsteadiness of the bow arm: slow random speed, force and position [0.0..1.0]
    pub bow_unsteady: f64,
    /// Noise of the hair catching the string at onsets and bow changes [0.0..1.0]
    pub bow_catch: f64,
    /// Attack character [0.0..1.0]: 0 = slow and soft, 0.5 = reference, 1 = fast, biting consonant.
    pub attack: f64,
    /// How much key velocity above the expression level accents the start [0.0..1.0]
    pub accent: f64,
    /// Thrown bow [0.0..1.0]: 0 = on the string, 1 = the hair leaves after 60 ms (spiccato).
    pub bounce: f64,
    /// Left-hand finger firmness [0.0..1.0]: soft finger pads damp a stopped string.
    pub finger_damping: f64,
    /// Sympathetic open-string resonance mix [0.0..1.0]
    pub sympathetic: f64,
    /// Hall / stage ambience amount [0.0..1.0]
    pub ambience: f64,
    /// Room size [0.35..1.5]
    pub room_size: f64,
    /// 2D room stage: source azimuth angle [-1.0 left .. +1.0 right]
    pub source_angle: f64,
    /// 2D room stage: source distance [0.0 close .. 1.0 far]
    pub source_distance: f64,
    /// 2D room stage: stereo mic spread [0.0 mono .. 1.0 wide]
    pub mic_spread: f64,
    /// Divisi anti-phasing allpass decorrelation [0.0..1.0]
    pub divisi_anti_phase: f64,
    /// Manual bowing mode: continuous bow position `manual_bow_pos` drives bow velocity via dv/dt
    pub manual_bowing: bool,
    /// Continuous bow position [0.0..1.0] when `manual_bowing` is enabled
    pub manual_bow_pos: f64,
    /// Alternate fingering string shift (0 = auto, +1 = one string lower, higher position)
    pub alt_fingering: i8,
    /// Concert A reference pitch in Hz (440.0 standard, 432.0 supported)
    pub tuning_hz: f64,
    /// Live pitch bend in semitones (e.g. -2.0 .. +2.0)
    pub pitch_bend: f64,
    /// 12-note per-pitch-class microtuning offsets in cents (C=0 .. B=11)
    pub micro_tuning_cents: [f64; 12],
    /// Bow lift behavior on note-off (OffString vs OnString)
    pub bow_lift: BowLift,
    /// Natural/artificial harmonics mode
    pub harmonics: HarmonicsMode,
    /// Bypass modal body and output raw bridge force (for body-fitter calibration)
    pub raw_bridge: bool,
    /// Master output volume
    pub volume: f64,
    /// Articulation mode
    pub articulation: Articulation,
}

impl Default for ViolinParams {
    fn default() -> Self {
        Self {
            expression: 0.72,
            bow_pressure: 0.5,
            bow_position: 0.11,
            brightness: 0.5,
            fullness: 0.50,
            vibrato_rate: 5.5,
            vibrato_depth: 0.0,
            vibrato_onset: 0.12,
            tremolo_depth: 0.0,
            tremolo_rate: 12.2,
            portamento_ms: 45.0,
            sordino: 0.0,
            bow_noise: 0.5,
            bow_unsteady: 0.25,
            bow_catch: 0.5,
            attack: 0.5,
            accent: 0.5,
            bounce: 0.0,
            finger_damping: 0.5,
            sympathetic: 0.5,
            ambience: 0.50,
            room_size: 0.85,
            source_angle: 0.0,
            source_distance: 0.30,
            mic_spread: 0.70,
            divisi_anti_phase: 0.0,
            manual_bowing: false,
            manual_bow_pos: 0.5,
            alt_fingering: 0,
            tuning_hz: 440.0,
            pitch_bend: 0.0,
            micro_tuning_cents: [0.0; 12],
            bow_lift: BowLift::OffString,
            harmonics: HarmonicsMode::Off,
            raw_bridge: false,
            volume: 1.0,
            articulation: Articulation::Arco,
        }
    }
}

/// Which of the four strings a note is stopped on (0 = lowest).
pub(crate) fn string_for(kind: InstrumentKind, midi_note: f64, alt_fingering: i8) -> usize {
    let open = kind.open_midi();
    let base = (0..4).rev().find(|&i| midi_note >= open[i] - 0.5).unwrap_or(0) as i32;
    (base - alt_fingering as i32).clamp(0, 3) as usize
}

/// What ageing does to one string and the bow hair that plays it (all zero when mint).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StringWear {
    /// Pegs that have slipped: cents, per string.
    pub detune: [f64; 4],
    /// False (unevenly worn) strings: 0..1 pitch instability and stiffness.
    pub falseness: f64,
    /// Dead strings: extra damping of the Helmholtz corner and ring, 0..1.
    pub dead: f64,
    /// Bald, unevenly rosined hair: grip lost in patches along the bow, 0..1.
    pub bald: f64,
    /// Rosin dust and loose hairs: slip noise, 0..1.
    pub hiss: f64,
    /// Wolf: how strongly the main body resonance moves the bridge under the string, 0..1.
    pub wolf: f64,
}

/// Per-instrument string, bow-arm and stage constants (fitted on the non-held-out
/// reference clips; see `Voicing` for the meaning and units of each column).
// VOICING-TABLE-BEGIN
const VOICINGS: [[f64; 14]; 8] = [
    [0.025, 0.06, 0.85, 3.4, 0.02, 14.0, 0.07, 3.0, 0.7, 2.6, 0.7, 0.25, 0.004, 0.0], // solo_violin
    [0.04, 0.03, 0.5, 2.5, 0.03, 14.0, 0.15, 1.0, 0.7, 2.2, 0.7, 0.35, 0.004, 1.0], // solo_viola
    [0.04, 0.04, 0.8, 3.0, 0.03, 14.0, 0.03, 0.3, 0.7, 1.25, 0.7, 0.35, 0.004, 0.0], // solo_cello
    [0.025, 0.07, 0.5, 4.0, 0.03, 14.0, 0.012, 0.3, 0.3, 1.25, 0.7, 0.35, 0.004, 8.0], // solo_bass
    [0.04, 0.07, 0.8, 2.5, 0.03, 14.0, 0.15, 0.0, 1.5, 2.2, 0.7, 0.2, 0.004, 0.0], // sec_violin
    [0.04, 0.07, 0.8, 3.4, 0.03, 14.0, 0.15, 0.0, 1.5, 2.2, 0.7, 0.35, 0.004, 0.0], // sec_viola
    [0.04, 0.07, 0.8, 3.0, 0.03, 14.0, 0.03, 0.3, 1.5, 1.25, 0.7, 0.7, 0.004, 0.0], // sec_cello
    [0.06, 0.07, 0.8, 4.0, 0.03, 14.0, 0.008, 0.3, 1.5, 2.2, 0.7, 0.6, 0.004, 0.0], // sec_bass
];
// VOICING-TABLE-END

#[derive(Clone, Copy)]
pub(crate) struct Voicing {
    /// Bow-speed attack time constant at the reference pitch, seconds.
    pub atk_tau: f64,
    /// Bow-speed decay after note-off, seconds.
    pub rel_tau: f64,
    /// Fraction of full speed at which the decelerating bow leaves the string.
    pub lift_at: f64,
    /// Free-decay rate: dB per second = `loss_r0` * sqrt(f0).
    pub loss_r0: f64,
    /// Extra loss of a finger-stopped string, dB per period.
    pub finger_db: f64,
    /// Harmonic number of the corner-rounding lowpass.
    pub corner: f64,
    /// Hair hiss level.
    pub noise: f64,
    /// Extra bow force before the string first lets go (onset "bite").
    pub bite: f64,
    /// Room: reverberant level, size, high-frequency damping, first reflections.
    pub room: f64,
    pub room_size: f64,
    pub room_damping: f64,
    pub early: f64,
    /// Bridge-to-open-strings coupling.
    pub symp: f64,
    /// dB taken out of the string by the hair as the bow comes to rest and leaves.
    pub hold: f64,
}

impl Voicing {
    pub fn of(kind: InstrumentKind, section: bool) -> Self {
        let row = VOICINGS[kind as usize + if section { 4 } else { 0 }];
        let v = |i: usize, _slot: usize| row[i];
        Self {
            atk_tau: v(0, 20),
            rel_tau: v(1, 21),
            lift_at: v(2, 22),
            loss_r0: v(3, 23),
            finger_db: v(4, 24),
            corner: v(5, 25),
            noise: v(6, 26),
            bite: v(7, 27),
            room: v(8, 30),
            room_size: v(9, 31),
            room_damping: v(10, 32),
            early: v(11, 33),
            symp: v(12, 34),
            hold: v(13, 35),
        }
    }
}

/// Slowly wandering random value in [-1, 1] (bow arm, intonation).
#[derive(Clone)]
struct Wander {
    rng: Rng,
    v: f64,
    target: f64,
    left: f64,
}

impl Wander {
    fn new(seed: u64) -> Self {
        Self { rng: Rng::new(seed), v: 0.0, target: 0.0, left: 0.0 }
    }
    #[inline]
    fn next(&mut self, dt: f64, hz: f64) -> f64 {
        self.left -= dt;
        if self.left <= 0.0 {
            self.target = self.rng.next_bipolar();
            self.left = (0.5 + self.rng.next_unipolar()) / hz;
        }
        self.v += (self.target - self.v) * (dt * hz * 3.0).min(1.0);
        self.v
    }
}

/// One string running at 2x oversampling.
///
/// Two travelling-wave segments (bow-bridge, bow-nut) meet at a hysteretic
/// stick-slip junction. Round-trip losses are defined *per period* (a lowpass
/// whose corner is a harmonic number and a flat loss in dB per period), so the
/// Helmholtz corner has the same shape on every note and the free decay after
/// the bow lifts follows the measured dB/s of a real string.
pub struct BowedString {
    kind: InstrumentKind,
    voicing: Voicing,
    fs_os: f64,

    delay_b: DelayLine, // bow -> bridge -> bow
    delay_n: DelayLine, // bow -> nut/finger -> bow
    lp_bridge: OnePole,
    disp_nut: Allpass1,
    disp_nut2: Allpass1,
    wolf: Biquad,

    noise: PinkNoise,
    hiss_rng: Rng,
    noise_lp: OnePole,
    tick_lp: OnePole,
    decimator: Decimator2x,

    sticking: bool,
    slip_sign: f64,
    d_prev: f64,
    tors_x: f64,
    tors_y: f64,

    active: bool,
    releasing: bool,
    lifted: bool,
    plucked: bool,
    note: f64,
    target_note: f64,
    velocity: f64,
    release_velocity: f64,
    release_age: f64,
    bow_dir: f64,
    string: usize,

    bow_env: f64,
    pres_env: f64,
    atk_rate: f64,
    start_delay: usize,
    age: f64,
    strike: f64,

    rebow_timer: f64,
    rebow_dur: f64,
    rebow_from_dir: f64,

    vib_phase: f64,
    vib_wander_phase: f64,
    vib_env: f64,
    trem_phase: f64,
    drift_phase: f64,
    drift_rate: f64,
    drift_depth_cents: f64,
    detune_cents: f64,
    pos_offset: f64,
    pressure_offset: f64,
    arm: [Wander; 3],
    patch: Wander,

    catch_env: f64,
    finger_env: f64,
    legato_dip: f64,

    manual_pos_smooth: f64,
    manual_pos_prev: f64,
    porta_coeff: f64,

    /// Per-note controls (MPE): pitch offset in semitones, extra bow force, bow position offset.
    pub bend_st: f64,
    pub pressure_add: f64,
    pub position_add: f64,
    wear: StringWear,
    habit: f64,

    // control-rate targets and their audio-rate smoothed values
    ctrl: u32,
    d_t: f64,
    d: f64,
    beta_t: f64,
    beta: f64,
    vb_t: f64,
    vb: f64,
    fb_t: f64,
    fb: f64,
    g_b: f64,
    out_gain_t: f64,
    out_gain: f64,
    noise_amt: f64,
    hiss_gain: f64,
    v0: f64,
    tors_rho: f64,
    tors_a: f64,
    wolf_amt: f64,
    f_soft: f64,
    soft_a: f64,
    kc: f64,
    slips: u32,
    clock: f64,
    first_rel: f64,
    last_rel: f64,
    n_rel: u32,
    iv_sq: f64,
    target_sum: f64,
    target_n: f64,
    lag_trim: f64,
    since_release: f64,
    span: f64,
    force_trim: f64,

    energy: f64,
}

const MU_S: f64 = 0.8;
const MU_D: f64 = 0.3;
const CTRL: u32 = 16;
/// Bow speed (wave units) at full expression.
const V_MAX: f64 = 0.25;
/// Share of the Schelleng maximum bow force at `bow_pressure` = 0.5.
const KAPPA: f64 = 0.5;
/// Torsional / transverse admittance ratio and where the twist stops being a spring.
const TORSION: f64 = 0.4;
const TORSION_CORNER: f64 = 3.0;
/// Width of the friction curve's falling part, relative to bow speed.
const V0_REL: f64 = 0.3;
/// The stick-slip corner is launched on the sample grid about a third of a sample late.
const JUNCTION_LAG: f64 = 0.2;

/// SWAM-style expression law: bow speed is linear in CC11 above a dead zone.
#[inline]
pub(crate) fn expression_to_speed(e: f64) -> f64 {
    let x = (e.clamp(0.0, 1.0) - 0.18) / 0.82;
    0.5 * (x + (x * x + 0.002).sqrt())
}

impl BowedString {
    pub fn new(kind: InstrumentKind, fs_out: f64, seed: u64) -> Self {
        let fs_os = fs_out * 2.0;
        let max_delay = (fs_os / 22.0) as usize + 32;
        let mut noise_lp = OnePole::new();
        noise_lp.set_cutoff(fs_os, 3000.0);
        let mut tick_lp = OnePole::new();
        tick_lp.set_cutoff(fs_os, 1800.0);
        Self {
            kind,
            voicing: Voicing::of(kind, false),
            fs_os,
            delay_b: DelayLine::new(max_delay),
            delay_n: DelayLine::new(max_delay),
            lp_bridge: OnePole::new(),
            disp_nut: Allpass1::new(0.0),
            disp_nut2: Allpass1::new(0.0),
            wolf: Biquad::bandpass_peak(fs_os, kind.wolf_hz(), 22.0),
            noise: PinkNoise::new(seed),
            hiss_rng: Rng::new(seed ^ 0xB0B0),
            noise_lp,
            tick_lp,
            decimator: Decimator2x::new(fs_os),
            sticking: true,
            slip_sign: 0.0,
            d_prev: 0.0,
            tors_x: 0.0,
            tors_y: 0.0,
            active: false,
            releasing: false,
            lifted: false,
            plucked: false,
            note: 69.0,
            target_note: 69.0,
            velocity: 0.8,
            release_velocity: 0.5,
            release_age: 0.0,
            bow_dir: 1.0,
            string: 2,
            bow_env: 0.0,
            pres_env: 0.0,
            atk_rate: 1.0,
            start_delay: 0,
            age: 0.0,
            strike: 0.0,
            rebow_timer: 0.0,
            rebow_dur: 0.055,
            rebow_from_dir: 1.0,
            vib_phase: 0.0,
            vib_wander_phase: (seed as f64 * 0.6180339887) % TWO_PI,
            vib_env: 0.0,
            trem_phase: (seed as f64 * 0.7548776662) % TWO_PI,
            drift_phase: 0.0,
            drift_rate: 0.19,
            drift_depth_cents: 0.0,
            detune_cents: 0.0,
            pos_offset: 0.0,
            pressure_offset: 0.0,
            arm: [Wander::new(seed ^ 0x51), Wander::new(seed ^ 0xA2), Wander::new(seed ^ 0xF3)],
            patch: Wander::new(seed ^ 0x1234_5678),
            catch_env: 0.0,
            finger_env: 0.0,
            legato_dip: 0.0,
            manual_pos_smooth: 0.5,
            manual_pos_prev: 0.5,
            porta_coeff: 1.0,
            bend_st: 0.0,
            pressure_add: 0.0,
            position_add: 0.0,
            wear: StringWear::default(),
            habit: 1.0,
            ctrl: 0,
            d_t: fs_os / 440.0,
            d: fs_os / 440.0,
            beta_t: 0.1,
            beta: 0.1,
            vb_t: 0.0,
            vb: 0.0,
            fb_t: 0.0,
            fb: 0.0,
            g_b: 0.99,
            out_gain_t: 1.0,
            out_gain: 1.0,
            noise_amt: 0.0,
            hiss_gain: 0.0,
            v0: 0.05,
            tors_rho: TORSION,
            tors_a: 0.9,
            wolf_amt: 0.0,
            f_soft: 0.0,
            soft_a: 1.0,
            kc: 14.0,
            slips: 0,
            clock: 0.0,
            first_rel: 0.0,
            last_rel: 0.0,
            n_rel: 0,
            iv_sq: 0.0,
            target_sum: 0.0,
            target_n: 0.0,
            lag_trim: 0.0,
            since_release: 0.0,
            span: 0.0,
            force_trim: 1.0,
            energy: 0.0,
        }
    }

    /// Age this string and the hair that plays it.
    pub fn set_wear(&mut self, w: StringWear) {
        self.wear = w;
        // the bridge is not rigid at the main body resonance (wolf)
        self.wolf.set_coeffs_from(Biquad::bandpass_peak(self.fs_os, self.kind.wolf_hz(), 22.0));
    }

    /// A member of a section is voiced against the section reference.
    pub(crate) fn set_section(&mut self, section: bool) {
        self.voicing = Voicing::of(self.kind, section);
        // many players average their habits out
        self.habit = if section { 0.5 } else { 1.0 };
    }

    pub fn is_active(&self) -> bool {
        self.active
    }

    /// Still being bowed or held (not in its release).
    pub fn is_held(&self) -> bool {
        self.active && !self.releasing
    }

    pub fn set_humanize(
        &mut self,
        detune_cents: f64,
        pos_offset: f64,
        pressure_offset: f64,
        vib_phase: f64,
        drift_rate: f64,
        drift_depth_cents: f64,
    ) {
        self.detune_cents = detune_cents;
        self.pos_offset = pos_offset;
        self.pressure_offset = pressure_offset;
        self.vib_phase = vib_phase % TWO_PI;
        self.drift_rate = drift_rate;
        self.drift_depth_cents = drift_depth_cents;
    }

    pub(crate) fn humanize_state(&self) -> (f64, f64, f64, f64, f64) {
        (self.pos_offset, self.pressure_offset, self.vib_phase, self.drift_rate, self.drift_depth_cents)
    }

    /// The bow, already moving, lands on this string (legato string crossing).
    pub fn note_on_crossing(&mut self, note: f64, velocity: f64, p: &ViolinParams, start_delay_out: usize) {
        let dir = self.bow_dir;
        self.note_on(note, velocity, p, start_delay_out);
        self.bow_dir = dir;
        self.atk_rate = (self.atk_rate * 2.5).min(1.0);
        self.catch_env *= 0.4;
        self.age = 1.0; // no accent inside a slur
    }

    fn porta(&self, ms: f64) -> f64 {
        1.0 - (-(CTRL as f64) / ((ms.max(1.0) * 0.001) * self.fs_os)).exp()
    }

    fn clear(&mut self) {
        self.delay_b.clear();
        self.delay_n.clear();
        self.lp_bridge.reset();
        self.disp_nut.reset();
        self.wolf.reset();
        self.bow_env = 0.0;
        self.pres_env = 0.0;
        self.vb = 0.0;
        self.fb = 0.0;
        self.sticking = true;
        self.slip_sign = 0.0;
        self.tors_x = 0.0;
        self.tors_y = 0.0;
        self.f_soft = 0.0;
        self.d_prev = 0.0;
        self.energy = 0.0;
        self.vib_env = 0.0;
    }

    /// Silence at once (panic).
    pub fn kill(&mut self) {
        self.clear();
        self.decimator.reset();
        self.active = false;
        self.releasing = false;
    }

    pub fn note_on(&mut self, note: f64, velocity: f64, p: &ViolinParams, start_delay_out: usize) {
        let struck = matches!(p.articulation, Articulation::Pizzicato | Articulation::ColLegno);
        let fresh = !self.active;
        if fresh {
            self.clear();
            self.decimator.reset();
            self.note = note;
        } else if struck || (note - self.note).abs() > 0.01 {
            // A string that is still ringing is stopped by the finger or the new
            // stroke: keep the waves (no click), move the pitch.
            self.note = note;
        }
        self.active = true;
        self.releasing = false;
        self.lifted = false;
        self.plucked = struck;
        self.target_note = note;
        self.velocity = velocity.clamp(0.02, 1.0);
        self.start_delay = start_delay_out;
        self.age = 0.0;
        self.force_trim = 1.0;
        self.slips = 0;
        self.span = 0.0;
        self.n_rel = 0;
        self.iv_sq = 0.0;
        self.target_sum = 0.0;
        self.target_n = 0.0;
        if fresh {
            self.lag_trim = 0.0;
        }
        self.porta_coeff = self.porta(p.portamento_ms);
        self.string = string_for(self.kind, note, p.alt_fingering);
        self.bow_dir = if p.articulation == Articulation::Arco { -self.bow_dir } else { self.bow_dir };

        // Attack: bow speed approaches its target exponentially; low strings and
        // soft key strikes are slower (measured -3 dB times, 30-110 ms).
        let f_rel = midi_to_hz(note) / midi_to_hz(self.kind.open_midi()[2]);
        let character = 4f64.powf(0.5 - p.attack.clamp(0.0, 1.0));
        let attack_sec = self.voicing.atk_tau * f_rel.powf(-0.2) * (1.0 + 0.6 * (0.79 - self.velocity).max(0.0)) * character;
        self.atk_rate = (CTRL as f64 / (attack_sec.max(0.002) * self.fs_os)).min(1.0);
        self.ctrl = 0;
        self.control_tick(p);
        if fresh {
            self.d = self.d_t;
            self.beta = self.beta_t;
            self.out_gain = self.out_gain_t;
        }
        self.catch_env = 0.55 + 0.45 * self.velocity;
        match p.articulation {
            Articulation::Pizzicato => self.pluck(self.velocity),
            Articulation::ColLegno => self.strike = 1.0,
            _ => {}
        }
    }

    /// Pluck: the string is released from a triangle held at the plucking point.
    /// In travelling velocity waves that is a constant on each segment, rounded
    /// by the width of the finger. A hard pluck pulls the string far enough to
    /// slap the fingerboard on its way back (Bartok pizzicato).
    fn pluck(&mut self, velocity: f64) {
        let nb = ((self.d * self.beta).round() as usize).clamp(3, 8192);
        let nn = ((self.d * (1.0 - self.beta)).round() as usize).clamp(3, 16384);
        let amp = 0.035 * (0.2 + 0.8 * velocity.powf(1.4));
        let (ab, an) = (amp / self.beta.max(0.05), amp / (1.0 - self.beta));
        let width = 0.22 - 0.14 * velocity;
        let soft = |i: usize, n: usize| ((i.min(n - 1 - i) as f64 + 0.5) / (width * n as f64 + 1.5)).min(1.0);
        for i in 0..nb {
            self.delay_b.write(ab * soft(i, nb));
        }
        for i in 0..nn {
            self.delay_n.write(an * soft(i, nn));
        }
        self.strike = if velocity > 0.9 { -(velocity - 0.9) * 10.0 } else { 0.0 };
        self.energy = amp;
    }

    /// Legato / portamento finger transition without stopping the bow.
    pub fn glide_to(&mut self, note: f64, p: &ViolinParams) {
        if self.active && !self.releasing {
            self.target_note = note;
            self.porta_coeff = self.porta(p.portamento_ms.max(2.0));
            self.finger_env = 0.85;
            self.legato_dip = 0.32;
        }
    }

    /// Bow-direction reversal (down-bow <-> up-bow).
    pub fn rebow(&mut self) {
        if self.active && !self.releasing {
            self.rebow_from_dir = self.bow_dir;
            self.bow_dir = -self.bow_dir;
            self.rebow_timer = self.rebow_dur;
            self.catch_env = 0.65;
        }
    }

    pub fn note_off(&mut self) {
        self.note_off_velocity(0.5);
    }

    /// Release velocity: a fast key release stops the bow on the string, a slow
    /// one lets it sail off.
    pub fn note_off_velocity(&mut self, release_velocity: f64) {
        if self.active {
            if !self.releasing {
                self.release_age = 0.0;
            }
            self.releasing = true;
            self.release_velocity = release_velocity.clamp(0.0, 1.0);
        }
    }

    /// One output-rate sample of bridge force.
    #[inline]
    pub fn process_sample(&mut self, p: &ViolinParams) -> f64 {
        if !self.active {
            return 0.0;
        }
        if self.start_delay > 0 {
            self.start_delay -= 1;
            return 0.0;
        }
        let s0 = self.tick_os(p);
        let s1 = self.tick_os(p);
        self.decimator.decimate(s0, s1)
    }

    /// Gestures, pitch and loop losses, every `CTRL` oversampled ticks.
    fn control_tick(&mut self, p: &ViolinParams) {
        let dt = CTRL as f64 / self.fs_os;
        let vo = self.voicing;
        let w = self.wear;
        self.age += dt;
        self.note += self.porta_coeff * (self.target_note - self.note);

        let adv = |ph: &mut f64, hz: f64| {
            *ph += TWO_PI * hz * dt;
            if *ph >= TWO_PI {
                *ph -= TWO_PI;
            }
        };
        adv(&mut self.vib_wander_phase, 0.53);
        let vib_rate = p.vibrato_rate.max(0.1) * (1.0 + 0.06 * self.vib_wander_phase.sin());
        // The hand is never perfectly still: about a cent of tremor at the vibrato rate.
        let vib_depth = p.vibrato_depth * (1.0 + 0.16 * (self.vib_wander_phase * 0.7).cos()) + 0.8;
        adv(&mut self.vib_phase, vib_rate);
        adv(&mut self.trem_phase, p.tremolo_rate.max(0.1));
        adv(&mut self.drift_phase, self.drift_rate);
        self.vib_env += (1.0 - self.vib_env) * (dt / p.vibrato_onset.max(0.005)).min(1.0);

        let k = CTRL as f64;
        self.catch_env *= 0.99972f64.powf(k);
        self.finger_env *= 0.99925f64.powf(k);
        self.legato_dip *= 0.99962f64.powf(k);

        let unsteady = p.bow_unsteady.clamp(0.0, 1.0);
        let (arm_v, arm_f, arm_x) = (self.arm[0].next(dt, 2.3), self.arm[1].next(dt, 1.7), self.arm[2].next(dt, 0.9));

        // Pitch.
        let vib_sin = self.vib_phase.sin();
        let pc = ((self.note.round() as i32).rem_euclid(12)) as usize;
        let cents = self.detune_cents
            + p.micro_tuning_cents[pc]
            + self.drift_depth_cents * self.drift_phase.sin()
            + vib_depth * self.vib_env * vib_sin
            + self.habit * self.kind.intonation_cents(self.note)
            + w.detune[self.string]
            + w.falseness * 9.0 * (arm_x + 0.6 * (self.vib_wander_phase * 3.1).sin());
        let harm_mult = p.harmonics.multiple();
        let tune_ratio = (p.tuning_hz / 440.0).clamp(0.8, 1.25);
        let f0 = (midi_to_hz(self.note + p.pitch_bend + self.bend_st + cents / 100.0) * tune_ratio * harm_mult)
            .clamp(22.0, 0.09 * self.fs_os);

        // String: corner lowpass at a harmonic number, flat loss in dB per period.
        let open = self.kind.open_midi()[self.string];
        let stopped = ((self.target_note - open) / 12.0).clamp(0.0, 2.5);
        let bright = p.brightness.clamp(0.0, 1.0);
        let thick = 1.0 - 0.07 * (3 - self.string) as f64;
        self.lp_bridge.set_cutoff(self.fs_os, (30.0 * f0).min(14_000.0));
        let disp_c = (0.04 + 0.3 * w.falseness).clamp(-0.6, 0.6);
        self.disp_nut.set_coeff(disp_c);
        // 2nd-stage stiff-string dispersion allpass (stronger on thicker low strings)
        self.disp_nut2.set_coeff((0.025 * (1.0 + 0.35 * (3 - self.string) as f64) + 0.15 * w.falseness).clamp(-0.5, 0.5));
        let pizz = self.plucked;
        let finger = if stopped > 0.02 || harm_mult > 1.0 {
            vo.finger_db * 4f64.powf(0.5 - p.finger_damping.clamp(0.0, 1.0)) * if pizz { 6.0 } else { 1.0 }
        } else {
            0.0
        };
        let mut loss_db = vo.loss_r0 * f0.sqrt() / f0 * (1.0 + 2.0 * w.dead) + finger;
        // After the stroke the string is stopped: by the resting hair, or by the
        // finger that lets go of it.
        if self.releasing {
            let on_string = p.bow_lift == BowLift::OnString || self.release_velocity > 0.8;
            self.release_age += dt;
            if pizz {
                loss_db += 250.0 / f0;
            } else if on_string {
                loss_db += 400.0 / f0;
            } else {
                // the hair still brushes the string while it leaves
                let tau = vo.rel_tau;
                loss_db += vo.hold / tau * (-self.release_age / tau).exp() / f0;
            }
        }
        self.g_b = 10f64.powf(-loss_db / 20.0);
        let d_filt = self.lp_bridge.phase_delay(self.fs_os, f0)
            + self.disp_nut.phase_delay(self.fs_os, f0)
            + self.disp_nut2.phase_delay(self.fs_os, f0);
        self.wolf_amt = w.wolf;
        self.target_sum += self.fs_os / f0;
        self.target_n += 1.0;
        // the softened release launches the corner late by the filter's delay
        let soft_lag = 0.2 * self.fs_os * (1.0 / self.kc.max(1.0)).atan() / (TWO_PI * f0);
        // Kirchhoff-Carrier geometric tension modulation: hard attacks/plucks raise tension briefly
        let tension_factor = 1.0 - (self.energy * 0.0018).min(0.0022);
        self.d_t = ((self.fs_os / f0) * tension_factor - d_filt - JUNCTION_LAG - soft_lag - self.lag_trim).max(8.0);

        let harm_beta = if p.harmonics == HarmonicsMode::Off { 1.0 } else { 0.8 };
        // The bow keeps its distance from the bridge while the finger shortens the
        // string, so the relative bow position grows up the fingerboard (players
        // stop following at about a sixth of the sounding length).
        let rel = (2f64.powf(stopped * 1.0)).min(1.2);
        let beta_raw = (p.bow_position * rel + self.pos_offset + self.position_add + 0.012 * unsteady * arm_x) * harm_beta;
        self.beta_t = beta_raw.clamp(3.2 / self.d_t, 0.40).max(0.025);

        // Bow gesture.
        let arco = !pizz;
        if self.releasing {
            // The arm decelerates with the hair still on the string, then lifts.
            let tau = vo.rel_tau * (1.5 - self.release_velocity);
            self.bow_env -= self.bow_env * (dt / tau).min(1.0);
            if self.bow_env < vo.lift_at {
                self.lifted = true;
            }
            if self.lifted {
                self.pres_env = (self.pres_env - dt / 0.012).max(0.0);
            }
        } else {
            self.bow_env += (1.0 - self.bow_env) * self.atk_rate;
            self.pres_env += (1.0 - self.pres_env) * (3.0 * self.atk_rate).min(1.0);
        }
        let bounce = p.bounce.clamp(0.0, 1.0).max(if p.articulation == Articulation::Spiccato { 1.0 } else { 0.0 });
        let thrown = if bounce > 0.0 {
            // The stick rebounds: contact lasts a fraction of a second at most.
            let contact = 0.060 + 0.6 * (1.0 - bounce).powi(2);
            let x = (self.age / contact).min(1.0);
            1.0 - bounce * (1.0 - (std::f64::consts::PI * x).sin().max(0.0)) * if x < 0.5 { 0.0 } else { 1.0 }
        } else {
            1.0
        };
        let dir = if self.rebow_timer > 0.0 {
            self.rebow_timer = (self.rebow_timer - dt).max(0.0);
            self.rebow_from_dir * (std::f64::consts::PI * (1.0 - self.rebow_timer / self.rebow_dur)).cos()
        } else if p.tremolo_depth > 0.02 {
            let td = p.tremolo_depth.clamp(0.0, 1.0);
            self.bow_dir * ((1.0 - td) + (self.trem_phase.sin() * 2.4).tanh() * td)
        } else {
            self.bow_dir
        };

        // Key velocity above the expression level is an accent: the bow starts at
        // the speed the strike asked for and settles onto CC11 within 0.3 s.
        let aw = 0.5 + 0.5 * (std::f64::consts::PI * ((self.age - 0.12) / 0.18).clamp(0.0, 1.0)).cos();
        let e_eff = p.expression + 0.76 * p.accent.clamp(0.0, 1.0) * (self.velocity - p.expression + 0.12).max(0.0) * aw;
        let v_full = V_MAX * expression_to_speed(e_eff);
        let pres = (p.bow_pressure + self.pressure_offset + self.pressure_add + 0.15 * unsteady * arm_f).clamp(0.0, 1.0);
        self.manual_pos_smooth += 0.06 * (p.manual_bow_pos.clamp(0.0, 1.0) - self.manual_pos_smooth);
        let manual_vel = (self.manual_pos_smooth - self.manual_pos_prev) / dt * 0.05;
        self.manual_pos_prev = self.manual_pos_smooth;
        self.vb_t = if !arco {
            0.0
        } else if p.manual_bowing {
            (manual_vel * self.bow_env).clamp(-V_MAX, V_MAX)
        } else {
            dir * v_full * self.bow_env * thrown * (1.0 + 0.05 * unsteady * arm_v) * (1.0 - self.legato_dip)
        };
        // Bald patches pass under the string as the bow travels.
        let grip = if w.bald > 0.0 {
            let patch = self.patch.next(dt, 5.0 + 60.0 * self.vb_t.abs() / V_MAX);
            (1.0 - w.bald * (0.25 + 0.75 * (patch - 0.2).max(0.0) / 0.8)).max(0.05)
        } else {
            1.0
        };
        // The player's bow hand: more than one slip per period means the string is
        // breaking into surface sound, so lean in until the Helmholtz corner is
        // alone again, then ease back.
        self.span += CTRL as f64;
        if self.span >= (4.0 * self.d_t).max(0.012 * self.fs_os) {
            let per_period = self.slips as f64 * self.d_t / self.span;
            let steady = self.bow_env > 0.6 && !self.releasing && p.tremolo_depth <= 0.02;
            let mut jitter = 0.0;
            if self.n_rel >= 3 && self.target_n > 0.0 {
                let k = (self.n_rel - 1) as f64;
                let measured = (self.last_rel - self.first_rel) / k;
                let wanted = self.target_sum / self.target_n;
                jitter = (self.iv_sq / k - measured * measured).max(0.0).sqrt() / measured;
                // ... and the left hand: the stick-slip cycle runs a fraction of a sample
                // longer than the string's round trip, more so under a heavy bow (the
                // flattening effect). Listen to the period and correct the finger.
                if (measured / wanted - 1.0).abs() < 0.03 && jitter < 0.02 {
                    self.lag_trim = (self.lag_trim + 0.7 * (measured - wanted)).clamp(-0.012 * wanted - 2.0, 0.012 * wanted + 2.0);
                }
            }
            if steady {
                if per_period > 1.25 {
                    // surface sound: lean in
                    self.force_trim = (self.force_trim * 1.12).min(2.2);
                } else if jitter > 0.03 || per_period < 0.8 {
                    // crushed, aperiodic: let up
                    self.force_trim = (self.force_trim * 0.89).max(0.4);
                } else {
                    self.force_trim = 1.0 + (self.force_trim - 1.0) * 0.998;
                }
            }
            self.n_rel = 0;
            self.iv_sq = 0.0;
            self.target_sum = 0.0;
            self.target_n = 0.0;
            self.slips = 0;
            self.span = 0.0;
        }
        // Bow force rides the Schelleng wedge, F ~ v / beta; the pressure control
        // moves it from the lower edge (surface sound) to the upper edge (crushed).
        let kappa = KAPPA * self.force_trim * 3f64.powf(2.0 * pres - 1.0) * if p.harmonics == HarmonicsMode::Off { 1.0 } else { 0.55 } * grip;
        let lead = vo.bite * 4f64.powf(p.attack.clamp(0.0, 1.0) - 0.5) * self.velocity * v_full * (1.0 - self.bow_env).powi(4);
        self.fb_t = if arco { kappa / (self.beta_t * (MU_S - MU_D)) * (self.vb_t.abs() + lead) * self.pres_env * thrown.sqrt() } else { 0.0 };
        let kc = vo.corner * thick * 4f64.powf(bright - 0.5) * (1.0 - 0.12 * stopped) * (1.0 - 0.7 * w.dead)
            * 3f64.powf(pres - 0.5) * (0.11 / (self.beta_t / rel)).powf(1.2) * (0.6 + 0.4 * self.bow_env);
        self.kc = kc.min(0.3 * self.fs_os / f0);
        self.soft_a = 1.0 - (-TWO_PI * self.kc * f0 / self.fs_os).exp();
        self.noise_amt = 0.3 * (2.0 * p.bow_noise).powi(2) * (1.0 + 1.5 * p.bow_catch * self.catch_env) + 2.0 * w.hiss;
        let slide = (self.vb.abs() / (0.7 * V_MAX)).powf(0.75);
        self.hiss_gain = vo.noise * (2.0 * p.bow_noise).powi(2) * slide * (1.0 + 1.5 * p.bow_catch * self.catch_env + 6.0 * w.hiss)
            + 0.004 * p.bow_catch * self.finger_env;
        self.v0 = V0_REL * v_full * (0.2 + 0.8 * self.bow_env) + 1e-5;
        self.tors_a = (-TWO_PI * (TORSION_CORNER * f0).min(0.2 * self.fs_os) / self.fs_os).exp();
        // Bridge force ~ Z v / beta: heavier strings push the bridge harder, and the
        // bow-position control is level-compensated (the stopped length is not).
        self.out_gain_t = 4.0 * self.beta_t / rel * self.kind.string_impedance()[self.string];
    }

    #[inline]
    fn tick_os(&mut self, p: &ViolinParams) -> f64 {
        if self.ctrl == 0 {
            self.control_tick(p);
            self.ctrl = CTRL;
        }
        self.ctrl -= 1;

        self.since_release += 1.0;
        self.clock += 1.0;
        self.d += 0.02 * (self.d_t - self.d);
        self.beta += 0.002 * (self.beta_t - self.beta);
        self.vb += 0.004 * (self.vb_t - self.vb);
        self.fb += 0.004 * (self.fb_t - self.fb);
        self.out_gain += 0.002 * (self.out_gain_t - self.out_gain);

        let db = (self.d * self.beta).max(2.5);
        let dn = (self.d - db).max(2.5);
        let raw_b = self.delay_b.read_cubic(db);
        let raw_n = self.delay_n.read_cubic(dn);
        let mut refl = self.lp_bridge.process(raw_b);
        // Continuous passive two-way bridge admittance at the main wood body resonance (B1+/wolf)
        let bridge_load = 0.045 + 0.45 * self.wolf_amt;
        refl -= bridge_load * self.wolf.process(raw_b);
        let vb_in = -self.g_b * refl;
        let vn_in = -self.disp_nut2.process(self.disp_nut.process(raw_n));
        let v_h = vb_in + vn_in;

        // Torsion: part of the surface motion is the string rolling under the
        // hair. Below the first torsional resonance the twist is a spring, above
        // it the torsional wave is absorbed: a one-pole highpass admittance.
        let n = self.noise_lp.process(self.noise.next());
        let (rho, a) = (self.tors_rho, self.tors_a);
        let m = a * (self.tors_y - self.tors_x);
        let g = 1.0 + rho * a;
        let mut f = if self.fb > 1e-7 {
            let f = self.solve_bow_junction(v_h + rho * m, self.vb, g * self.fb) / g;
            // Rosin: the friction force is rough only while the hair slides.
            if self.sticking { f } else { f * (1.0 + self.noise_amt * n) }
        } else {
            self.sticking = false;
            0.0
        };
        // The rosin layer does not switch between sticking and sliding at once: it
        // shears and warms first, the quicker the harder it is pressed. This is
        // what rounds the Helmholtz corner, and why pressure and bow position
        // change the brightness.
        self.f_soft += self.soft_a * (f - self.f_soft);
        f = self.f_soft;
        self.tors_y = a * f + m;
        self.tors_x = f;
        if self.strike != 0.0 {
            // Col legno: the stick hits the string and rebounds within a millisecond.
            // (negative: the string slaps the fingerboard after a hard pluck).
            let s = self.strike;
            let burst = self.tick_lp.process(n * 6.0);
            if s > 0.0 {
                let ph = 1.0 - s;
                f += 0.5 * self.velocity * (std::f64::consts::PI * ph).sin() * (1.0 + burst);
                self.strike = (s - 1.0 / (0.0011 * self.fs_os)).max(0.0);
            } else {
                f += 0.25 * s.abs().min(1.0) * burst;
                self.strike = (s + 1.0 / (0.004 * self.fs_os)).min(0.0);
            }
        }
        self.delay_b.write((vn_in + f).clamp(-8.0, 8.0));
        self.delay_n.write((vb_in + f).clamp(-8.0, 8.0));

        // Hair sliding over the string hisses broadband, a little more than in
        // proportion at soft dynamics.
        let hiss = self.hiss_gain * self.hiss_rng.next_bipolar();
        let out = (raw_b + hiss) * self.out_gain;
        self.energy = self.energy * 0.9994 + out.abs() * 0.0006;
        if (self.releasing || self.plucked) && self.age > 0.1 && self.pres_env <= 0.0 && self.energy < 1e-6 {
            self.active = false;
        }
        out
    }

    /// Closed-form McIntyre-Schumacher-Woodhouse junction with a hyperbolic
    /// friction curve mu(u) = mu_d + (mu_s - mu_d) v0 / (v0 + |u|) and stick-slip
    /// hysteresis. Returns f = v - v_h = F / 2Z.
    #[inline]
    fn solve_bow_junction(&mut self, v_h: f64, v_bow: f64, f_b: f64) -> f64 {
        let v0 = self.v0;
        let d = v_bow - v_h;
        let f_static = MU_S * f_b;
        let d_prev = self.d_prev;
        self.d_prev = d;
        let slip = |d: f64| -> Option<f64> {
            let d_eff = d.abs();
            let b_term = d_eff - MU_D * f_b - v0;
            let disc = b_term * b_term + 4.0 * (d_eff - f_static) * v0;
            if disc < 0.0 {
                return None;
            }
            let s = 0.5 * (b_term + disc.sqrt());
            (s > 1e-9).then_some(if d >= 0.0 { d - s } else { d + s })
        };
        if self.sticking {
            if d.abs() <= f_static {
                return d;
            }
            self.sticking = false;
            // chatter right after a capture is not a second slip
            let al = ((f_static - d_prev.abs()) / (d.abs() - d_prev.abs()).max(1e-12)).clamp(0.0, 1.0);
            if self.since_release > 0.2 * self.d {
                self.slips += 1;
                let t = self.clock + al;
                if self.n_rel == 0 {
                    self.first_rel = t;
                } else {
                    let iv = t - self.last_rel;
                    self.iv_sq += iv * iv;
                }
                self.last_rel = t;
                self.n_rel += 1;
            }
            self.since_release = 0.0;
            self.slip_sign = if d >= 0.0 { -1.0 } else { 1.0 };
            // The release happened between two samples: launch a fractional step,
            // or the period locks to the sample grid.
            let fs = slip(d).unwrap_or(d.signum() * f_static);
            return al * d.signum() * f_static + (1.0 - al) * fs;
        }
        let d_mag = -self.slip_sign * d;
        if d_mag <= MU_D * f_b * 0.98 {
            if d.abs() <= f_static {
                self.sticking = true;
                return d;
            }
            self.slip_sign = if d >= 0.0 { -1.0 } else { 1.0 };
        }
        match slip(d) {
            Some(f) => f,
            None => {
                self.sticking = true;
                d.clamp(-f_static, f_static)
            }
        }
    }
}
