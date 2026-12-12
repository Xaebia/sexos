//! Project SYMP — SYMP Coupled-4 (`coupled_bodies.rs`).
//!
//! 100% clean-room, zero-external-dependency, zero-allocation, zero-trademark pure-Rust
//! **4-Body Coupled Physical Modeling Synthesizer** (`symp_model::SympInstrument`,
//! `"org.symp.coupled4"`, `"SYMP Coupled-4"`, `"Physical"`).
//!
//! ### Acoustic & Numerical Architecture (`SympCoupled4Engine`)
//! - **4 Polyphonic Voices × 4 Physically Coupled Bodies × 8 Damped Modes** (128 modal oscillators):
//!   Each body selects from 6 physical geometries (`CoupledBodyKind`: `String`, `Bar`, `Membrane`,
//!   `DiscPlate`, `Tube`, `BellShell`), integrated with exact impulse-invariant / symplectic
//!   trigonometric rotation in energy-normalized coordinates `(x_m, u_m)` so free modal energy
//!   `E_m = 0.5 * (x_m^2 + u_m^2)` is strictly non-increasing at all sample rates up to Nyquist.
//! - **Bidirectional Passive Coupling Constraint Solver (`CouplingGraph`)**:
//!   Bodies interact through selectable topologies (`Chain`, `Star`, `Ring`, `AllToAll`) via
//!   equal-and-opposite passive spring-damper junctions `F_ij = k_c * psi(X_j - X_i) + c_c * (V_j - V_i)`
//!   where `psi` blends linear displacement with an overflow-safe `Adaa1Tanh` bridge contact
//!   nonlinearity. Striking Body 0 physically transfers vibrational energy back and forth across
//!   all 4 bodies without numerical divergence.
//! - **Dual Exciter + Built-In 8-Step Physical Mallet Sequencer + Stereo Plate Space**:
//!   Raised-cosine physical mallet strike (hardness + hit position), self-limiting stick-slip
//!   continuous bowed friction exciter, optional 8-step Euclidean/pattern mallet sequencer,
//!   per-body stereo pickup panning, stereo DC blocker, `PlateReverb`, and `soft_limit` (`peak <= 1.0`).

#[allow(unused_imports)]
use alloc::{boxed::Box, vec, vec::Vec};
#[allow(unused_imports)]
use crate::no_std_math::{F64Ext, FloatExt};

use core::f32::consts::{PI, TAU};

use symp_model::{midi_note_to_hz, ParamSpec, PresetMeta, SympEvent, SympEventKind, SympInstrument};

use crate::primitives::{Adaa1Tanh, CytomicSvf, PlateReverb, SrDcBlocker, SvfMode};
use crate::rng::DetRng;
use crate::space::soft_limit;

pub const COUPLED4_MAX_VOICES: usize = 4;
pub const COUPLED4_BODIES_PER_VOICE: usize = 4;
pub const COUPLED4_MODES_PER_BODY: usize = 8;
pub const COUPLED4_MAX_EDGES: usize = 6;
pub const COUPLED4_PARAM_COUNT: usize = 18;
pub const COUPLED4_PRESET_COUNT: usize = 12;

const BASE_RNG_SEED: u64 = 0xC00D_4B0D_1E50_0001;

// Stereo pickup pans for Bodies 0..3 across the physical soundstage.
const BODY_PANS: [f32; COUPLED4_BODIES_PER_VOICE] = [-0.55, 0.55, -0.25, 0.25];

// All 6 undirected pairs among 4 bodies.
const ALL_EDGES: [(usize, usize); COUPLED4_MAX_EDGES] =
    [(0, 1), (1, 2), (2, 3), (0, 2), (0, 3), (1, 3)];

// ============================================================================
// Public Physical Modeling Types
// ============================================================================

/// Physical geometry of one vibrating modal body.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CoupledBodyKind {
    /// Dispersive string: `n * sqrt(1 + B * n^2)`.
    String = 0,
    /// Euler-Bernoulli free-free bar bending modes.
    Bar = 1,
    /// Circular drumhead Bessel `J_mn` zero ratios.
    Membrane = 2,
    /// Chladni circular plate bending modes.
    DiscPlate = 3,
    /// Cylindrical acoustic air column.
    Tube = 4,
    /// Inharmonic bronze bell shell partial series.
    BellShell = 5,
}

impl CoupledBodyKind {
    #[inline]
    pub const fn from_index(idx: usize) -> Self {
        match idx {
            0 => Self::String,
            1 => Self::Bar,
            2 => Self::Membrane,
            3 => Self::DiscPlate,
            4 => Self::Tube,
            _ => Self::BellShell,
        }
    }

    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Base modal frequency ratios for each physical geometry.
    #[inline]
    const fn base_ratios(self) -> [f32; COUPLED4_MODES_PER_BODY] {
        match self {
            Self::String => [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            // Euler-Bernoulli free-free bar: beta_n^2 / beta_1^2
            Self::Bar => [1.0, 2.756, 5.404, 8.933, 13.344, 18.640, 24.820, 31.880],
            // Circular membrane Bessel J_mn zeros normalized to J_01
            Self::Membrane => [1.0, 1.593, 2.136, 2.295, 2.653, 2.917, 3.155, 3.500],
            // Chladni free circular disc plate bending modes
            Self::DiscPlate => [1.0, 2.090, 3.430, 3.890, 5.000, 6.420, 7.210, 8.850],
            // Cylindrical acoustic column resonances
            Self::Tube => [1.0, 2.012, 3.028, 4.055, 5.095, 6.140, 7.195, 8.260],
            // Inharmonic bronze bell partials (hum, prime, tierce, quint, nominal, ...)
            Self::BellShell => [0.500, 1.000, 1.183, 1.506, 2.000, 2.514, 2.992, 3.854],
        }
    }

    /// Intrinsic material damping multiplier (higher = shorter tail).
    #[inline]
    const fn material_damping(self) -> f32 {
        match self {
            Self::String => 1.00,
            Self::Bar => 1.15,
            Self::Membrane => 1.85,
            Self::DiscPlate => 0.78,
            Self::Tube => 1.10,
            Self::BellShell => 0.62,
        }
    }

    /// Frequency-dependent HF damping slope across upper modes.
    #[inline]
    const fn hf_damp_slope(self) -> f32 {
        match self {
            Self::String => 0.42,
            Self::Bar => 0.28,
            Self::Membrane => 0.68,
            Self::DiscPlate => 0.24,
            Self::Tube => 0.52,
            Self::BellShell => 0.18,
        }
    }

    /// Default coupling bridge point beta in `(0, 1)` along the body.
    #[inline]
    const fn bridge_beta(self) -> f32 {
        match self {
            Self::String => 0.17,
            Self::Bar => 0.224,
            Self::Membrane => 0.31,
            Self::DiscPlate => 0.27,
            Self::Tube => 0.19,
            Self::BellShell => 0.37,
        }
    }
}

/// Bidirectional spring-damper coupling topology connecting Bodies 0..3.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CouplingGraph {
    /// Linear chain: `0 <-> 1 <-> 2 <-> 3`.
    Chain = 0,
    /// Central hub: `0 <-> 1`, `0 <-> 2`, `0 <-> 3`.
    Star = 1,
    /// Closed ring: `0 <-> 1 <-> 2 <-> 3 <-> 0`.
    Ring = 2,
    /// Complete graph: all 6 undirected body pairs.
    AllToAll = 3,
}

impl CouplingGraph {
    #[inline]
    pub const fn from_index(idx: usize) -> Self {
        match idx {
            0 => Self::Chain,
            1 => Self::Star,
            2 => Self::Ring,
            _ => Self::AllToAll,
        }
    }

    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Bitmask over `ALL_EDGES`:
    /// 0:(0,1), 1:(1,2), 2:(2,3), 3:(0,2), 4:(0,3), 5:(1,3)
    #[inline]
    const fn edge_mask(self) -> u8 {
        match self {
            Self::Chain => (1 << 0) | (1 << 1) | (1 << 2),
            Self::Star => (1 << 0) | (1 << 3) | (1 << 4),
            Self::Ring => (1 << 0) | (1 << 1) | (1 << 2) | (1 << 4),
            Self::AllToAll => 0b0011_1111,
        }
    }

    /// Maximum vertex degree for discrete-time passivity normalization.
    #[inline]
    const fn max_degree(self) -> f32 {
        match self {
            Self::Chain => 2.0,
            Self::Star => 3.0,
            Self::Ring => 2.0,
            Self::AllToAll => 3.0,
        }
    }
}

// ============================================================================
// Parameter Specifications (18 Wired Controls)
// ============================================================================

pub const PARAM_BODY0_KIND: u32 = 0;
pub const PARAM_BODY1_KIND: u32 = 1;
pub const PARAM_BODY2_KIND: u32 = 2;
pub const PARAM_BODY3_KIND: u32 = 3;
pub const PARAM_COUPLING_GRAPH: u32 = 4;
pub const PARAM_COUPLING_STIFFNESS: u32 = 5;
pub const PARAM_COUPLING_DAMPING: u32 = 6;
pub const PARAM_BRIDGE_NONLINEARITY: u32 = 7;
pub const PARAM_BODY1_PITCH_RATIO: u32 = 8;
pub const PARAM_BODY2_PITCH_RATIO: u32 = 9;
pub const PARAM_BODY3_PITCH_RATIO: u32 = 10;
pub const PARAM_MALLET_HARDNESS: u32 = 11;
pub const PARAM_CONTINUOUS_BOW: u32 = 12;
pub const PARAM_GLOBAL_DECAY: u32 = 13;
pub const PARAM_INHARMONICITY: u32 = 14;
pub const PARAM_STEP_SEQ_RATE: u32 = 15;
pub const PARAM_ROOM_MIX: u32 = 16;
pub const PARAM_MASTER: u32 = 17;

pub const COUPLED4_PARAM_SPECS: [ParamSpec; COUPLED4_PARAM_COUNT] = [
    ParamSpec::new(PARAM_BODY0_KIND, "Body 0 Kind", "Bodies", 0.0, 5.0, 0.0, "", true),
    ParamSpec::new(PARAM_BODY1_KIND, "Body 1 Kind", "Bodies", 0.0, 5.0, 3.0, "", true),
    ParamSpec::new(PARAM_BODY2_KIND, "Body 2 Kind", "Bodies", 0.0, 5.0, 0.0, "", true),
    ParamSpec::new(PARAM_BODY3_KIND, "Body 3 Kind", "Bodies", 0.0, 5.0, 1.0, "", true),
    ParamSpec::new(PARAM_COUPLING_GRAPH, "Coupling Graph", "Coupling", 0.0, 3.0, 0.0, "", true),
    ParamSpec::new(PARAM_COUPLING_STIFFNESS, "Coupling Stiffness", "Coupling", 0.0, 1.0, 0.45, "", false),
    ParamSpec::new(PARAM_COUPLING_DAMPING, "Coupling Damping", "Coupling", 0.0, 1.0, 0.30, "", false),
    ParamSpec::new(PARAM_BRIDGE_NONLINEARITY, "Bridge Nonlinearity", "Coupling", 0.0, 1.0, 0.25, "", false),
    ParamSpec::new(PARAM_BODY1_PITCH_RATIO, "Body 1 Pitch Ratio", "Tuning", -24.0, 24.0, 7.0, "st", false),
    ParamSpec::new(PARAM_BODY2_PITCH_RATIO, "Body 2 Pitch Ratio", "Tuning", -24.0, 24.0, 12.0, "st", false),
    ParamSpec::new(PARAM_BODY3_PITCH_RATIO, "Body 3 Pitch Ratio", "Tuning", -24.0, 24.0, 19.0, "st", false),
    ParamSpec::new(PARAM_MALLET_HARDNESS, "Mallet Hardness", "Exciter", 0.0, 1.0, 0.55, "", false),
    ParamSpec::new(PARAM_CONTINUOUS_BOW, "Continuous Bow", "Exciter", 0.0, 1.0, 0.0, "", false),
    ParamSpec::new(PARAM_GLOBAL_DECAY, "Global Decay", "Body", 0.05, 6.0, 1.60, "s", false),
    ParamSpec::new(PARAM_INHARMONICITY, "Inharmonicity", "Body", 0.0, 1.0, 0.15, "", false),
    ParamSpec::new(PARAM_STEP_SEQ_RATE, "Step Seq Rate", "Sequencer", 0.0, 16.0, 0.0, "Hz", false),
    ParamSpec::new(PARAM_ROOM_MIX, "Room Mix", "Space", 0.0, 1.0, 0.28, "", false),
    ParamSpec::new(PARAM_MASTER, "Master", "Out", 0.0, 1.0, 0.78, "", false),
];

// ============================================================================
// Factory Preset Bank (12 Trademark-Free Presets)
// ============================================================================

/// Complete snapshot of a SYMP Coupled-4 factory patch.
#[derive(Debug, Clone, Copy)]
pub struct Coupled4Preset {
    pub name: &'static str,
    pub category: &'static str,
    pub body_kinds: [CoupledBodyKind; COUPLED4_BODIES_PER_VOICE],
    pub coupling_graph: CouplingGraph,
    pub coupling_stiffness: f32,
    pub coupling_damping: f32,
    pub bridge_nonlinearity: f32,
    pub body_pitch_semi: [f32; 3],
    pub mallet_hardness: f32,
    pub continuous_bow: f32,
    pub global_decay: f32,
    pub inharmonicity: f32,
    pub step_seq_rate: f32,
    pub room_mix: f32,
    pub master: f32,
    /// 8-step Euclidean/pattern mallet accent table (`0` = rest, `1..=4` = accent).
    pub seq_pattern: [u8; 8],
}

pub const COUPLED4_PRESETS: [Coupled4Preset; COUPLED4_PRESET_COUNT] = [
    Coupled4Preset {
        name: "Coupled String + Plate",
        category: "Plucked",
        body_kinds: [
            CoupledBodyKind::String,
            CoupledBodyKind::DiscPlate,
            CoupledBodyKind::String,
            CoupledBodyKind::Bar,
        ],
        coupling_graph: CouplingGraph::Chain,
        coupling_stiffness: 0.48,
        coupling_damping: 0.28,
        bridge_nonlinearity: 0.22,
        body_pitch_semi: [7.0, 12.0, 19.0],
        mallet_hardness: 0.58,
        continuous_bow: 0.0,
        global_decay: 1.85,
        inharmonicity: 0.14,
        step_seq_rate: 0.0,
        room_mix: 0.30,
        master: 0.80,
        seq_pattern: [4, 0, 2, 0, 3, 0, 2, 1],
    },
    Coupled4Preset {
        name: "Four-Body Bell Tower",
        category: "Bells",
        body_kinds: [
            CoupledBodyKind::BellShell,
            CoupledBodyKind::BellShell,
            CoupledBodyKind::Bar,
            CoupledBodyKind::DiscPlate,
        ],
        coupling_graph: CouplingGraph::AllToAll,
        coupling_stiffness: 0.62,
        coupling_damping: 0.18,
        bridge_nonlinearity: 0.30,
        body_pitch_semi: [5.0, 12.0, 17.0],
        mallet_hardness: 0.82,
        continuous_bow: 0.0,
        global_decay: 4.20,
        inharmonicity: 0.32,
        step_seq_rate: 0.0,
        room_mix: 0.44,
        master: 0.76,
        seq_pattern: [4, 0, 0, 3, 0, 2, 0, 0],
    },
    Coupled4Preset {
        name: "Membrane + Tube Drum",
        category: "Percussion",
        body_kinds: [
            CoupledBodyKind::Membrane,
            CoupledBodyKind::Tube,
            CoupledBodyKind::Membrane,
            CoupledBodyKind::DiscPlate,
        ],
        coupling_graph: CouplingGraph::Chain,
        coupling_stiffness: 0.72,
        coupling_damping: 0.42,
        bridge_nonlinearity: 0.45,
        body_pitch_semi: [-12.0, 3.0, 10.0],
        mallet_hardness: 0.48,
        continuous_bow: 0.0,
        global_decay: 0.75,
        inharmonicity: 0.25,
        step_seq_rate: 0.0,
        room_mix: 0.22,
        master: 0.84,
        seq_pattern: [4, 0, 2, 3, 0, 2, 4, 1],
    },
    Coupled4Preset {
        name: "Resonant Bar Bridge",
        category: "Mallets",
        body_kinds: [
            CoupledBodyKind::Bar,
            CoupledBodyKind::Bar,
            CoupledBodyKind::String,
            CoupledBodyKind::Tube,
        ],
        coupling_graph: CouplingGraph::Chain,
        coupling_stiffness: 0.55,
        coupling_damping: 0.25,
        bridge_nonlinearity: 0.18,
        body_pitch_semi: [12.0, 0.0, -12.0],
        mallet_hardness: 0.65,
        continuous_bow: 0.0,
        global_decay: 1.45,
        inharmonicity: 0.18,
        step_seq_rate: 0.0,
        room_mix: 0.28,
        master: 0.80,
        seq_pattern: [4, 2, 0, 3, 0, 2, 0, 1],
    },
    Coupled4Preset {
        name: "Star-Coupled Kalimba",
        category: "Mallets",
        body_kinds: [
            CoupledBodyKind::Bar,
            CoupledBodyKind::String,
            CoupledBodyKind::BellShell,
            CoupledBodyKind::Bar,
        ],
        coupling_graph: CouplingGraph::Star,
        coupling_stiffness: 0.50,
        coupling_damping: 0.22,
        bridge_nonlinearity: 0.15,
        body_pitch_semi: [12.0, 19.0, 7.0],
        mallet_hardness: 0.74,
        continuous_bow: 0.0,
        global_decay: 1.90,
        inharmonicity: 0.12,
        step_seq_rate: 0.0,
        room_mix: 0.32,
        master: 0.80,
        seq_pattern: [4, 0, 3, 2, 0, 3, 0, 2],
    },
    Coupled4Preset {
        name: "Nonlinear Gong Cluster",
        category: "Metallic",
        body_kinds: [
            CoupledBodyKind::DiscPlate,
            CoupledBodyKind::BellShell,
            CoupledBodyKind::DiscPlate,
            CoupledBodyKind::Membrane,
        ],
        coupling_graph: CouplingGraph::Ring,
        coupling_stiffness: 0.84,
        coupling_damping: 0.16,
        bridge_nonlinearity: 0.88,
        body_pitch_semi: [-5.0, 6.0, -11.0],
        mallet_hardness: 0.38,
        continuous_bow: 0.0,
        global_decay: 4.80,
        inharmonicity: 0.55,
        step_seq_rate: 0.0,
        room_mix: 0.48,
        master: 0.75,
        seq_pattern: [4, 0, 0, 0, 3, 0, 0, 0],
    },
    Coupled4Preset {
        name: "Bowed Four-String Chamber",
        category: "Bowed",
        body_kinds: [
            CoupledBodyKind::String,
            CoupledBodyKind::String,
            CoupledBodyKind::String,
            CoupledBodyKind::DiscPlate,
        ],
        coupling_graph: CouplingGraph::Star,
        coupling_stiffness: 0.58,
        coupling_damping: 0.34,
        bridge_nonlinearity: 0.20,
        body_pitch_semi: [0.08, 7.0, 12.0],
        mallet_hardness: 0.20,
        continuous_bow: 0.76,
        global_decay: 2.60,
        inharmonicity: 0.08,
        step_seq_rate: 0.0,
        room_mix: 0.38,
        master: 0.78,
        seq_pattern: [3, 0, 0, 0, 0, 0, 0, 0],
    },
    Coupled4Preset {
        name: "Kinetic Chain Marimba",
        category: "Mallets",
        body_kinds: [
            CoupledBodyKind::Bar,
            CoupledBodyKind::Tube,
            CoupledBodyKind::Bar,
            CoupledBodyKind::Tube,
        ],
        coupling_graph: CouplingGraph::Chain,
        coupling_stiffness: 0.64,
        coupling_damping: 0.36,
        bridge_nonlinearity: 0.12,
        body_pitch_semi: [0.0, 12.0, 12.0],
        mallet_hardness: 0.42,
        continuous_bow: 0.0,
        global_decay: 1.15,
        inharmonicity: 0.09,
        step_seq_rate: 0.0,
        room_mix: 0.26,
        master: 0.82,
        seq_pattern: [4, 2, 3, 0, 4, 1, 3, 2],
    },
    Coupled4Preset {
        name: "Sub-Tube + Disc Perc",
        category: "Percussion",
        body_kinds: [
            CoupledBodyKind::Tube,
            CoupledBodyKind::Membrane,
            CoupledBodyKind::DiscPlate,
            CoupledBodyKind::Bar,
        ],
        coupling_graph: CouplingGraph::Star,
        coupling_stiffness: 0.68,
        coupling_damping: 0.45,
        bridge_nonlinearity: 0.52,
        body_pitch_semi: [-12.0, 14.0, 21.0],
        mallet_hardness: 0.78,
        continuous_bow: 0.0,
        global_decay: 0.95,
        inharmonicity: 0.34,
        step_seq_rate: 0.0,
        room_mix: 0.24,
        master: 0.82,
        seq_pattern: [4, 0, 3, 0, 2, 3, 0, 1],
    },
    Coupled4Preset {
        name: "Crystalline Coupled Harp",
        category: "Plucked",
        body_kinds: [
            CoupledBodyKind::String,
            CoupledBodyKind::BellShell,
            CoupledBodyKind::String,
            CoupledBodyKind::Bar,
        ],
        coupling_graph: CouplingGraph::Ring,
        coupling_stiffness: 0.42,
        coupling_damping: 0.20,
        bridge_nonlinearity: 0.14,
        body_pitch_semi: [12.0, 7.0, 24.0],
        mallet_hardness: 0.68,
        continuous_bow: 0.0,
        global_decay: 2.90,
        inharmonicity: 0.16,
        step_seq_rate: 0.0,
        room_mix: 0.40,
        master: 0.78,
        seq_pattern: [4, 0, 2, 3, 0, 2, 1, 0],
    },
    Coupled4Preset {
        name: "Industrial Pipe Matrix",
        category: "Metallic",
        body_kinds: [
            CoupledBodyKind::Tube,
            CoupledBodyKind::Bar,
            CoupledBodyKind::BellShell,
            CoupledBodyKind::DiscPlate,
        ],
        coupling_graph: CouplingGraph::AllToAll,
        coupling_stiffness: 0.88,
        coupling_damping: 0.24,
        bridge_nonlinearity: 0.76,
        body_pitch_semi: [3.0, 9.0, 15.0],
        mallet_hardness: 0.90,
        continuous_bow: 0.22,
        global_decay: 2.30,
        inharmonicity: 0.48,
        step_seq_rate: 0.0,
        room_mix: 0.34,
        master: 0.76,
        seq_pattern: [4, 2, 0, 4, 3, 0, 2, 3],
    },
    Coupled4Preset {
        name: "Evolving Sequenced Bodies",
        category: "Sequence",
        body_kinds: [
            CoupledBodyKind::String,
            CoupledBodyKind::Bar,
            CoupledBodyKind::Membrane,
            CoupledBodyKind::BellShell,
        ],
        coupling_graph: CouplingGraph::Ring,
        coupling_stiffness: 0.60,
        coupling_damping: 0.28,
        bridge_nonlinearity: 0.36,
        body_pitch_semi: [7.0, 12.0, 19.0],
        mallet_hardness: 0.66,
        continuous_bow: 0.28,
        global_decay: 1.75,
        inharmonicity: 0.22,
        step_seq_rate: 6.0,
        room_mix: 0.36,
        master: 0.78,
        seq_pattern: [4, 0, 3, 2, 4, 1, 0, 3],
    },
];

// ============================================================================
// Internal DSP Structures (Strict Zero Allocation)
// ============================================================================

#[inline]
fn semitones_to_ratio(semi: f32) -> f32 {
    2.0_f32.powf(semi * (1.0 / 12.0))
}

#[derive(Debug, Clone, Copy)]
struct ModalOsc {
    /// Modal displacement `x_m`.
    x: f32,
    /// Energy-normalized modal velocity `u_m = v_m / omega_m`.
    u: f32,
    /// `cos(omega_m * T)`.
    cos_w: f32,
    /// `sin(omega_m * T)`.
    sin_w: f32,
    /// Exact per-sample passive decay factor `exp(-sigma_m * T) in (0, 1)`.
    r: f32,
    /// Unit-normalized bridge coupling mode shape `phi_m` (`sum phi_m^2 = 1`).
    phi: f32,
    /// Stereo pickup spatial weight.
    pickup: f32,
    /// Mallet strike modal weight.
    strike: f32,
    /// Whether this mode is below Nyquist and active.
    active: bool,
}

impl ModalOsc {
    const fn zero() -> Self {
        Self {
            x: 0.0,
            u: 0.0,
            cos_w: 1.0,
            sin_w: 0.0,
            r: 0.999,
            phi: 0.0,
            pickup: 0.0,
            strike: 0.0,
            active: false,
        }
    }

    #[inline]
    fn clear(&mut self) {
        self.x = 0.0;
        self.u = 0.0;
    }
}

#[derive(Debug, Clone, Copy)]
struct CoupledBody {
    modes: [ModalOsc; COUPLED4_MODES_PER_BODY],
    pan_l: f32,
    pan_r: f32,
}

impl CoupledBody {
    const fn new(pan: f32) -> Self {
        // Constant-power-ish stereo pan weights computed at runtime in configure()
        let p = (pan + 1.0) * 0.5;
        Self {
            modes: [ModalOsc::zero(); COUPLED4_MODES_PER_BODY],
            pan_l: 1.0 - p,
            pan_r: p,
        }
    }

    fn clear(&mut self) {
        for m in &mut self.modes {
            m.clear();
        }
    }

    /// Recompute modal frequencies, damping, coupling weights, and strike/pickup weights.
    fn configure(
        &mut self,
        kind: CoupledBodyKind,
        base_freq_hz: f32,
        global_decay_s: f32,
        inharmonicity: f32,
        mallet_hardness: f32,
        body_index: usize,
        sample_rate: f32,
    ) {
        let ratios = kind.base_ratios();
        let mat_damp = kind.material_damping();
        let hf_slope = kind.hf_damp_slope();
        let bridge_beta = kind.bridge_beta();
        let nyquist_cap = sample_rate * 0.42;

        // Equal-power stereo pan for this body
        let pan = BODY_PANS[body_index];
        let angle = (pan * 0.5 + 0.5) * (PI * 0.5);
        self.pan_l = angle.cos();
        self.pan_r = angle.sin();

        // Hit position shifts toward bridge/edge as mallet hardness increases
        let hit_pos = 0.34 - 0.21 * mallet_hardness.clamp(0.0, 1.0);
        // Pickup position distinct from hit position for natural spatial richness
        let pickup_pos = 0.21 + 0.11 * (body_index as f32);
        // Hardness controls high-mode rolloff exponent
        let rolloff_exp = 2.10 - 1.45 * mallet_hardness.clamp(0.0, 1.0);

        let mut phi_sq_sum = 0.0_f32;
        let mut raw_phi = [0.0_f32; COUPLED4_MODES_PER_BODY];

        for m in 0..COUPLED4_MODES_PER_BODY {
            let n = (m + 1) as f32;
            let base_r = ratios[m];

            // Dispersive inharmonicity: string uses authentic n * sqrt(1 + B*n^2),
            // other geometries stretch upper partials smoothly with stiffness B.
            let ratio = match kind {
                CoupledBodyKind::String => {
                    let b = 0.0002 + inharmonicity * inharmonicity * 0.025;
                    n * (1.0 + b * n * n).sqrt()
                }
                _ => {
                    let stretch = 1.0 + inharmonicity * 0.22 * (m as f32) * 0.35;
                    base_r * stretch
                }
            };

            let freq = (base_freq_hz * ratio).max(16.0);
            if freq >= nyquist_cap {
                self.modes[m].active = false;
                self.modes[m].x = 0.0;
                self.modes[m].u = 0.0;
                self.modes[m].phi = 0.0;
                self.modes[m].pickup = 0.0;
                self.modes[m].strike = 0.0;
                continue;
            }

            let w = TAU * freq / sample_rate;
            self.modes[m].cos_w = w.cos();
            self.modes[m].sin_w = w.sin();

            // Mode-specific T60 decay (global_decay_s is T60-like nominal decay).
            // For String bodies, emulate two-stage plucked decay: upper modes shimmer & fade
            // faster while fundamental & 2nd partial sing on in the sustain tail.
            let two_stage_scale = if matches!(kind, CoupledBodyKind::String) {
                match m {
                    0 => 1.24,
                    1 => 1.08,
                    _ => 0.86,
                }
            } else {
                1.0
            };
            let tau = (global_decay_s * two_stage_scale / mat_damp)
                / (1.0 + hf_slope * (ratio - 1.0).max(0.0));
            let tau_clamped = tau.clamp(0.018, 12.0);
            // -ln(1000) / 3 ~= -2.302585 -> smooth musical T60 decay
            let sigma = 2.302_585 / tau_clamped;
            self.modes[m].r = (-sigma / sample_rate).exp().clamp(0.5, 0.99998);

            // Bridge coupling shape: non-zero across modes so energy transfers cleanly
            let phi_raw = ((PI * n * bridge_beta).sin().abs().max(0.22)) / n.powf(0.45);
            raw_phi[m] = phi_raw;
            phi_sq_sum += phi_raw * phi_raw;

            // Spatial pickup weight
            let sign = if m & 1 == 0 { 1.0 } else { -1.0 };
            let pick_shape = (PI * n * pickup_pos).sin().abs().max(0.25);
            let tube_odd_boost = if matches!(kind, CoupledBodyKind::Tube) && (m & 1 == 0) {
                1.22
            } else {
                1.0
            };
            self.modes[m].pickup = sign * pick_shape * tube_odd_boost / n.powf(0.55);

            // Mallet strike excitation weight
            let strike_shape = (PI * n * hit_pos).sin().abs().max(0.20);
            self.modes[m].strike = strike_shape / n.powf(rolloff_exp);
            self.modes[m].active = true;
        }

        // Normalize phi so sum_m phi_m^2 == 1.0 (guarantees Cauchy-Schwarz passivity bound)
        let inv_norm = if phi_sq_sum > 1e-12 {
            1.0 / phi_sq_sum.sqrt()
        } else {
            0.0
        };
        for m in 0..COUPLED4_MODES_PER_BODY {
            self.modes[m].phi = raw_phi[m] * inv_norm;
        }
    }

    #[inline]
    fn bridge_state(&self) -> (f32, f32) {
        let mut xb = 0.0_f32;
        let mut vb = 0.0_f32;
        for m in &self.modes {
            if m.active {
                xb += m.phi * m.x;
                vb += m.phi * m.u;
            }
        }
        (xb, vb)
    }

    #[inline]
    fn apply_coupling_and_exciter(&mut self, coupling_force: f32, mallet_force: f32, bow_force: f32) {
        for m in &mut self.modes {
            if !m.active {
                continue;
            }
            m.u += m.phi * coupling_force + m.strike * mallet_force + m.phi * bow_force;
            // Hard physical amplitude ceiling (radius 3.0) prevents any numerical overflow
            let e2 = m.x * m.x + m.u * m.u;
            if e2 > 9.0 {
                let scale = 3.0 / e2.sqrt();
                m.x *= scale;
                m.u *= scale;
            }
        }
    }

    #[inline]
    fn step_and_pickup(&mut self) -> (f32, f32, f32) {
        let mut sum = 0.0_f32;
        let mut energy = 0.0_f32;
        for m in &mut self.modes {
            if !m.active {
                continue;
            }
            let nx = m.r * (m.cos_w * m.x + m.sin_w * m.u);
            let nu = m.r * (-m.sin_w * m.x + m.cos_w * m.u);
            m.x = nx;
            m.u = nu;
            sum += m.pickup * nx;
            energy += nx * nx + nu * nu;
        }
        (sum * self.pan_l, sum * self.pan_r, energy)
    }
}

#[derive(Debug, Clone, Copy)]
struct Coupled4Voice {
    active: bool,
    gate: bool,
    sustained: bool,
    note: u8,
    velocity: f32,
    age: u64,
    bodies: [CoupledBody; COUPLED4_BODIES_PER_VOICE],
    edge_nl: [Adaa1Tanh; COUPLED4_MAX_EDGES],
    // Mallet strike envelope state
    mallet_phase: f32,
    mallet_inc: f32,
    mallet_amp: f32,
    mallet_target_body: usize,
    mallet_lp: f32,
    // Per-voice woody body-knock thump in first 25-50 ms (strings, bars, membranes)
    knock_env: f32,
    knock_svf: CytomicSvf,
    // Continuous bow envelope state
    bow_env: f32,
    // Voice release damping envelope (allows natural tail while letting released bowed notes fade)
    idle_samples: u32,
}

impl Coupled4Voice {
    const fn new() -> Self {
        Self {
            active: false,
            gate: false,
            sustained: false,
            note: 60,
            velocity: 0.0,
            age: 0,
            bodies: [
                CoupledBody::new(BODY_PANS[0]),
                CoupledBody::new(BODY_PANS[1]),
                CoupledBody::new(BODY_PANS[2]),
                CoupledBody::new(BODY_PANS[3]),
            ],
            edge_nl: [Adaa1Tanh::new(); COUPLED4_MAX_EDGES],
            mallet_phase: 1.0,
            mallet_inc: 0.01,
            mallet_amp: 0.0,
            mallet_target_body: 0,
            mallet_lp: 0.0,
            knock_env: 0.0,
            knock_svf: CytomicSvf::new(),
            bow_env: 0.0,
            idle_samples: 0,
        }
    }

    fn clear(&mut self) {
        self.active = false;
        self.gate = false;
        self.sustained = false;
        self.velocity = 0.0;
        self.age = 0;
        for b in &mut self.bodies {
            b.clear();
        }
        for nl in &mut self.edge_nl {
            nl.clear();
        }
        self.mallet_phase = 1.0;
        self.mallet_amp = 0.0;
        self.mallet_target_body = 0;
        self.mallet_lp = 0.0;
        self.knock_env = 0.0;
        self.knock_svf.clear();
        self.bow_env = 0.0;
        self.idle_samples = 0;
    }

    fn trigger_mallet(&mut self, target_body: usize, velocity: f32, hardness: f32, sample_rate: f32) {
        let vel = velocity.clamp(0.05, 1.0);
        // Velocity-to-brightness: softer strikes have longer contact time and warmer spectrum
        let eff_hard = (hardness.clamp(0.0, 1.0) * (0.55 + 0.55 * vel)).clamp(0.0, 1.0);
        let contact_s = 0.0055 - 0.0049 * eff_hard;
        let contact_samples = (contact_s * sample_rate).max(6.0);
        self.mallet_phase = 0.0;
        self.mallet_inc = 1.0 / contact_samples;
        // Scale impulse amplitude inversely with pulse width so total delivered momentum stays musical
        self.mallet_amp = vel * (1.85 / contact_samples.sqrt());
        self.mallet_target_body = target_body % COUPLED4_BODIES_PER_VOICE;
        self.knock_env = vel;
        self.idle_samples = 0;
    }
}

// ============================================================================
// Main Instrument Engine (`SympCoupled4Engine`)
// ============================================================================

/// **SYMP Coupled-4** — 4-Body Coupled Physical Modeling Synthesizer.
pub struct SympCoupled4Engine {
    sample_rate: f32,
    params: [f32; COUPLED4_PARAM_COUNT],
    seq_pattern: [u8; 8],
    tuning_dirty: bool,

    voices: [Coupled4Voice; COUPLED4_MAX_VOICES],
    voice_age_counter: u64,
    last_note: u8,

    // Expressive MIDI state
    pitch_bend_semi: f32,
    mod_wheel: f32,
    expression: f32,
    channel_pressure: f32,
    sustain_pedal: bool,

    // 8-step physical mallet sequencer
    seq_phase: f32,
    seq_step: usize,

    // Deterministic PRNG & output conditioning
    rng: DetRng,
    dc_l: SrDcBlocker,
    dc_r: SrDcBlocker,
    reverb: Box<PlateReverb>,
}

impl SympCoupled4Engine {
    /// Construct a new `SympCoupled4Engine` at `sample_rate` Hz with Preset 0 loaded.
    pub fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.clamp(8_000.0, 192_000.0);
        let mut params = [0.0_f32; COUPLED4_PARAM_COUNT];
        for i in 0..COUPLED4_PARAM_COUNT {
            params[i] = COUPLED4_PARAM_SPECS[i].default;
        }
        let mut engine = Self {
            sample_rate: sr,
            params,
            seq_pattern: COUPLED4_PRESETS[0].seq_pattern,
            tuning_dirty: true,
            voices: [Coupled4Voice::new(); COUPLED4_MAX_VOICES],
            voice_age_counter: 0,
            last_note: 60,
            pitch_bend_semi: 0.0,
            mod_wheel: 0.0,
            expression: 1.0,
            channel_pressure: 0.0,
            sustain_pedal: false,
            seq_phase: 0.0,
            seq_step: 0,
            rng: DetRng::new(BASE_RNG_SEED),
            dc_l: SrDcBlocker::new(sr, 15.0),
            dc_r: SrDcBlocker::new(sr, 15.0),
            reverb: Box::new(PlateReverb::new(sr)),
        };
        engine.load_preset(0);
        engine
    }

    #[inline]
    fn body_kind(&self, idx: usize) -> CoupledBodyKind {
        let v = self.params[idx].round().clamp(0.0, 5.0) as usize;
        CoupledBodyKind::from_index(v)
    }

    #[inline]
    fn coupling_graph(&self) -> CouplingGraph {
        let v = self.params[PARAM_COUPLING_GRAPH as usize].round().clamp(0.0, 3.0) as usize;
        CouplingGraph::from_index(v)
    }

    fn configure_voice_bodies(&mut self, voice_idx: usize) {
        let base_note = self.voices[voice_idx].note as f32 + self.pitch_bend_semi;
        let f0 = midi_note_to_hz(base_note).clamp(24.0, 4200.0);
        let decay = self.params[PARAM_GLOBAL_DECAY as usize];
        let inharm = (self.params[PARAM_INHARMONICITY as usize] + self.mod_wheel * 0.25).clamp(0.0, 1.0);
        // Per-voice velocity-to-brightness curve (soft hits warmer, hard hits brighter)
        let vel = self.voices[voice_idx].velocity.clamp(0.05, 1.0);
        let hardness = (self.params[PARAM_MALLET_HARDNESS as usize] * (0.55 + 0.55 * vel)).clamp(0.0, 1.0);
        let sr = self.sample_rate;

        let pitch_ratios = [
            1.0,
            semitones_to_ratio(self.params[PARAM_BODY1_PITCH_RATIO as usize]),
            semitones_to_ratio(self.params[PARAM_BODY2_PITCH_RATIO as usize]),
            semitones_to_ratio(self.params[PARAM_BODY3_PITCH_RATIO as usize]),
        ];

        for b in 0..COUPLED4_BODIES_PER_VOICE {
            let kind = self.body_kind(b);
            let bf = (f0 * pitch_ratios[b]).clamp(20.0, sr * 0.40);
            self.voices[voice_idx].bodies[b].configure(kind, bf, decay, inharm, hardness, b, sr);
        }
    }

    fn reconfigure_all_active_voices(&mut self) {
        for v in 0..COUPLED4_MAX_VOICES {
            if self.voices[v].active {
                self.configure_voice_bodies(v);
            }
        }
        self.tuning_dirty = false;
    }

    fn allocate_voice(&mut self, note: u8) -> usize {
        // 1. Reuse existing voice playing the same note
        for i in 0..COUPLED4_MAX_VOICES {
            if self.voices[i].active && self.voices[i].note == note {
                return i;
            }
        }
        // 2. Use first inactive voice
        for i in 0..COUPLED4_MAX_VOICES {
            if !self.voices[i].active {
                return i;
            }
        }
        // 3. Steal oldest released voice, or oldest active voice
        let mut best_released: Option<(usize, u64)> = None;
        let mut oldest_any = (0usize, u64::MAX);
        for i in 0..COUPLED4_MAX_VOICES {
            let age = self.voices[i].age;
            if !self.voices[i].gate {
                if best_released.map_or(true, |(_, a)| age < a) {
                    best_released = Some((i, age));
                }
            }
            if age < oldest_any.1 {
                oldest_any = (i, age);
            }
        }
        best_released.map_or(oldest_any.0, |(idx, _)| idx)
    }

    fn handle_note_on(&mut self, note: u8, velocity: f32) {
        if velocity <= 0.0 {
            self.handle_note_off(note);
            return;
        }
        let idx = self.allocate_voice(note);
        self.voice_age_counter = self.voice_age_counter.wrapping_add(1);
        self.last_note = note;

        let was_same_note = self.voices[idx].active && self.voices[idx].note == note;
        if !was_same_note {
            self.voices[idx].clear();
        }
        self.voices[idx].active = true;
        self.voices[idx].gate = true;
        self.voices[idx].sustained = false;
        self.voices[idx].note = note;
        self.voices[idx].velocity = velocity.clamp(0.05, 1.0);
        self.voices[idx].age = self.voice_age_counter;

        self.configure_voice_bodies(idx);
        let hardness = self.params[PARAM_MALLET_HARDNESS as usize];
        self.voices[idx].trigger_mallet(0, velocity, hardness, self.sample_rate);
    }

    fn handle_note_off(&mut self, note: u8) {
        for v in &mut self.voices {
            if v.active && v.note == note {
                if self.sustain_pedal {
                    v.sustained = true;
                } else {
                    v.gate = false;
                }
            }
        }
    }

    fn handle_event(&mut self, kind: SympEventKind) {
        match kind {
            SympEventKind::NoteOn { note, velocity } => self.handle_note_on(note, velocity),
            SympEventKind::NoteOff { note } => self.handle_note_off(note),
            SympEventKind::PitchBend { semitones } => {
                self.pitch_bend_semi = semitones.clamp(-24.0, 24.0);
                self.tuning_dirty = true;
            }
            SympEventKind::ControlChange { cc, value } => {
                let val = value.clamp(0.0, 1.0);
                match cc {
                    1 => {
                        self.mod_wheel = val;
                        self.tuning_dirty = true;
                    }
                    7 => self.set_param(PARAM_MASTER, val),
                    11 => self.expression = 0.15 + 0.85 * val,
                    64 => {
                        let down = val >= 0.5;
                        if self.sustain_pedal && !down {
                            for v in &mut self.voices {
                                if v.sustained {
                                    v.sustained = false;
                                    v.gate = false;
                                }
                            }
                        }
                        self.sustain_pedal = down;
                    }
                    120 | 123 => {
                        for v in &mut self.voices {
                            v.gate = false;
                            v.sustained = false;
                            if cc == 120 {
                                v.clear();
                            }
                        }
                    }
                    _ => {}
                }
            }
            SympEventKind::ChannelPressure { pressure } => {
                self.channel_pressure = pressure.clamp(0.0, 1.0);
            }
            SympEventKind::ParamSet { .. } => {}
            _ => {}
        }
    }

    fn step_sequencer(&mut self) {
        let rate = self.params[PARAM_STEP_SEQ_RATE as usize];
        if rate <= 0.01 {
            return;
        }
        self.seq_phase += rate / self.sample_rate;
        if self.seq_phase >= 1.0 {
            self.seq_phase -= 1.0;
            let step = self.seq_step & 7;
            self.seq_step = (self.seq_step + 1) & 7;
            let accent = self.seq_pattern[step];
            if accent > 0 {
                // Find most recently triggered active voice to re-strike physically
                let mut target_voice: Option<usize> = None;
                let mut newest_age = 0u64;
                for i in 0..COUPLED4_MAX_VOICES {
                    if self.voices[i].active && self.voices[i].age >= newest_age {
                        newest_age = self.voices[i].age;
                        target_voice = Some(i);
                    }
                }
                if let Some(vi) = target_voice {
                    let vel = (0.35 + 0.16 * (accent as f32)).clamp(0.2, 1.0)
                        * self.voices[vi].velocity.max(0.45);
                    let target_body = step % COUPLED4_BODIES_PER_VOICE;
                    let hardness = self.params[PARAM_MALLET_HARDNESS as usize];
                    self.voices[vi].trigger_mallet(target_body, vel, hardness, self.sample_rate);
                }
            }
        }
    }
}

impl SympInstrument for SympCoupled4Engine {
    fn instrument_id(&self) -> &'static str {
        "org.symp.coupled4"
    }

    fn display_name(&self) -> &'static str {
        "SYMP Coupled-4"
    }

    fn category(&self) -> &'static str {
        "Physical"
    }

    fn param_specs(&self) -> &'static [ParamSpec] {
        &COUPLED4_PARAM_SPECS
    }

    fn get_param(&self, id: u32) -> f32 {
        let idx = id as usize;
        if idx < COUPLED4_PARAM_COUNT {
            self.params[idx]
        } else {
            0.0
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let idx = id as usize;
        if idx >= COUPLED4_PARAM_COUNT {
            return;
        }
        let clamped = COUPLED4_PARAM_SPECS[idx].clamp(value);
        if (self.params[idx] - clamped).abs() > 1e-7 {
            self.params[idx] = clamped;
            if matches!(
                id,
                PARAM_BODY0_KIND
                    | PARAM_BODY1_KIND
                    | PARAM_BODY2_KIND
                    | PARAM_BODY3_KIND
                    | PARAM_BODY1_PITCH_RATIO
                    | PARAM_BODY2_PITCH_RATIO
                    | PARAM_BODY3_PITCH_RATIO
                    | PARAM_MALLET_HARDNESS
                    | PARAM_GLOBAL_DECAY
                    | PARAM_INHARMONICITY
            ) {
                self.tuning_dirty = true;
            }
        }
    }

    fn preset_count(&self) -> usize {
        COUPLED4_PRESET_COUNT
    }

    fn preset_meta(&self, index: usize) -> PresetMeta {
        let idx = index.min(COUPLED4_PRESET_COUNT - 1);
        let p = &COUPLED4_PRESETS[idx];
        PresetMeta {
            index: idx,
            name: p.name,
            category: p.category,
            author: "Project SYMP",
        }
    }

    fn load_preset(&mut self, index: usize) {
        let idx = index.min(COUPLED4_PRESET_COUNT - 1);
        let p = &COUPLED4_PRESETS[idx];
        self.params[PARAM_BODY0_KIND as usize] = p.body_kinds[0].index() as f32;
        self.params[PARAM_BODY1_KIND as usize] = p.body_kinds[1].index() as f32;
        self.params[PARAM_BODY2_KIND as usize] = p.body_kinds[2].index() as f32;
        self.params[PARAM_BODY3_KIND as usize] = p.body_kinds[3].index() as f32;
        self.params[PARAM_COUPLING_GRAPH as usize] = p.coupling_graph.index() as f32;
        self.params[PARAM_COUPLING_STIFFNESS as usize] = p.coupling_stiffness;
        self.params[PARAM_COUPLING_DAMPING as usize] = p.coupling_damping;
        self.params[PARAM_BRIDGE_NONLINEARITY as usize] = p.bridge_nonlinearity;
        self.params[PARAM_BODY1_PITCH_RATIO as usize] = p.body_pitch_semi[0];
        self.params[PARAM_BODY2_PITCH_RATIO as usize] = p.body_pitch_semi[1];
        self.params[PARAM_BODY3_PITCH_RATIO as usize] = p.body_pitch_semi[2];
        self.params[PARAM_MALLET_HARDNESS as usize] = p.mallet_hardness;
        self.params[PARAM_CONTINUOUS_BOW as usize] = p.continuous_bow;
        self.params[PARAM_GLOBAL_DECAY as usize] = p.global_decay;
        self.params[PARAM_INHARMONICITY as usize] = p.inharmonicity;
        self.params[PARAM_STEP_SEQ_RATE as usize] = p.step_seq_rate;
        self.params[PARAM_ROOM_MIX as usize] = p.room_mix;
        self.params[PARAM_MASTER as usize] = p.master;
        self.seq_pattern = p.seq_pattern;
        self.tuning_dirty = true;
    }

    fn set_sample_rate(&mut self, sr: f32) {
        let sr = sr.clamp(8_000.0, 192_000.0);
        self.sample_rate = sr;
        self.dc_l.set_sample_rate(sr, 15.0);
        self.dc_r.set_sample_rate(sr, 15.0);
        self.reverb.set_sample_rate(sr);
        self.tuning_dirty = true;
    }

    fn reset(&mut self) {
        for v in &mut self.voices {
            v.clear();
        }
        self.voice_age_counter = 0;
        self.last_note = 60;
        self.pitch_bend_semi = 0.0;
        self.mod_wheel = 0.0;
        self.expression = 1.0;
        self.channel_pressure = 0.0;
        self.sustain_pedal = false;
        self.seq_phase = 0.0;
        self.seq_step = 0;
        self.rng = DetRng::new(BASE_RNG_SEED);
        self.dc_l.clear();
        self.dc_r.clear();
        *self.reverb = PlateReverb::new(self.sample_rate);
        self.tuning_dirty = true;
    }

    fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        let n = out_l.len().min(out_r.len());
        if n == 0 {
            return;
        }

        let sr = self.sample_rate;
        let sr_scale = (48_000.0 / sr).clamp(0.25, 1.25);

        let graph = self.coupling_graph();
        let edge_mask = graph.edge_mask();
        let inv_deg = 1.0 / graph.max_degree();

        // Strictly passive discrete-time spring stiffness k_c and junction damping c_c
        let stiffness_param = self.params[PARAM_COUPLING_STIFFNESS as usize];
        let damping_param = self.params[PARAM_COUPLING_DAMPING as usize];
        let bridge_nl = self.params[PARAM_BRIDGE_NONLINEARITY as usize];
        let hardness = self.params[PARAM_MALLET_HARDNESS as usize];
        let bow_param = (self.params[PARAM_CONTINUOUS_BOW as usize] + self.channel_pressure * 0.35)
            .clamp(0.0, 1.0);
        let room_mix = self.params[PARAM_ROOM_MIX as usize];
        let master = self.params[PARAM_MASTER as usize] * self.expression;

        let k_c = stiffness_param * 0.22 * inv_deg * sr_scale;
        // Always retain a tiny passive junction dissipation floor when stiffness > 0
        let c_c = (0.012 + damping_param * 0.16) * inv_deg * sr_scale;

        // Sample-rate-invariant bow envelope slew & woody body-knock decay coefficients
        let bow_attack = 1.0 - (-1.0 / (0.045 * sr)).exp();
        let bow_release = 1.0 - (-1.0 / (0.080 * sr)).exp();
        let knock_decay = (-1.0 / (0.032 * sr)).exp();
        let body0_woody = matches!(
            self.body_kind(0),
            CoupledBodyKind::String | CoupledBodyKind::Bar | CoupledBodyKind::Membrane
        );
        let woody_knock_gain = if body0_woody {
            (0.14 * (1.0 - 0.45 * hardness) * (1.0 - 0.65 * bow_param)).max(0.0)
        } else {
            0.0
        };
        // Mallet contact noise filter coefficient
        let mallet_lp_a = (-TAU * (600.0 + 7400.0 * hardness) / sr)
            .exp()
            .clamp(0.05, 0.98);

        let mut event_idx = 0usize;

        for s in 0..n {
            while event_idx < events.len() && (events[event_idx].sample_offset as usize) <= s {
                self.handle_event(events[event_idx].kind);
                event_idx += 1;
            }

            if self.tuning_dirty {
                self.reconfigure_all_active_voices();
            }

            self.step_sequencer();

            let mut mix_l = 0.0_f32;
            let mut mix_r = 0.0_f32;

            for v_idx in 0..COUPLED4_MAX_VOICES {
                if !self.voices[v_idx].active {
                    continue;
                }

                // Draw deterministic noise outside mutable voice borrow
                let noise = self.rng.next_bipolar();

                let voice = &mut self.voices[v_idx];

                // 1. Sample current bridge displacement X_b and velocity V_b for all 4 bodies
                let mut x_b = [0.0_f32; COUPLED4_BODIES_PER_VOICE];
                let mut v_b = [0.0_f32; COUPLED4_BODIES_PER_VOICE];
                for b in 0..COUPLED4_BODIES_PER_VOICE {
                    let (xb, vb) = voice.bodies[b].bridge_state();
                    x_b[b] = xb;
                    v_b[b] = vb;
                }

                // 2. Bidirectional passive coupling solver across active edges of CouplingGraph
                let mut coupling_f = [0.0_f32; COUPLED4_BODIES_PER_VOICE];
                for e in 0..COUPLED4_MAX_EDGES {
                    if (edge_mask & (1 << e)) == 0 {
                        continue;
                    }
                    let (i, j) = ALL_EDGES[e];
                    let dx = x_b[j] - x_b[i];
                    let dv = v_b[j] - v_b[i];

                    let spring_term = if bridge_nl > 1e-4 {
                        let drive = 1.0 + 4.5 * bridge_nl;
                        let nl_dx = voice.edge_nl[e].process(dx * drive) / drive;
                        dx * (1.0 - bridge_nl) + nl_dx * bridge_nl
                    } else {
                        dx
                    };

                    let f_ij = k_c * spring_term + c_c * dv;
                    coupling_f[i] += f_ij;
                    coupling_f[j] -= f_ij;
                }

                // 3. Mallet strike exciter (raised-cosine contact pulse + filtered transient)
                let mut mallet_f = [0.0_f32; COUPLED4_BODIES_PER_VOICE];
                if voice.mallet_phase < 1.0 {
                    let pulse = (voice.mallet_phase * PI).sin();
                    let raw_click = noise * (0.12 + 0.38 * hardness);
                    voice.mallet_lp = (1.0 - mallet_lp_a) * raw_click + mallet_lp_a * voice.mallet_lp;
                    let strike = voice.mallet_amp * (pulse + voice.mallet_lp * pulse);
                    let tb = voice.mallet_target_body;
                    mallet_f[tb] = strike;
                    // Subtle mechanical frame bleed into neighboring body
                    mallet_f[(tb + 1) & 3] = strike * 0.08;
                    voice.mallet_phase += voice.mallet_inc;
                }

                // 4. Continuous bowed / stick-slip friction exciter (self-limiting passive curve)
                let mut bow_f = [0.0_f32; COUPLED4_BODIES_PER_VOICE];
                let bow_target = if voice.gate && bow_param > 0.005 {
                    bow_param * voice.velocity
                } else {
                    0.0
                };
                let slew = if bow_target > voice.bow_env {
                    bow_attack
                } else {
                    bow_release
                };
                voice.bow_env += slew * (bow_target - voice.bow_env);

                if voice.bow_env > 1e-4 {
                    let v_bow = 0.28 + 0.36 * voice.bow_env;
                    let rosin = 1.0 + 0.14 * noise;
                    let v_rel0 = v_b[0] - v_bow;
                    // Friedlander-style stick-slip: peaks near v_rel=0 and decays to 0 at large |v_rel|
                    let friction0 =
                        -v_rel0 * (-3.8 * v_rel0 * v_rel0).exp() * (0.042 * voice.bow_env * sr_scale) * rosin;
                    bow_f[0] = friction0;
                    if voice.bow_env > 0.35 {
                        let v_rel1 = v_b[1] - v_bow * 0.82;
                        bow_f[1] = -v_rel1
                            * (-4.2 * v_rel1 * v_rel1).exp()
                            * (0.018 * (voice.bow_env - 0.35) * sr_scale)
                            * rosin;
                    }
                }

                // 5. Apply forces, advance exact damped modal rotations, and sum stereo pickups
                let mut voice_energy = 0.0_f32;
                let mut v_l = 0.0_f32;
                let mut v_r = 0.0_f32;
                for b in 0..COUPLED4_BODIES_PER_VOICE {
                    voice.bodies[b].apply_coupling_and_exciter(coupling_f[b], mallet_f[b], bow_f[b]);
                    let (bl, br, be) = voice.bodies[b].step_and_pickup();
                    v_l += bl;
                    v_r += br;
                    voice_energy += be;
                }

                // Woody body-knock thump in first 25-50 ms on plucked/struck wooden/membrane bodies
                voice.knock_env *= knock_decay;
                if woody_knock_gain > 1e-4 && voice.knock_env > 1e-4 {
                    let knock_fc = (135.0 + 1.4 * (voice.note as f32 - 36.0).clamp(0.0, 60.0)).clamp(120.0, 240.0);
                    let knock = voice
                        .knock_svf
                        .process(noise * voice.knock_env, knock_fc, 2.2, SvfMode::Bp12, sr)
                        * woody_knock_gain;
                    v_l += knock * 0.72;
                    v_r += knock * 0.72;
                }

                mix_l += v_l * 0.42;
                mix_r += v_r * 0.42;

                // Voice auto-sleep when silent and ungated
                if !voice.gate && voice.mallet_phase >= 1.0 && voice_energy < 1e-9 {
                    voice.idle_samples = voice.idle_samples.saturating_add(1);
                    if voice.idle_samples > 256 {
                        voice.active = false;
                    }
                } else {
                    voice.idle_samples = 0;
                }
            }

            // Output DC blocking, modulated PlateReverb space, master gain, and soft safety limiter
            let dry_l = self.dc_l.process(mix_l);
            let dry_r = self.dc_r.process(mix_r);

            let (wet_l, wet_r) = self.reverb.process(dry_l, dry_r, 0.62, 0.38);
            let inv_wet = 1.0 - room_mix * 0.45;
            let pre_l = (dry_l * inv_wet + wet_l * room_mix * 0.85) * master;
            let pre_r = (dry_r * inv_wet + wet_r * room_mix * 0.85) * master;

            out_l[s] = soft_limit(pre_l);
            out_r[s] = soft_limit(pre_r);
        }
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn render_blocks(
        engine: &mut SympCoupled4Engine,
        events: &[SympEvent],
        total_samples: usize,
        block_size: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        let mut out_l = vec![0.0_f32; total_samples];
        let mut out_r = vec![0.0_f32; total_samples];
        let mut offset = 0usize;
        while offset < total_samples {
            let len = (total_samples - offset).min(block_size);
            let mut block_events = Vec::new();
            for ev in events {
                let off = ev.sample_offset as usize;
                if off >= offset && off < offset + len {
                    block_events.push(SympEvent {
                        sample_offset: (off - offset) as u32,
                        kind: ev.kind,
                    });
                }
            }
            engine.process(
                &block_events,
                &mut out_l[offset..offset + len],
                &mut out_r[offset..offset + len],
            );
            offset += len;
        }
        (out_l, out_r)
    }

    #[test]
    fn identity_and_param_round_trip() {
        let mut eng = SympCoupled4Engine::new(48_000.0);
        assert_eq!(eng.instrument_id(), "org.symp.coupled4");
        assert_eq!(eng.display_name(), "SYMP Coupled-4");
        assert_eq!(eng.category(), "Physical");
        assert_eq!(eng.param_specs().len(), COUPLED4_PARAM_COUNT);
        assert_eq!(COUPLED4_PARAM_COUNT, 18);
        assert_eq!(eng.preset_count(), COUPLED4_PRESET_COUNT);
        assert_eq!(COUPLED4_PRESET_COUNT, 12);

        for spec in eng.param_specs() {
            let mid = if spec.is_stepped {
                ((spec.min + spec.max) * 0.5).round()
            } else {
                spec.min + (spec.max - spec.min) * 0.63
            };
            eng.set_param(spec.id, mid);
            let got = eng.get_param(spec.id);
            assert!(
                (got - mid).abs() < 1e-5,
                "param {} ({}) round-trip mismatch: set {}, got {}",
                spec.id,
                spec.name,
                mid,
                got
            );

            // Clamping checks
            eng.set_param(spec.id, spec.min - 100.0);
            assert!((eng.get_param(spec.id) - spec.min).abs() < 1e-5);
            eng.set_param(spec.id, spec.max + 100.0);
            assert!((eng.get_param(spec.id) - spec.max).abs() < 1e-5);
        }
    }

    #[test]
    fn all_presets_render_finite_bounded_audible_at_48k_and_96k() {
        for &sr in &[48_000.0_f32, 96_000.0_f32] {
            let mut eng = SympCoupled4Engine::new(sr);
            let total = (sr * 0.35) as usize;
            let events = [
                SympEvent {
                    sample_offset: 0,
                    kind: SympEventKind::NoteOn {
                        note: 60,
                        velocity: 0.85,
                    },
                },
                SympEvent {
                    sample_offset: (sr * 0.25) as u32,
                    kind: SympEventKind::NoteOff { note: 60 },
                },
            ];

            for p in 0..eng.preset_count() {
                eng.load_preset(p);
                eng.reset();
                let (l, r) = render_blocks(&mut eng, &events, total, 256);

                let mut peak = 0.0_f32;
                let mut sum_sq = 0.0_f32;
                for i in 0..total {
                    assert!(
                        l[i].is_finite() && r[i].is_finite(),
                        "Non-finite output on preset {} at {} Hz",
                        p,
                        sr
                    );
                    peak = peak.max(l[i].abs()).max(r[i].abs());
                    sum_sq += l[i] * l[i] + r[i] * r[i];
                }
                let rms = (sum_sq / (2 * total) as f32).sqrt();
                assert!(
                    peak <= 1.0,
                    "Peak {} exceeded 1.0 on preset {} at {} Hz",
                    peak,
                    p,
                    sr
                );
                assert!(
                    rms > 1e-4,
                    "Preset {} ({}) was silent (rms={}) at {} Hz",
                    p,
                    eng.preset_meta(p).name,
                    rms,
                    sr
                );
            }
        }
    }

    #[test]
    fn energy_stability_max_coupling_and_continuous_bow_two_seconds() {
        for &graph in &[
            CouplingGraph::Chain,
            CouplingGraph::Star,
            CouplingGraph::Ring,
            CouplingGraph::AllToAll,
        ] {
            let sr = 48_000.0_f32;
            let mut eng = SympCoupled4Engine::new(sr);
            eng.set_param(PARAM_COUPLING_GRAPH, graph.index() as f32);
            eng.set_param(PARAM_COUPLING_STIFFNESS, 1.0);
            eng.set_param(PARAM_COUPLING_DAMPING, 0.0);
            eng.set_param(PARAM_BRIDGE_NONLINEARITY, 1.0);
            eng.set_param(PARAM_CONTINUOUS_BOW, 1.0);
            eng.set_param(PARAM_GLOBAL_DECAY, 6.0);
            eng.set_param(PARAM_MASTER, 1.0);

            let events = [
                SympEvent {
                    sample_offset: 0,
                    kind: SympEventKind::NoteOn {
                        note: 57,
                        velocity: 1.0,
                    },
                },
                SympEvent {
                    sample_offset: 64,
                    kind: SympEventKind::NoteOn {
                        note: 64,
                        velocity: 1.0,
                    },
                },
            ];

            let total = (sr * 2.0) as usize;
            let (l, r) = render_blocks(&mut eng, &events, total, 512);

            let mut peak = 0.0_f32;
            let mut sum_sq = 0.0_f32;
            for i in 0..total {
                assert!(
                    l[i].is_finite() && r[i].is_finite(),
                    "Divergence on graph {:?} at sample {}",
                    graph,
                    i
                );
                peak = peak.max(l[i].abs()).max(r[i].abs());
                sum_sq += l[i] * l[i] + r[i] * r[i];
            }
            let rms = (sum_sq / (2 * total) as f32).sqrt();
            assert!(peak <= 1.0, "Peak {} > 1.0 on graph {:?}", peak, graph);
            assert!(rms > 1e-3, "Too quiet (rms={}) under max bow on {:?}", rms, graph);
        }
    }

    #[test]
    fn bit_determinism_across_reset() {
        let mut eng = SympCoupled4Engine::new(48_000.0);
        eng.load_preset(11); // Evolving Sequenced Bodies (exercises sequencer + bow + mallet + reverb)
        let events = [SympEvent {
            sample_offset: 0,
            kind: SympEventKind::NoteOn {
                note: 62,
                velocity: 0.9,
            },
        }];

        eng.reset();
        let (l1, r1) = render_blocks(&mut eng, &events, 16_384, 256);

        eng.reset();
        let (l2, r2) = render_blocks(&mut eng, &events, 16_384, 256);

        for i in 0..l1.len() {
            assert_eq!(l1[i].to_bits(), l2[i].to_bits(), "L mismatch at {}", i);
            assert_eq!(r1[i].to_bits(), r2[i].to_bits(), "R mismatch at {}", i);
        }
    }

    #[test]
    fn coupling_transfers_energy_across_all_four_bodies() {
        let mut eng = SympCoupled4Engine::new(48_000.0);
        eng.load_preset(0);
        eng.set_param(PARAM_COUPLING_GRAPH, CouplingGraph::Chain.index() as f32);
        eng.set_param(PARAM_COUPLING_STIFFNESS, 0.75);
        eng.set_param(PARAM_COUPLING_DAMPING, 0.25);
        eng.set_param(PARAM_CONTINUOUS_BOW, 0.0);
        eng.reset();

        let events = [SympEvent {
            sample_offset: 0,
            kind: SympEventKind::NoteOn {
                note: 60,
                velocity: 0.9,
            },
        }];
        let _ = render_blocks(&mut eng, &events, 2048, 256);

        // Verify Body 2 and Body 3 (not directly struck) received real vibrational energy
        let v = &eng.voices[0];
        let mut body_energy = [0.0_f32; COUPLED4_BODIES_PER_VOICE];
        for b in 0..COUPLED4_BODIES_PER_VOICE {
            for m in &v.bodies[b].modes {
                body_energy[b] += m.x * m.x + m.u * m.u;
            }
        }
        assert!(body_energy[0] > 1e-4, "Body 0 should vibrate: {:?}", body_energy);
        assert!(body_energy[1] > 1e-5, "Body 1 should receive energy: {:?}", body_energy);
        assert!(body_energy[2] > 1e-6, "Body 2 should receive energy: {:?}", body_energy);
        assert!(body_energy[3] > 1e-7, "Body 3 should receive energy: {:?}", body_energy);
    }

    #[test]
    fn zero_forbidden_trademarks() {
        let forbidden = [
            "moog",
            "roland",
            "korg",
            "yamaha",
            "prophet",
            "oberheim",
            "juno",
            "jupiter",
            "steinway",
            "fender",
            "gibson",
            "ableton",
            "chromaphone",
            "collision",
            "kaivo",
            "madrona",
            "aas",
        ];

        let eng = SympCoupled4Engine::new(48_000.0);
        let mut strings = vec![
            eng.instrument_id().to_lowercase(),
            eng.display_name().to_lowercase(),
            eng.category().to_lowercase(),
        ];
        for spec in eng.param_specs() {
            strings.push(spec.name.to_lowercase());
            strings.push(spec.group.to_lowercase());
        }
        for i in 0..eng.preset_count() {
            let meta = eng.preset_meta(i);
            strings.push(meta.name.to_lowercase());
            strings.push(meta.category.to_lowercase());
        }

        for s in &strings {
            for bad in &forbidden {
                assert!(
                    !s.contains(bad),
                    "Forbidden trademark '{}' found in '{}'",
                    bad,
                    s
                );
            }
        }
    }
}
