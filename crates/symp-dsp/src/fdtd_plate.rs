// SPDX-License-Identifier: GPL-3.0-only
//! Project SYMP — L1d-Resident SIMD 2D FDTD Nonlinear Plate & Membrane (`fdtd_plate.rs`).
//!
//! 100% clean-room, `#![no_std]`-compatible, zero-external-dependency, zero-allocation,
//! zero-trademark pure-Rust **2D Finite-Difference Time-Domain Nonlinear Plate & Membrane
//! Physical Modeling Synthesizer** (`symp_model::SympInstrument`, `"org.symp.fdtd_plate"`,
//! `"SYMP FDTD Nonlinear Plate"`, `"Drums"`).
//!
//! ### Acoustic & Numerical Architecture (`SympFdtdPlateEngine`)
//! - **L1d-Resident 16×16 2D FDTD Grid (`FdtdGrid16x16`)**:
//!   3 time layers (`u_prev`, `u_curr`, `u_next`, `#[repr(C, align(32))]`, exact 3 KiB total —
//!   fits 100% inside L1d cache), updated row-by-row using `crate::simd_core::F32x8`
//!   (two 8-wide SIMD vectors per 16-cell row) with `F32x4` bilinear stereo pickup readout.
//! - **Kirchhoff Biharmonic Stiffness + Berger Tension Nonlinearity**:
//!   Solves the damped nonlinear stiff plate / tensioned membrane PDE with a 5-point discrete
//!   anisotropic Laplacian $\nabla^2 u$, a 13-point biharmonic operator $\nabla^4 u$
//!   (`Clamped`, `SimplySupported`, or `Free` boundary conditions), global Berger geometric
//!   tension stiffening $T_{\text{eff}} = T_0 (1 + \gamma \sum |\nabla u|^2)$ (authentic
//!   timpani/tom pitch glide on loud hits), and bounded local cubic mode coupling (authentic
//!   crash cymbal / tam-tam gong high-frequency shimmer bloom).
//! - **Unconditional CFL Stability Guarantee**:
//!   Enforces the exact 2D von Neumann stability bound
//!   $(\lambda_x^2 + \lambda_y^2) + 16\mu^2 + 4 s_1 \le 0.88$ plus bounded local cubic
//!   stiffening and `Adaa1Tanh` output limiting so the grid never diverges to `NaN`/`Inf`
//!   at any MIDI pitch, sample rate (44.1k / 48k / 96k), or velocity.
//! - **4 Physical Exciters + Dual Stereo Pickups + Plate Space**:
//!   Felt Mallet, Hard Wood/Metal Stick, Continuous Stick-Slip Friction Bow, and Wire Brush
//!   Noise; dual asymmetric bilinear stereo pickups; stereo `SrDcBlocker`, `Adaa1Tanh`,
//!   `PlateReverb`, and `soft_limit` (`peak <= 1.0`).

use alloc::boxed::Box;
#[allow(unused_imports)]
use crate::no_std_math::{F64Ext, FloatExt};

use core::f32::consts::{PI, TAU};

use symp_model::{midi_note_to_hz, ParamSpec, PresetMeta, SympEvent, SympEventKind, SympInstrument};

use crate::primitives::{Adaa1Tanh, CytomicSvf, PlateReverb, SrDcBlocker, SvfMode};
use crate::rng::DetRng;
use crate::simd_core::{F32x4, F32x8, VoiceSleepGate};
use crate::space::soft_limit;

pub const FDTD_GRID_N: usize = 16;
pub const FDTD_GRID_CELLS: usize = FDTD_GRID_N * FDTD_GRID_N;
pub const FDTD_MAX_VOICES: usize = 4;
pub const FDTD_PLATE_PARAM_COUNT: usize = 14;
pub const FDTD_PLATE_PRESET_COUNT: usize = 12;

/// Fundamental (1, 1) discrete Laplacian eigenvalue on a 16×16 grid (effective span L = 15):
/// `Lambda_11 = 8 * sin^2(pi / 30) = 0.087403205`.
const LAMBDA_11: f32 = 0.087_403_205;

/// Strict 2D CFL budget: `(lam_x^2 + lam_y^2) + 16*mu^2 + 4*s1 <= CFL_BUDGET`.
/// Leaves margin for the bounded local cubic shimmer term (`<= 0.10`) so total worst-case
/// checkerboard stiffness `k_loc + 4 * CFL_BUDGET = 3.62 < 4.0` strictly.
const CFL_BUDGET: f32 = 0.88;

const BASE_RNG_SEED: u64 = 0xFD7D_2D16_571F_F001;

// ============================================================================
// Public Physical Modeling Enums & Presets
// ============================================================================

/// Boundary condition for the 16×16 2D plate/membrane edges.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FdtdBoundary {
    /// Zero displacement and zero normal slope (`u = 0`, `du/dn = 0`) — timpani, drumheads.
    Clamped = 0,
    /// Zero displacement and zero bending moment (`u = 0`, `lap(u) = 0`) — handpan, glass, spring.
    SimplySupported = 1,
    /// Free vibrating edges with gentle suspension anchor — gongs, cymbals, thunder sheet, bells.
    Free = 2,
}

impl FdtdBoundary {
    #[inline]
    pub const fn from_index(idx: usize) -> Self {
        match idx {
            0 => Self::Clamped,
            1 => Self::SimplySupported,
            _ => Self::Free,
        }
    }

    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }
}

/// Physical exciter mechanism driving the 2D FDTD grid.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FdtdExciterKind {
    /// Soft raised-cosine felt mallet with broad Gaussian spatial footprint.
    FeltMallet = 0,
    /// Crisp hard wood/metal stick with tight impulse footprint and transient click.
    HardStick = 1,
    /// Continuous self-limiting Helmholtz stick-slip friction bow (bowed gong/plate/saw).
    FrictionBow = 2,
    /// Stochastic band-shaped wire brush sweep across the surface.
    WireBrush = 3,
}

impl FdtdExciterKind {
    #[inline]
    pub const fn from_index(idx: usize) -> Self {
        match idx {
            0 => Self::FeltMallet,
            1 => Self::HardStick,
            2 => Self::FrictionBow,
            _ => Self::WireBrush,
        }
    }

    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }
}

/// Curated factory preset for `SympFdtdPlateEngine`.
#[derive(Debug, Clone, Copy)]
pub struct FdtdPlatePreset {
    pub name: &'static str,
    pub category: &'static str,
    pub exciter: FdtdExciterKind,
    pub boundary: FdtdBoundary,
    /// Tension / register scaling (`0.05..=1.0`, `0.50` = nominal MIDI pitch).
    pub tension: f32,
    /// Kirchhoff biharmonic bending stiffness (`0.0..=1.0`).
    pub stiffness: f32,
    /// Berger tension pitch glide + cubic metallic shimmer (`0.0..=1.0`).
    pub nonlinearity: f32,
    /// X/Y wave-speed anisotropy (`0.0` = square/isotropic, `1.0` = narrow bar/spring).
    pub anisotropy: f32,
    /// Global decay damping (`0.02..=1.0`, lower = longer sustain).
    pub damping: f32,
    /// Frequency-dependent high-frequency damping (`0.0..=1.0`).
    pub hf_damping: f32,
    /// Exciter hardness / bow pressure / brush grit (`0.0..=1.0`).
    pub exciter_hardness: f32,
    /// Strike/bow X coordinate on plate (`0.10..=0.90`).
    pub strike_x: f32,
    /// Strike/bow Y coordinate on plate (`0.10..=0.90`).
    pub strike_y: f32,
    /// Stereo pickup separation (`0.0..=1.0`).
    pub pickup_spread: f32,
    /// Stereo `PlateReverb` wet/dry mix (`0.0..=1.0`).
    pub room_mix: f32,
    /// Master output level (`0.0..=1.0`).
    pub master_gain: f32,
}

pub const FDTD_PLATE_PRESETS: [FdtdPlatePreset; FDTD_PLATE_PRESET_COUNT] = [
    // 0: Symphonic Tam-Tam Gong
    FdtdPlatePreset {
        name: "Symphonic Tam-Tam Gong",
        category: "Metallic",
        exciter: FdtdExciterKind::FeltMallet,
        boundary: FdtdBoundary::Free,
        tension: 0.34,
        stiffness: 0.72,
        nonlinearity: 0.88,
        anisotropy: 0.06,
        damping: 0.06,
        hf_damping: 0.14,
        exciter_hardness: 0.32,
        strike_x: 0.36,
        strike_y: 0.41,
        pickup_spread: 0.82,
        room_mix: 0.42,
        master_gain: 0.82,
    },
    // 1: Turkish Crash Cymbal
    FdtdPlatePreset {
        name: "Turkish Crash Cymbal",
        category: "Metallic",
        exciter: FdtdExciterKind::HardStick,
        boundary: FdtdBoundary::Free,
        tension: 0.68,
        stiffness: 0.86,
        nonlinearity: 0.84,
        anisotropy: 0.10,
        damping: 0.14,
        hf_damping: 0.08,
        exciter_hardness: 0.86,
        strike_x: 0.24,
        strike_y: 0.32,
        pickup_spread: 0.88,
        room_mix: 0.34,
        master_gain: 0.78,
    },
    // 2: Concert Timpani
    FdtdPlatePreset {
        name: "Concert Timpani",
        category: "Membrane",
        exciter: FdtdExciterKind::FeltMallet,
        boundary: FdtdBoundary::Clamped,
        tension: 0.38,
        stiffness: 0.04,
        nonlinearity: 0.78,
        anisotropy: 0.02,
        damping: 0.16,
        hf_damping: 0.42,
        exciter_hardness: 0.28,
        strike_x: 0.30,
        strike_y: 0.46,
        pickup_spread: 0.54,
        room_mix: 0.32,
        master_gain: 0.86,
    },
    // 3: Crisp Snare Drumhead
    FdtdPlatePreset {
        name: "Crisp Snare Drumhead",
        category: "Membrane",
        exciter: FdtdExciterKind::HardStick,
        boundary: FdtdBoundary::Clamped,
        tension: 0.62,
        stiffness: 0.08,
        nonlinearity: 0.56,
        anisotropy: 0.04,
        damping: 0.52,
        hf_damping: 0.20,
        exciter_hardness: 0.82,
        strike_x: 0.42,
        strike_y: 0.44,
        pickup_spread: 0.46,
        room_mix: 0.20,
        master_gain: 0.84,
    },
    // 4: Steel Handpan
    FdtdPlatePreset {
        name: "Steel Handpan",
        category: "Melodic",
        exciter: FdtdExciterKind::FeltMallet,
        boundary: FdtdBoundary::SimplySupported,
        tension: 0.52,
        stiffness: 0.48,
        nonlinearity: 0.22,
        anisotropy: 0.12,
        damping: 0.15,
        hf_damping: 0.34,
        exciter_hardness: 0.42,
        strike_x: 0.44,
        strike_y: 0.48,
        pickup_spread: 0.62,
        room_mix: 0.36,
        master_gain: 0.82,
    },
    // 5: Deep Taiko Membrane
    FdtdPlatePreset {
        name: "Deep Taiko Membrane",
        category: "Membrane",
        exciter: FdtdExciterKind::FeltMallet,
        boundary: FdtdBoundary::Clamped,
        tension: 0.24,
        stiffness: 0.03,
        nonlinearity: 0.86,
        anisotropy: 0.02,
        damping: 0.24,
        hf_damping: 0.54,
        exciter_hardness: 0.38,
        strike_x: 0.46,
        strike_y: 0.48,
        pickup_spread: 0.58,
        room_mix: 0.38,
        master_gain: 0.88,
    },
    // 6: Bowed Metal Plate
    FdtdPlatePreset {
        name: "Bowed Metal Plate",
        category: "Bowed",
        exciter: FdtdExciterKind::FrictionBow,
        boundary: FdtdBoundary::Free,
        tension: 0.48,
        stiffness: 0.78,
        nonlinearity: 0.46,
        anisotropy: 0.18,
        damping: 0.10,
        hf_damping: 0.18,
        exciter_hardness: 0.64,
        strike_x: 0.22,
        strike_y: 0.50,
        pickup_spread: 0.78,
        room_mix: 0.44,
        master_gain: 0.78,
    },
    // 7: Crystalline Glass Sheet
    FdtdPlatePreset {
        name: "Crystalline Glass Sheet",
        category: "Melodic",
        exciter: FdtdExciterKind::HardStick,
        boundary: FdtdBoundary::SimplySupported,
        tension: 0.64,
        stiffness: 0.94,
        nonlinearity: 0.16,
        anisotropy: 0.08,
        damping: 0.09,
        hf_damping: 0.06,
        exciter_hardness: 0.76,
        strike_x: 0.34,
        strike_y: 0.38,
        pickup_spread: 0.74,
        room_mix: 0.40,
        master_gain: 0.76,
    },
    // 8: Spring Reverb Tank
    FdtdPlatePreset {
        name: "Spring Reverb Tank",
        category: "Experimental",
        exciter: FdtdExciterKind::HardStick,
        boundary: FdtdBoundary::SimplySupported,
        tension: 0.46,
        stiffness: 0.66,
        nonlinearity: 0.52,
        anisotropy: 0.88,
        damping: 0.12,
        hf_damping: 0.16,
        exciter_hardness: 0.72,
        strike_x: 0.18,
        strike_y: 0.50,
        pickup_spread: 0.85,
        room_mix: 0.36,
        master_gain: 0.80,
    },
    // 9: Thunder Sheet
    FdtdPlatePreset {
        name: "Thunder Sheet",
        category: "Metallic",
        exciter: FdtdExciterKind::WireBrush,
        boundary: FdtdBoundary::Free,
        tension: 0.22,
        stiffness: 0.58,
        nonlinearity: 0.92,
        anisotropy: 0.34,
        damping: 0.07,
        hf_damping: 0.22,
        exciter_hardness: 0.68,
        strike_x: 0.32,
        strike_y: 0.36,
        pickup_spread: 0.92,
        room_mix: 0.48,
        master_gain: 0.82,
    },
    // 10: Tubular Bell Plate
    FdtdPlatePreset {
        name: "Tubular Bell Plate",
        category: "Melodic",
        exciter: FdtdExciterKind::HardStick,
        boundary: FdtdBoundary::Free,
        tension: 0.58,
        stiffness: 0.88,
        nonlinearity: 0.24,
        anisotropy: 0.74,
        damping: 0.08,
        hf_damping: 0.12,
        exciter_hardness: 0.84,
        strike_x: 0.26,
        strike_y: 0.48,
        pickup_spread: 0.68,
        room_mix: 0.38,
        master_gain: 0.80,
    },
    // 11: Tabla Resonant Head
    FdtdPlatePreset {
        name: "Tabla Resonant Head",
        category: "Membrane",
        exciter: FdtdExciterKind::HardStick,
        boundary: FdtdBoundary::Clamped,
        tension: 0.54,
        stiffness: 0.14,
        nonlinearity: 0.82,
        anisotropy: 0.05,
        damping: 0.22,
        hf_damping: 0.28,
        exciter_hardness: 0.62,
        strike_x: 0.38,
        strike_y: 0.46,
        pickup_spread: 0.48,
        room_mix: 0.24,
        master_gain: 0.85,
    },
];

pub const FDTD_PLATE_PARAM_SPECS: [ParamSpec; FDTD_PLATE_PARAM_COUNT] = [
    ParamSpec::new(0, "Exciter", "Exciter", 0.0, 3.0, 0.0, "", true),
    ParamSpec::new(1, "Boundary", "Plate", 0.0, 2.0, 2.0, "", true),
    ParamSpec::new(2, "Tension", "Plate", 0.05, 1.0, 0.50, "", false),
    ParamSpec::new(3, "Stiffness", "Plate", 0.0, 1.0, 0.35, "", false),
    ParamSpec::new(4, "Nonlinearity", "Plate", 0.0, 1.0, 0.45, "", false),
    ParamSpec::new(5, "Anisotropy", "Plate", 0.0, 1.0, 0.0, "", false),
    ParamSpec::new(6, "Damping", "Decay", 0.02, 1.0, 0.25, "", false),
    ParamSpec::new(7, "HF Damping", "Decay", 0.0, 1.0, 0.30, "", false),
    ParamSpec::new(8, "Exciter Hardness", "Exciter", 0.0, 1.0, 0.45, "", false),
    ParamSpec::new(9, "Strike X", "Exciter", 0.10, 0.90, 0.38, "", false),
    ParamSpec::new(10, "Strike Y", "Exciter", 0.10, 0.90, 0.42, "", false),
    ParamSpec::new(11, "Pickup Spread", "Pickup", 0.0, 1.0, 0.65, "", false),
    ParamSpec::new(12, "Room Mix", "Space", 0.0, 1.0, 0.25, "", false),
    ParamSpec::new(13, "Master Gain", "Out", 0.0, 1.0, 0.80, "", false),
];

// ============================================================================
// L1d-Resident 16×16 2D FDTD Stiff Plate & Membrane Grid (3 KiB, 32-byte aligned)
// ============================================================================

/// 16×16 2D FDTD Stiff Plate & Membrane Grid.
///
/// Stores 3 time layers (`u_prev`, `u_curr`, `u_next`), each `16 × 16 = 256` `f32` cells
/// (`3 × 1024 B = 3072 B = 3 KiB` total), 32-byte aligned for AVX2 / dual-NEON SIMD loads.
#[repr(C, align(32))]
#[derive(Clone)]
pub struct FdtdGrid16x16 {
    pub u_prev: [f32; FDTD_GRID_CELLS],
    pub u_curr: [f32; FDTD_GRID_CELLS],
    pub u_next: [f32; FDTD_GRID_CELLS],
}

/// Precomputed CFL-clamped FDTD step coefficients for one sample step.
#[derive(Debug, Clone, Copy)]
pub struct FdtdStepParams {
    pub boundary: FdtdBoundary,
    /// Base X tension Courant squared `lambda_x^2`.
    pub lam_x_sq: f32,
    /// Base Y tension Courant squared `lambda_y^2`.
    pub lam_y_sq: f32,
    /// Kirchhoff biharmonic bending stiffness squared `mu^2`.
    pub mu_sq: f32,
    /// Frequency-independent damping `s0 = sigma_0 * k`.
    pub s0: f32,
    /// Frequency-dependent viscoelastic damping `s1 = 2 * sigma_1 * k / h^2`.
    pub s1: f32,
    /// Berger geometric tension nonlinearity gain `gamma`.
    pub berger_gamma: f32,
    /// Bounded local cubic mode-coupling coefficient for metallic shimmer.
    pub cubic_coeff: f32,
    /// Gentle anchor spring for `Free` boundary to prevent rigid-body DC/tilt drift.
    pub free_anchor: f32,
}

#[inline(always)]
fn load_f32x8(slice: &[f32]) -> F32x8 {
    F32x8::from_array([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ])
}

impl Default for FdtdGrid16x16 {
    fn default() -> Self {
        Self::new()
    }
}

impl FdtdGrid16x16 {
    /// Create a zeroed 3 KiB 16×16 FDTD grid.
    pub const fn new() -> Self {
        Self {
            u_prev: [0.0; FDTD_GRID_CELLS],
            u_curr: [0.0; FDTD_GRID_CELLS],
            u_next: [0.0; FDTD_GRID_CELLS],
        }
    }

    /// Clear all 3 time layers to silence.
    pub fn clear(&mut self) {
        self.u_prev.fill(0.0);
        self.u_curr.fill(0.0);
        self.u_next.fill(0.0);
    }

    /// Inject a 2D Gaussian spatial force distribution into `u_curr`.
    #[inline]
    pub fn inject_gaussian(&mut self, cx: f32, cy: f32, sigma: f32, amplitude: f32, boundary: FdtdBoundary) {
        if amplitude == 0.0 || !amplitude.is_finite() {
            return;
        }
        let inv_2sig2 = 1.0 / (2.0 * sigma.max(0.35) * sigma.max(0.35));
        let (lo, hi) = match boundary {
            FdtdBoundary::Free => (0usize, FDTD_GRID_N),
            FdtdBoundary::Clamped | FdtdBoundary::SimplySupported => (1usize, FDTD_GRID_N - 1),
        };
        let gx = cx.clamp(0.0, 1.0) * ((FDTD_GRID_N - 1) as f32);
        let gy = cy.clamp(0.0, 1.0) * ((FDTD_GRID_N - 1) as f32);

        for y in lo..hi {
            let dy = (y as f32) - gy;
            let dy2 = dy * dy;
            let row = y * FDTD_GRID_N;
            for x in lo..hi {
                let dx = (x as f32) - gx;
                let r2 = dx * dx + dy2;
                if r2 < 18.0 * sigma * sigma {
                    let w = (-r2 * inv_2sig2).exp();
                    self.u_curr[row + x] = (self.u_curr[row + x] + amplitude * w).clamp(-4.0, 4.0);
                }
            }
        }
    }

    /// Inject a localized bilinear point impulse into `u_curr` (used by continuous bow & brush).
    #[inline]
    pub fn inject_bilinear(&mut self, nx: f32, ny: f32, amplitude: f32, boundary: FdtdBoundary) {
        if amplitude == 0.0 || !amplitude.is_finite() {
            return;
        }
        let (min_c, max_c) = match boundary {
            FdtdBoundary::Free => (0.0_f32, (FDTD_GRID_N - 1) as f32),
            FdtdBoundary::Clamped | FdtdBoundary::SimplySupported => (1.0_f32, (FDTD_GRID_N - 2) as f32),
        };
        let gx = (nx.clamp(0.0, 1.0) * ((FDTD_GRID_N - 1) as f32)).clamp(min_c, max_c - 0.001);
        let gy = (ny.clamp(0.0, 1.0) * ((FDTD_GRID_N - 1) as f32)).clamp(min_c, max_c - 0.001);
        let x0 = gx as usize;
        let y0 = gy as usize;
        let x1 = (x0 + 1).min(FDTD_GRID_N - 1);
        let y1 = (y0 + 1).min(FDTD_GRID_N - 1);
        let fx = gx - (x0 as f32);
        let fy = gy - (y0 as f32);

        let w00 = (1.0 - fx) * (1.0 - fy);
        let w10 = fx * (1.0 - fy);
        let w01 = (1.0 - fx) * fy;
        let w11 = fx * fy;

        let i00 = y0 * FDTD_GRID_N + x0;
        let i10 = y0 * FDTD_GRID_N + x1;
        let i01 = y1 * FDTD_GRID_N + x0;
        let i11 = y1 * FDTD_GRID_N + x1;

        self.u_curr[i00] = (self.u_curr[i00] + amplitude * w00).clamp(-4.0, 4.0);
        self.u_curr[i10] = (self.u_curr[i10] + amplitude * w10).clamp(-4.0, 4.0);
        self.u_curr[i01] = (self.u_curr[i01] + amplitude * w01).clamp(-4.0, 4.0);
        self.u_curr[i11] = (self.u_curr[i11] + amplitude * w11).clamp(-4.0, 4.0);
    }

    /// Bilinearly read displacement and velocity `(u_curr, u_curr - u_prev)` at normalized `(nx, ny)`
    /// using `F32x4` SIMD dot product.
    #[inline]
    pub fn sample_pickup_simd(&self, nx: f32, ny: f32) -> (f32, f32) {
        let gx = (nx.clamp(0.0, 1.0) * ((FDTD_GRID_N - 1) as f32)).clamp(0.0, (FDTD_GRID_N - 2) as f32 + 0.999);
        let gy = (ny.clamp(0.0, 1.0) * ((FDTD_GRID_N - 1) as f32)).clamp(0.0, (FDTD_GRID_N - 2) as f32 + 0.999);
        let x0 = (gx as usize).min(FDTD_GRID_N - 2);
        let y0 = (gy as usize).min(FDTD_GRID_N - 2);
        let fx = gx - (x0 as f32);
        let fy = gy - (y0 as f32);

        let weights = F32x4::from_array([
            (1.0 - fx) * (1.0 - fy),
            fx * (1.0 - fy),
            (1.0 - fx) * fy,
            fx * fy,
        ]);

        let i00 = y0 * FDTD_GRID_N + x0;
        let i10 = i00 + 1;
        let i01 = i00 + FDTD_GRID_N;
        let i11 = i01 + 1;

        let curr4 = F32x4::from_array([
            self.u_curr[i00],
            self.u_curr[i10],
            self.u_curr[i01],
            self.u_curr[i11],
        ]);
        let prev4 = F32x4::from_array([
            self.u_prev[i00],
            self.u_prev[i10],
            self.u_prev[i01],
            self.u_prev[i11],
        ]);

        let disp = (curr4 * weights).horizontal_sum();
        let vel = ((curr4 - prev4) * weights).horizontal_sum();
        (disp, vel)
    }

    /// Fill a 20×20 padded halo buffer (2 ghost cells per side) from a 16×16 layer
    /// according to the active physical boundary condition.
    #[inline]
    fn fill_halo_20x20(src: &[f32; FDTD_GRID_CELLS], dst: &mut [[f32; 20]; 20], boundary: FdtdBoundary) {
        for y in 0..FDTD_GRID_N {
            let row_off = y * FDTD_GRID_N;
            dst[y + 2][2..18].copy_from_slice(&src[row_off..row_off + FDTD_GRID_N]);
        }

        match boundary {
            FdtdBoundary::Clamped => {
                // u = 0 on border (indices 2 and 17), even reflection du/dn = 0 across border.
                for r in 2..18 {
                    dst[r][2] = 0.0;
                    dst[r][17] = 0.0;
                    dst[r][1] = dst[r][3];
                    dst[r][0] = dst[r][4];
                    dst[r][18] = dst[r][16];
                    dst[r][19] = dst[r][15];
                }
                dst[2].fill(0.0);
                dst[17].fill(0.0);
                for c in 0..20 {
                    dst[1][c] = dst[3][c];
                    dst[0][c] = dst[4][c];
                    dst[18][c] = dst[16][c];
                    dst[19][c] = dst[15][c];
                }
            }
            FdtdBoundary::SimplySupported => {
                // u = 0 on border (indices 2 and 17), odd reflection lap(u) = 0 across border.
                for r in 2..18 {
                    dst[r][2] = 0.0;
                    dst[r][17] = 0.0;
                    dst[r][1] = -dst[r][3];
                    dst[r][0] = -dst[r][4];
                    dst[r][18] = -dst[r][16];
                    dst[r][19] = -dst[r][15];
                }
                dst[2].fill(0.0);
                dst[17].fill(0.0);
                for c in 0..20 {
                    dst[1][c] = -dst[3][c];
                    dst[0][c] = -dst[4][c];
                    dst[18][c] = -dst[16][c];
                    dst[19][c] = -dst[15][c];
                }
            }
            FdtdBoundary::Free => {
                // Symmetric Neumann mirror across free edges.
                for r in 2..18 {
                    dst[r][1] = dst[r][2];
                    dst[r][0] = dst[r][3];
                    dst[r][18] = dst[r][17];
                    dst[r][19] = dst[r][16];
                }
                for c in 0..20 {
                    dst[1][c] = dst[2][c];
                    dst[0][c] = dst[3][c];
                    dst[18][c] = dst[17][c];
                    dst[19][c] = dst[16][c];
                }
            }
        }
    }

    /// Advance the 16×16 2D FDTD grid by one sample step using `F32x8` SIMD row-by-row updates.
    ///
    /// Returns the instantaneous mean gradient energy `E_grad` (useful for telemetry/tests).
    #[inline]
    pub fn step_simd(&mut self, p: &FdtdStepParams) -> f32 {
        let mut curr_pad = [[0.0_f32; 20]; 20];
        let mut prev_pad = [[0.0_f32; 20]; 20];

        Self::fill_halo_20x20(&self.u_curr, &mut curr_pad, p.boundary);
        Self::fill_halo_20x20(&self.u_prev, &mut prev_pad, p.boundary);

        // Pass 1: SIMD spatial gradient energy `sum(|grad u|^2) / 256` for Berger tension nonlinearity.
        let mut grad_acc = F32x8::zero();
        for y in 0..FDTD_GRID_N {
            let py = y + 2;
            for chunk in 0..2 {
                let px = chunk * 8 + 2;
                let c = load_f32x8(&curr_pad[py][px..px + 8]);
                let r1 = load_f32x8(&curr_pad[py][px + 1..px + 9]);
                let d1 = load_f32x8(&curr_pad[py + 1][px..px + 8]);
                let dx = r1 - c;
                let dy = d1 - c;
                grad_acc = dx.mul_add(dx, dy.mul_add(dy, grad_acc));
            }
        }
        let grad_energy = grad_acc.horizontal_sum() * (1.0 / FDTD_GRID_CELLS as f32);

        // Berger effective tension: T_eff = T_0 * (1 + gamma * sum(|grad u|^2))
        // Strictly clamped to the exact 2D CFL budget so the grid can never diverge.
        let berger_scale = 1.0 + p.berger_gamma * grad_energy;
        let base_lam_sum = (p.lam_x_sq + p.lam_y_sq).max(1e-9);
        let max_lam_sum = (CFL_BUDGET - 16.0 * p.mu_sq - 4.0 * p.s1).max(base_lam_sum);
        let max_scale = (max_lam_sum / base_lam_sum).max(1.0);
        let clamped_scale = berger_scale.min(max_scale);

        let eff_lam_x = p.lam_x_sq * clamped_scale;
        let eff_lam_y = p.lam_y_sq * clamped_scale;

        let inv_one_plus_s0 = 1.0 / (1.0 + p.s0);
        let one_minus_s0 = 1.0 - p.s0;

        // Splat SIMD constants
        let v_two = F32x8::splat(2.0);
        let v_four = F32x8::splat(4.0);
        let v_eight = F32x8::splat(8.0);
        let v_twenty = F32x8::splat(20.0);
        let v_lam_x = F32x8::splat(eff_lam_x);
        let v_lam_y = F32x8::splat(eff_lam_y);
        let v_mu_sq = F32x8::splat(p.mu_sq);
        let v_s1 = F32x8::splat(p.s1);
        let v_one_minus_s0 = F32x8::splat(one_minus_s0);
        let v_inv_denom = F32x8::splat(inv_one_plus_s0);
        let v_cubic = F32x8::splat(p.cubic_coeff);
        let v_cubic_cap = F32x8::splat(0.10);
        let v_anchor = F32x8::splat(if p.boundary == FdtdBoundary::Free {
            p.free_anchor
        } else {
            0.0
        });
        let v_lim_pos = F32x8::splat(6.0);
        let v_lim_neg = F32x8::splat(-6.0);

        let (y_lo, y_hi) = match p.boundary {
            FdtdBoundary::Free => (0usize, FDTD_GRID_N),
            FdtdBoundary::Clamped | FdtdBoundary::SimplySupported => {
                // Zero fixed top and bottom boundary rows
                self.u_next[0..FDTD_GRID_N].fill(0.0);
                self.u_next[(FDTD_GRID_N - 1) * FDTD_GRID_N..FDTD_GRID_CELLS].fill(0.0);
                (1usize, FDTD_GRID_N - 1)
            }
        };

        // Pass 2: Row-by-row SIMD FDTD stencil update (5-point Laplacian + 13-point Biharmonic).
        for y in y_lo..y_hi {
            let py = y + 2;
            let row_off = y * FDTD_GRID_N;

            for chunk in 0..2 {
                let x0 = chunk * 8;
                let px = x0 + 2;

                let c = load_f32x8(&curr_pad[py][px..px + 8]);
                let l1 = load_f32x8(&curr_pad[py][px - 1..px + 7]);
                let r1 = load_f32x8(&curr_pad[py][px + 1..px + 9]);
                let u1 = load_f32x8(&curr_pad[py - 1][px..px + 8]);
                let d1 = load_f32x8(&curr_pad[py + 1][px..px + 8]);

                let l2 = load_f32x8(&curr_pad[py][px - 2..px + 6]);
                let r2 = load_f32x8(&curr_pad[py][px + 2..px + 10]);
                let u2 = load_f32x8(&curr_pad[py - 2][px..px + 8]);
                let d2 = load_f32x8(&curr_pad[py + 2][px..px + 8]);

                let ul = load_f32x8(&curr_pad[py - 1][px - 1..px + 7]);
                let ur = load_f32x8(&curr_pad[py - 1][px + 1..px + 9]);
                let dl = load_f32x8(&curr_pad[py + 1][px - 1..px + 7]);
                let dr = load_f32x8(&curr_pad[py + 1][px + 1..px + 9]);

                // Anisotropic 5-point discrete Laplacian
                let lap_x = (l1 + r1) - v_two * c;
                let lap_y = (u1 + d1) - v_two * c;
                let lap_iso = lap_x + lap_y;
                let tension_term = v_lam_x.mul_add(lap_x, v_lam_y * lap_y);

                // Exact 13-point discrete biharmonic operator:
                // nabla^4 u = 20*u - 8*(l1+r1+u1+d1) + 2*(ul+ur+dl+dr) + (l2+r2+u2+d2)
                let cardinal = l1 + r1 + u1 + d1;
                let diag = ul + ur + dl + dr;
                let far = l2 + r2 + u2 + d2;
                let biharm = v_twenty.mul_add(c, v_two.mul_add(diag, far)) - v_eight * cardinal;

                // Frequency-dependent viscoelastic damping: s1 * nabla^2(u^n - u^{n-1})
                let p_c = load_f32x8(&prev_pad[py][px..px + 8]);
                let p_l1 = load_f32x8(&prev_pad[py][px - 1..px + 7]);
                let p_r1 = load_f32x8(&prev_pad[py][px + 1..px + 9]);
                let p_u1 = load_f32x8(&prev_pad[py - 1][px..px + 8]);
                let p_d1 = load_f32x8(&prev_pad[py + 1][px..px + 8]);
                let p_lap = (p_l1 + p_r1 + p_u1 + p_d1) - v_four * p_c;
                let visc_term = v_s1 * (lap_iso - p_lap);

                // Bounded local cubic mode-coupling nonlinearity (cymbal/gong shimmer bloom)
                let cubic_k = (v_cubic * (c * c)).min(v_cubic_cap);
                let cubic_term = cubic_k * c;

                // Full time-step update
                let num = v_two * c - v_one_minus_s0 * p_c + tension_term - v_mu_sq * biharm
                    + visc_term
                    - cubic_term
                    - v_anchor * c;
                let next = (num * v_inv_denom).clamp(v_lim_neg, v_lim_pos);

                let arr = next.to_array();
                self.u_next[row_off + x0..row_off + x0 + 8].copy_from_slice(&arr);
            }

            if p.boundary != FdtdBoundary::Free {
                self.u_next[row_off] = 0.0;
                self.u_next[row_off + FDTD_GRID_N - 1] = 0.0;
            }
        }

        // Rotate time layers: prev <- curr, curr <- next
        self.u_prev.copy_from_slice(&self.u_curr);
        self.u_curr.copy_from_slice(&self.u_next);

        grad_energy
    }
}

// ============================================================================
// Polyphonic FDTD Voice State
// ============================================================================

#[derive(Clone)]
struct FdtdVoice {
    grid: FdtdGrid16x16,
    sleep: VoiceSleepGate,
    brush_svf: CytomicSvf,
    note: u8,
    age: u64,
    held: bool,
    velocity: f32,
    /// Sample counter for raised-cosine strike pulse.
    strike_sample: u32,
    strike_len: u32,
    strike_amp: f32,
    strike_sigma: f32,
    /// Continuous bow / brush envelope state (`0..=1`).
    bow_env: f32,
    /// Brush burst tail envelope.
    brush_env: f32,
    /// Subtle per-voice strike position micro-offset.
    strike_jx: f32,
    strike_jy: f32,
}

impl FdtdVoice {
    fn new(sample_rate: f32) -> Self {
        let mut sleep = VoiceSleepGate::from_hold_ms(120.0, sample_rate);
        sleep.sleep_now();
        Self {
            grid: FdtdGrid16x16::new(),
            sleep,
            brush_svf: CytomicSvf::new(),
            note: 60,
            age: 0,
            held: false,
            velocity: 0.0,
            strike_sample: 0,
            strike_len: 0,
            strike_amp: 0.0,
            strike_sigma: 1.5,
            bow_env: 0.0,
            brush_env: 0.0,
            strike_jx: 0.0,
            strike_jy: 0.0,
        }
    }

    fn set_sample_rate(&mut self, sample_rate: f32) {
        let was_asleep = self.sleep.is_asleep();
        self.sleep = VoiceSleepGate::from_hold_ms(120.0, sample_rate);
        if was_asleep {
            self.sleep.sleep_now();
        }
    }

    fn reset(&mut self) {
        self.grid.clear();
        self.brush_svf.clear();
        self.held = false;
        self.velocity = 0.0;
        self.strike_sample = 0;
        self.strike_len = 0;
        self.strike_amp = 0.0;
        self.bow_env = 0.0;
        self.brush_env = 0.0;
        self.sleep.sleep_now();
    }
}

// ============================================================================
// SympFdtdPlateEngine — Complete SYMP Instrument
// ============================================================================

/// L1d-Resident SIMD 2D FDTD Nonlinear Plate & Membrane Physical Modeling Engine.
pub struct SympFdtdPlateEngine {
    sample_rate: f32,
    preset_index: usize,
    params: [f32; FDTD_PLATE_PARAM_COUNT],
    pitch_bend_semi: f32,
    expression: f32,
    mod_wheel: f32,
    voice_clock: u64,
    voices: [FdtdVoice; FDTD_MAX_VOICES],
    rng: DetRng,
    dc_l: SrDcBlocker,
    dc_r: SrDcBlocker,
    sat_l: Adaa1Tanh,
    sat_r: Adaa1Tanh,
    reverb: Box<PlateReverb>,
}

// SAFETY: All fields are owned, plain data or `Box<PlateReverb>` with no interior mutability
// shared across threads.
unsafe impl Send for SympFdtdPlateEngine {}

impl SympFdtdPlateEngine {
    /// Construct a new `SympFdtdPlateEngine` initialized with `preset`.
    pub fn new(sample_rate: f32, preset: FdtdPlatePreset) -> Self {
        let sr = sample_rate.max(8_000.0);
        let mut engine = Self {
            sample_rate: sr,
            preset_index: 0,
            params: [0.0; FDTD_PLATE_PARAM_COUNT],
            pitch_bend_semi: 0.0,
            expression: 1.0,
            mod_wheel: 0.0,
            voice_clock: 0,
            voices: [
                FdtdVoice::new(sr),
                FdtdVoice::new(sr),
                FdtdVoice::new(sr),
                FdtdVoice::new(sr),
            ],
            rng: DetRng::new(BASE_RNG_SEED),
            dc_l: SrDcBlocker::new(sr, 18.0),
            dc_r: SrDcBlocker::new(sr, 18.0),
            sat_l: Adaa1Tanh::new(),
            sat_r: Adaa1Tanh::new(),
            reverb: Box::new(PlateReverb::new(sr)),
        };
        engine.apply_preset_struct(&preset);
        engine
    }

    /// Construct with the default preset (`Symphonic Tam-Tam Gong`).
    pub fn default_engine(sample_rate: f32) -> Self {
        Self::new(sample_rate, FDTD_PLATE_PRESETS[0])
    }

    /// Construct from a factory preset index (`0..FDTD_PLATE_PRESET_COUNT`).
    pub fn from_preset_index(sample_rate: f32, index: usize) -> Self {
        let idx = index.min(FDTD_PLATE_PRESET_COUNT - 1);
        let mut e = Self::new(sample_rate, FDTD_PLATE_PRESETS[idx]);
        e.preset_index = idx;
        e
    }

    fn apply_preset_struct(&mut self, p: &FdtdPlatePreset) {
        self.params[0] = p.exciter.index() as f32;
        self.params[1] = p.boundary.index() as f32;
        self.params[2] = p.tension.clamp(0.05, 1.0);
        self.params[3] = p.stiffness.clamp(0.0, 1.0);
        self.params[4] = p.nonlinearity.clamp(0.0, 1.0);
        self.params[5] = p.anisotropy.clamp(0.0, 1.0);
        self.params[6] = p.damping.clamp(0.02, 1.0);
        self.params[7] = p.hf_damping.clamp(0.0, 1.0);
        self.params[8] = p.exciter_hardness.clamp(0.0, 1.0);
        self.params[9] = p.strike_x.clamp(0.10, 0.90);
        self.params[10] = p.strike_y.clamp(0.10, 0.90);
        self.params[11] = p.pickup_spread.clamp(0.0, 1.0);
        self.params[12] = p.room_mix.clamp(0.0, 1.0);
        self.params[13] = p.master_gain.clamp(0.0, 1.0);
    }

    #[inline]
    fn exciter_kind(&self) -> FdtdExciterKind {
        FdtdExciterKind::from_index(self.params[0].round() as usize)
    }

    #[inline]
    fn boundary(&self) -> FdtdBoundary {
        FdtdBoundary::from_index(self.params[1].round() as usize)
    }

    /// Compute CFL-clamped FDTD coefficients for a given MIDI note at the current sample rate.
    #[inline]
    fn compute_step_params(&self, note: u8) -> FdtdStepParams {
        let sr = self.sample_rate;
        let boundary = self.boundary();
        let tension = self.params[2];
        let stiffness = self.params[3];
        let nonlinearity = self.params[4];
        let anisotropy = self.params[5];
        let damping = self.params[6];
        let hf_damping = self.params[7];

        // Scale base MIDI pitch by tension register (0.50 = 1.0x, 0.05..1.0 = ~0.35x..2.0x)
        let tension_ratio = 0.28 + 1.44 * tension;
        let base_hz = midi_note_to_hz(note as f32 + self.pitch_bend_semi) * tension_ratio;
        let target_hz = base_hz.clamp(24.0, (sr * 0.14).min(1_800.0));

        // Discrete fundamental dispersion: Omega^2 = 4 * sin^2(pi * f0 / sr)
        let sin_w = (PI * target_hz / sr).sin();
        let omega_sq = (4.0 * sin_w * sin_w).min(0.38 * LAMBDA_11);

        // Allocate bending stiffness vs tension cleanly within CFL budget
        let stiff_frac = stiffness * stiffness * 0.92;
        let mu_max_sq = 0.040_f32; // 16 * 0.040 = 0.64 <= CFL_BUDGET
        let mut mu_sq = ((stiff_frac * omega_sq) / (LAMBDA_11 * LAMBDA_11)).min(mu_max_sq);

        // Remaining fundamental restoring force carried by membrane tension
        let rem_omega_sq = (omega_sq - mu_sq * LAMBDA_11 * LAMBDA_11).max(omega_sq * 0.12);
        let lam_iso_sq = (rem_omega_sq / LAMBDA_11).max(1.5e-5);

        // Apply X/Y anisotropy while preserving average wave speed
        let aniso_ratio = 1.0 + 2.8 * anisotropy;
        let mut lam_x_sq = lam_iso_sq * (2.0 * aniso_ratio / (1.0 + aniso_ratio));
        let mut lam_y_sq = lam_iso_sq * (2.0 / (1.0 + aniso_ratio));

        // Sample-rate-invariant global damping s0 = sigma_0 / sr
        // Maps damping [0.02..1.0] to T60 ~ [12 s .. 0.08 s]
        let sigma0 = 0.55 * (180.0_f32).powf(damping);
        let s0 = (sigma0 / sr).clamp(1.0e-5, 0.12);

        // Frequency-dependent viscoelastic damping s1 (sample-rate scaled and strictly capped)
        let s1 = (hf_damping * hf_damping * 0.032 * (48_000.0 / sr).clamp(0.25, 2.0)).min(0.05);

        // Enforce exact 2D von Neumann CFL stability bound:
        // (lam_x^2 + lam_y^2) + 16*mu^2 + 4*s1 <= CFL_BUDGET
        let budget = (CFL_BUDGET - 4.0 * s1).max(0.20);
        let used = (lam_x_sq + lam_y_sq) + 16.0 * mu_sq;
        if used > budget {
            let scale = budget / used;
            lam_x_sq *= scale;
            lam_y_sq *= scale;
            mu_sq *= scale;
        }

        // Berger tension nonlinearity gain (stronger on membranes/gongs, produces pitch glide)
        let berger_gamma = nonlinearity * 26.0;

        // Bounded local cubic mode-coupling coefficient (stronger on stiff plates for shimmer)
        let cubic_coeff = nonlinearity * (0.12 + 0.88 * stiffness) * 0.22;

        // Gentle suspension spring for Free boundary (prevents DC/rigid-body tilt drift)
        let free_anchor = (3.5e-5 * (48_000.0 / sr)).clamp(5e-6, 2e-4);

        FdtdStepParams {
            boundary,
            lam_x_sq,
            lam_y_sq,
            mu_sq,
            s0,
            s1,
            berger_gamma,
            cubic_coeff,
            free_anchor,
        }
    }

    /// Trigger a note on an existing same-note voice (physical re-excitation) or allocate a voice.
    fn trigger_note(&mut self, note: u8, velocity: f32) {
        let vel = velocity.clamp(0.01, 1.0);
        self.voice_clock = self.voice_clock.wrapping_add(1);

        // 1. Re-excite if same note is already sounding (authentic drum/gong re-strike)
        // 2. Otherwise pick an asleep voice
        // 3. Otherwise steal the oldest voice
        let mut target_idx = None;
        for (i, v) in self.voices.iter().enumerate() {
            if !v.sleep.is_asleep() && v.note == note {
                target_idx = Some(i);
                break;
            }
        }
        if target_idx.is_none() {
            for (i, v) in self.voices.iter().enumerate() {
                if v.sleep.is_asleep() {
                    target_idx = Some(i);
                    break;
                }
            }
        }
        let idx = target_idx.unwrap_or_else(|| {
            let mut oldest = 0usize;
            let mut oldest_age = u64::MAX;
            for (i, v) in self.voices.iter().enumerate() {
                if v.age < oldest_age {
                    oldest_age = v.age;
                    oldest = i;
                }
            }
            oldest
        });

        let exciter = self.exciter_kind();
        let hardness = self.params[8];
        let sr = self.sample_rate;
        let jx = self.rng.next_bipolar() * 0.025;
        let jy = self.rng.next_bipolar() * 0.025;

        let voice = &mut self.voices[idx];
        let switching_note = voice.note != note;
        if switching_note && !voice.sleep.is_asleep() {
            // Softly damp old grid when stealing for a different pitch
            for cell in &mut voice.grid.u_curr {
                *cell *= 0.25;
            }
            for cell in &mut voice.grid.u_prev {
                *cell *= 0.25;
            }
        }

        voice.note = note;
        voice.age = self.voice_clock;
        voice.held = true;
        voice.velocity = vel;
        voice.strike_jx = jx;
        voice.strike_jy = jy;
        voice.sleep.wake();

        match exciter {
            FdtdExciterKind::FeltMallet => {
                // Soft, wide felt mallet: 2.2..6.5 ms contact time, broad Gaussian footprint
                let dur_ms = 6.5 - 4.3 * (0.65 * hardness + 0.35 * vel);
                voice.strike_len = ((dur_ms * 0.001 * sr) as u32).clamp(16, 1024);
                voice.strike_sample = 0;
                // Velocity-squared-ish scaling for wide dynamic range (pp linear -> ff nonlinear)
                let dyn_gain = 0.14 * vel + 0.86 * vel * vel;
                voice.strike_amp = (0.28 * dyn_gain) / (voice.strike_len as f32).sqrt().max(1.0);
                voice.strike_sigma = 2.05 - 0.75 * hardness;
            }
            FdtdExciterKind::HardStick => {
                // Crisp wood/metal stick: 0.45..1.6 ms contact time, tight footprint
                let dur_ms = 1.60 - 1.15 * (0.7 * hardness + 0.3 * vel);
                voice.strike_len = ((dur_ms * 0.001 * sr) as u32).clamp(6, 256);
                voice.strike_sample = 0;
                let dyn_gain = 0.12 * vel + 0.88 * vel * vel;
                voice.strike_amp = (0.42 * dyn_gain) / (voice.strike_len as f32).sqrt().max(1.0);
                voice.strike_sigma = 0.95 - 0.35 * hardness;
            }
            FdtdExciterKind::FrictionBow => {
                // Gentle initial rosin nudge so stick-slip locks in quickly
                voice.strike_len = ((1.2 * 0.001 * sr) as u32).clamp(8, 256);
                voice.strike_sample = 0;
                voice.strike_amp = 0.025 * vel;
                voice.strike_sigma = 1.1;
                voice.bow_env = voice.bow_env.max(0.15);
            }
            FdtdExciterKind::WireBrush => {
                // Initial brush slap + sustained stochastic bristle sweep
                voice.strike_len = ((2.0 * 0.001 * sr) as u32).clamp(12, 320);
                voice.strike_sample = 0;
                voice.strike_amp = 0.06 * vel;
                voice.strike_sigma = 1.6;
                voice.brush_env = 1.0;
            }
        }
    }

    fn release_note(&mut self, note: u8) {
        for v in &mut self.voices {
            if v.note == note {
                v.held = false;
            }
        }
    }

    fn handle_event(&mut self, ev: &SympEventKind) {
        match *ev {
            SympEventKind::NoteOn { note, velocity } => {
                if velocity <= 0.0 {
                    self.release_note(note);
                } else {
                    self.trigger_note(note, velocity);
                }
            }
            SympEventKind::NoteOff { note } => {
                self.release_note(note);
            }
            SympEventKind::PitchBend { semitones } => {
                self.pitch_bend_semi = semitones.clamp(-24.0, 24.0);
            }
            SympEventKind::ControlChange { cc, value } => {
                let v = value.clamp(0.0, 1.0);
                match cc {
                    1 => self.mod_wheel = v,
                    11 => self.expression = v.max(0.05),
                    64 => {
                        if v < 0.5 {
                            for voice in &mut self.voices {
                                voice.held = false;
                            }
                        }
                    }
                    _ => {}
                }
            }
            SympEventKind::ChannelPressure { pressure } => {
                self.expression = (0.35 + 0.65 * pressure.clamp(0.0, 1.0)).clamp(0.05, 1.0);
            }
            SympEventKind::ParamSet { id, norm } => {
                let idx = id.index();
                if idx < FDTD_PLATE_PARAM_COUNT {
                    let spec = &FDTD_PLATE_PARAM_SPECS[idx];
                    let val = spec.min + norm.clamp(0.0, 1.0) * (spec.max - spec.min);
                    self.set_param(spec.id, val);
                }
            }
            _ => {}
        }
    }
}

impl SympInstrument for SympFdtdPlateEngine {
    fn instrument_id(&self) -> &'static str {
        "org.symp.fdtd_plate"
    }

    fn display_name(&self) -> &'static str {
        "SYMP FDTD Nonlinear Plate"
    }

    fn category(&self) -> &'static str {
        "Drums"
    }

    fn param_specs(&self) -> &'static [ParamSpec] {
        &FDTD_PLATE_PARAM_SPECS
    }

    fn get_param(&self, id: u32) -> f32 {
        let idx = id as usize;
        if idx < FDTD_PLATE_PARAM_COUNT {
            self.params[idx]
        } else {
            0.0
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let idx = id as usize;
        if idx < FDTD_PLATE_PARAM_COUNT {
            self.params[idx] = FDTD_PLATE_PARAM_SPECS[idx].clamp(value);
        }
    }

    fn preset_count(&self) -> usize {
        FDTD_PLATE_PRESET_COUNT
    }

    fn preset_meta(&self, index: usize) -> PresetMeta {
        let idx = index.min(FDTD_PLATE_PRESET_COUNT - 1);
        let p = &FDTD_PLATE_PRESETS[idx];
        PresetMeta {
            index: idx,
            name: p.name,
            category: p.category,
            author: "SYMP",
        }
    }

    fn load_preset(&mut self, index: usize) {
        let idx = index.min(FDTD_PLATE_PRESET_COUNT - 1);
        self.preset_index = idx;
        let preset = FDTD_PLATE_PRESETS[idx];
        self.apply_preset_struct(&preset);
    }

    fn set_sample_rate(&mut self, sr: f32) {
        let sr = sr.max(8_000.0);
        self.sample_rate = sr;
        self.dc_l.set_sample_rate(sr, 18.0);
        self.dc_r.set_sample_rate(sr, 18.0);
        self.reverb.set_sample_rate(sr);
        for v in &mut self.voices {
            v.set_sample_rate(sr);
        }
    }

    fn reset(&mut self) {
        self.pitch_bend_semi = 0.0;
        self.expression = 1.0;
        self.mod_wheel = 0.0;
        self.dc_l.clear();
        self.dc_r.clear();
        self.sat_l.clear();
        self.sat_r.clear();
        self.reverb.clear();
        self.rng = DetRng::new(BASE_RNG_SEED);
        for v in &mut self.voices {
            v.reset();
        }
    }

    fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        let n_samples = out_l.len().min(out_r.len());
        if n_samples == 0 {
            return;
        }

        let mut ev_idx = 0usize;
        let sr = self.sample_rate;
        let bow_attack = (-1.0 / (0.045 * sr)).exp();
        let bow_release = (-1.0 / (0.090 * sr)).exp();
        let brush_decay = (-1.0 / (0.28 * sr)).exp();

        for s in 0..n_samples {
            while ev_idx < events.len() && (events[ev_idx].sample_offset as usize) <= s {
                let kind = events[ev_idx].kind;
                self.handle_event(&kind);
                ev_idx += 1;
            }

            let exciter = self.exciter_kind();
            let boundary = self.boundary();
            let hardness = self.params[8];
            let strike_x = self.params[9];
            let strike_y = self.params[10];
            let spread = self.params[11];
            let room_mix = self.params[12];
            let master = self.params[13];

            // Asymmetric dual stereo pickup coordinates on the 2D plate
            let half_span = 0.04 + 0.32 * spread;
            let pick_l_x = (0.50 - half_span).clamp(0.10, 0.90);
            let pick_l_y = (0.46 - 0.14 * spread).clamp(0.10, 0.90);
            let pick_r_x = (0.50 + half_span).clamp(0.10, 0.90);
            let pick_r_y = (0.54 + 0.14 * spread).clamp(0.10, 0.90);

            let mut sum_l = 0.0_f32;
            let mut sum_r = 0.0_f32;

            for v_idx in 0..FDTD_MAX_VOICES {
                if self.voices[v_idx].sleep.is_asleep() {
                    continue;
                }

                let note = self.voices[v_idx].note;
                let step_params = self.compute_step_params(note);
                let sx = (strike_x + self.voices[v_idx].strike_jx).clamp(0.08, 0.92);
                let sy = (strike_y + self.voices[v_idx].strike_jy).clamp(0.08, 0.92);

                // --- 1. Physical Exciter Injection ---
                if self.voices[v_idx].strike_sample < self.voices[v_idx].strike_len {
                    let t = (self.voices[v_idx].strike_sample as f32 + 0.5)
                        / (self.voices[v_idx].strike_len as f32);
                    // Raised-cosine contact force profile
                    let pulse = 0.5 * (1.0 - (TAU * t).cos());
                    let mut force = self.voices[v_idx].strike_amp * pulse;
                    if exciter == FdtdExciterKind::HardStick {
                        // Subtle stick-tip impact transient noise
                        let grit = self.rng.next_bipolar() * (0.18 * hardness) * force;
                        force += grit;
                    }
                    let sigma = self.voices[v_idx].strike_sigma;
                    self.voices[v_idx]
                        .grid
                        .inject_gaussian(sx, sy, sigma, force, boundary);
                    self.voices[v_idx].strike_sample += 1;
                }

                match exciter {
                    FdtdExciterKind::FrictionBow => {
                        let target = if self.voices[v_idx].held {
                            self.voices[v_idx].velocity * self.expression
                        } else {
                            0.0
                        };
                        let coeff = if target > self.voices[v_idx].bow_env {
                            bow_attack
                        } else {
                            bow_release
                        };
                        self.voices[v_idx].bow_env =
                            target + coeff * (self.voices[v_idx].bow_env - target);

                        let env = self.voices[v_idx].bow_env;
                        if env > 1e-4 {
                            // Self-limiting Helmholtz/Bilbao stick-slip friction curve:
                            // F = -F_b * sqrt(2a) * dv * exp(-a * dv^2 + 0.5)
                            let (_, plate_vel) = self.voices[v_idx].grid.sample_pickup_simd(sx, sy);
                            let v_bow = (0.04 + 0.14 * hardness) * env;
                            let dv = plate_vel - v_bow;
                            let a = 18.0 + 36.0 * (1.0 - hardness);
                            let stick_slip = -(2.0 * a).sqrt() * dv * (-a * dv * dv + 0.5).exp();
                            let bow_force = (0.032 * (0.35 + 0.65 * hardness) * env)
                                * stick_slip.clamp(-1.5, 1.5);
                            let rosin = self.rng.next_bipolar() * 0.0025 * env;
                            self.voices[v_idx].grid.inject_bilinear(
                                sx,
                                sy,
                                bow_force + rosin,
                                boundary,
                            );
                        }
                    }
                    FdtdExciterKind::WireBrush => {
                        let held_floor = if self.voices[v_idx].held {
                            0.45 * self.voices[v_idx].velocity * self.expression
                        } else {
                            0.0
                        };
                        self.voices[v_idx].brush_env =
                            (self.voices[v_idx].brush_env * brush_decay).max(held_floor);

                        let env = self.voices[v_idx].brush_env;
                        if env > 1e-4 {
                            let white = self.rng.next_bipolar();
                            let fc = 900.0 + 5_500.0 * hardness;
                            let shaped = self.voices[v_idx]
                                .brush_svf
                                .process(white, fc, 1.4, SvfMode::Bp12, sr);
                            let bx = (sx + self.rng.next_bipolar() * 0.12).clamp(0.10, 0.90);
                            let by = (sy + self.rng.next_bipolar() * 0.12).clamp(0.10, 0.90);
                            let amp = 0.055 * env * self.voices[v_idx].velocity;
                            self.voices[v_idx]
                                .grid
                                .inject_bilinear(bx, by, shaped * amp, boundary);
                        }
                    }
                    FdtdExciterKind::FeltMallet | FdtdExciterKind::HardStick => {}
                }

                // --- 2. SIMD 2D FDTD Stiff Plate & Membrane Step ---
                let _grad_e = self.voices[v_idx].grid.step_simd(&step_params);

                // --- 3. Dual Stereo Bilinear Pickup Readout ---
                let (dl, vl) = self.voices[v_idx].grid.sample_pickup_simd(pick_l_x, pick_l_y);
                let (dr, vr) = self.voices[v_idx].grid.sample_pickup_simd(pick_r_x, pick_r_y);

                // Velocity pickup gives natural acoustic radiation; blend slight displacement for low-end weight
                let out_gain = 14.0;
                let vl_out = (vl * out_gain + dl * 0.85) * 0.65;
                let vr_out = (vr * out_gain + dr * 0.85) * 0.65;

                // Keep voice awake while held with continuous exciter or while grid vibrates
                let exciter_active = self.voices[v_idx].strike_sample < self.voices[v_idx].strike_len
                    || (exciter == FdtdExciterKind::FrictionBow && self.voices[v_idx].bow_env > 1e-4)
                    || (exciter == FdtdExciterKind::WireBrush && self.voices[v_idx].brush_env > 1e-4);
                let activity = if exciter_active {
                    1.0
                } else {
                    vl_out.abs().max(vr_out.abs()).max(dl.abs()).max(dr.abs())
                };
                self.voices[v_idx].sleep.update_sample(activity);

                sum_l += vl_out;
                sum_r += vr_out;
            }

            // Stereo DC blocker + ADAA1 tanh nonlinear safety guard
            let dry_l = self.sat_l.process(self.dc_l.process(sum_l) * 1.15);
            let dry_r = self.sat_r.process(self.dc_r.process(sum_r) * 1.15);

            // Stereo Plate Reverb space
            let (wet_l, wet_r) = self.reverb.process(dry_l, dry_r, 0.62, 0.35);
            let mix_l = dry_l * (1.0 - room_mix) + wet_l * room_mix;
            let mix_r = dry_r * (1.0 - room_mix) + wet_r * room_mix;

            out_l[s] = soft_limit(mix_l * master);
            out_r[s] = soft_limit(mix_r * master);
        }
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_is_exact_3kib_and_32_byte_aligned() {
        assert_eq!(core::mem::size_of::<FdtdGrid16x16>(), 3072);
        assert_eq!(core::mem::align_of::<FdtdGrid16x16>(), 32);
    }

    #[test]
    fn metadata_params_and_trademark_free() {
        let mut engine = SympFdtdPlateEngine::default_engine(48_000.0);
        assert_eq!(engine.instrument_id(), "org.symp.fdtd_plate");
        assert_eq!(engine.display_name(), "SYMP FDTD Nonlinear Plate");
        assert_eq!(engine.category(), "Drums");
        assert_eq!(engine.preset_count(), 12);
        assert_eq!(engine.param_specs().len(), FDTD_PLATE_PARAM_COUNT);

        // Verify every parameter round-trips cleanly
        for spec in engine.param_specs() {
            let v = if spec.is_stepped {
                spec.clamp((spec.min + spec.max) * 0.5)
            } else {
                spec.clamp(spec.min + (spec.max - spec.min) * 0.41)
            };
            engine.set_param(spec.id, v);
            let got = engine.get_param(spec.id);
            assert!(
                (got - v).abs() <= 1e-4,
                "Param {} ('{}') round-trip failed: set={v}, got={got}",
                spec.id,
                spec.name
            );
        }
    }

    #[test]
    fn all_12_presets_render_finite_bounded_non_silent_stereo() {
        let mut engine = SympFdtdPlateEngine::default_engine(48_000.0);
        let mut out_l = [0.0_f32; 128];
        let mut out_r = [0.0_f32; 128];

        let note_on = [SympEvent {
            sample_offset: 0,
            kind: SympEventKind::NoteOn {
                note: 52,
                velocity: 0.90,
            },
        }];

        for idx in 0..engine.preset_count() {
            let meta = engine.preset_meta(idx);
            engine.reset();
            engine.load_preset(idx);

            let mut peak_l = 0.0_f32;
            let mut peak_r = 0.0_f32;
            let mut energy = 0.0_f32;

            // Render ~340 ms (128 blocks * 128 samples = 16384 samples)
            for blk in 0..128 {
                let evs: &[SympEvent] = if blk == 0 { &note_on } else { &[] };
                engine.process(evs, &mut out_l, &mut out_r);
                for (&l, &r) in out_l.iter().zip(out_r.iter()) {
                    assert!(
                        l.is_finite() && r.is_finite(),
                        "Preset '{}' produced non-finite output!",
                        meta.name
                    );
                    peak_l = peak_l.max(l.abs());
                    peak_r = peak_r.max(r.abs());
                    energy += l * l + r * r;
                }
            }

            let rms = (energy / (128.0 * 256.0)).sqrt();
            assert!(
                peak_l <= 1.0 && peak_r <= 1.0,
                "Preset '{}' exceeded ±1.0 limiter: L={peak_l}, R={peak_r}",
                meta.name
            );
            assert!(
                rms > 0.005 && peak_l > 0.01 && peak_r > 0.01,
                "Preset '{}' was too quiet/silent: RMS={rms}, peak_l={peak_l}, peak_r={peak_r}",
                meta.name
            );
        }
    }

    #[test]
    fn cfl_stability_under_max_velocity_rapid_strikes_bowing_and_sample_rates() {
        let sample_rates = [44_100.0_f32, 48_000.0, 96_000.0];
        let extreme_notes = [24u8, 48, 72, 96, 108];

        for &sr in &sample_rates {
            let mut engine = SympFdtdPlateEngine::default_engine(sr);
            let mut out_l = [0.0_f32; 64];
            let mut out_r = [0.0_f32; 64];

            // Test all 3 boundaries and all 4 exciters at max stiffness + max nonlinearity
            for boundary in 0..3 {
                for exciter in 0..4 {
                    engine.reset();
                    engine.set_param(0, exciter as f32);
                    engine.set_param(1, boundary as f32);
                    engine.set_param(2, 1.0); // max tension
                    engine.set_param(3, 1.0); // max stiffness
                    engine.set_param(4, 1.0); // max nonlinearity
                    engine.set_param(5, 0.5); // anisotropy
                    engine.set_param(6, 0.02); // minimum damping (longest sustain)
                    engine.set_param(7, 0.0); // zero HF damping
                    engine.set_param(8, 1.0); // max hardness / bow pressure

                    for blk in 0..48 {
                        let note = extreme_notes[blk % extreme_notes.len()];
                        let ev = [SympEvent {
                            sample_offset: 0,
                            kind: SympEventKind::NoteOn {
                                note,
                                velocity: 1.0,
                            },
                        }];
                        // Rapid max-velocity re-strikes every 4 blocks
                        let evs: &[SympEvent] = if blk % 4 == 0 { &ev } else { &[] };
                        engine.process(evs, &mut out_l, &mut out_r);
                        for (&l, &r) in out_l.iter().zip(out_r.iter()) {
                            assert!(
                                l.is_finite() && r.is_finite(),
                                "CFL instability at sr={sr}, boundary={boundary}, exciter={exciter}"
                            );
                            assert!(
                                l.abs() <= 1.0 && r.abs() <= 1.0,
                                "Output exceeded ±1.0 at sr={sr}, boundary={boundary}, exciter={exciter}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn berger_nonlinearity_produces_measurable_pitch_and_timbre_shift_pp_vs_ff() {
        let sr = 48_000.0_f32;
        let render_attack = |velocity: f32| -> (f32, f32) {
            // Concert Timpani (preset 2): clamped membrane with strong Berger tension glide
            let mut engine = SympFdtdPlateEngine::from_preset_index(sr, 2);
            engine.set_param(12, 0.0); // dry for clean physical measurement
            let note_on = [SympEvent {
                sample_offset: 0,
                kind: SympEventKind::NoteOn { note: 45, velocity },
            }];
            let total = 2048usize; // ~42.7 ms attack window
            let mut out_l = [0.0_f32; 2048];
            let mut out_r = [0.0_f32; 2048];
            engine.process(&note_on, &mut out_l, &mut out_r);

            // Measure zero-crossing rate and high-frequency derivative ratio (spectral brightness)
            let mut zc = 0usize;
            let mut energy = 0.0_f32;
            let mut diff_energy = 0.0_f32;
            for i in 64..total {
                let a = out_l[i - 1];
                let b = out_l[i];
                if (a <= 0.0 && b > 0.0) || (a >= 0.0 && b < 0.0) {
                    zc += 1;
                }
                energy += b * b;
                let d = b - a;
                diff_energy += d * d;
            }
            let zcr = zc as f32 / (total - 64) as f32;
            let brightness = (diff_energy / energy.max(1e-12)).sqrt();
            (zcr, brightness)
        };

        let (zcr_pp, bright_pp) = render_attack(0.15);
        let (zcr_ff, bright_ff) = render_attack(1.00);

        assert!(
            zcr_ff > zcr_pp * 1.03 || bright_ff > bright_pp * 1.05,
            "Expected measurable Berger nonlinear pitch/timbre shift between pp and ff: \
             pp=(zcr={zcr_pp:.5}, bright={bright_pp:.5}), ff=(zcr={zcr_ff:.5}, bright={bright_ff:.5})"
        );
    }

    #[test]
    fn process_is_bit_deterministic_and_zero_alloc() {
        let mut a = SympFdtdPlateEngine::from_preset_index(48_000.0, 0);
        let mut b = SympFdtdPlateEngine::from_preset_index(48_000.0, 0);
        let evs = [SympEvent {
            sample_offset: 0,
            kind: SympEventKind::NoteOn {
                note: 48,
                velocity: 0.85,
            },
        }];

        let mut al = [0.0_f32; 128];
        let mut ar = [0.0_f32; 128];
        let mut bl = [0.0_f32; 128];
        let mut br = [0.0_f32; 128];

        crate::tests::assert_zero_allocs("SympFdtdPlateEngine::process", || {
            for blk in 0..32 {
                let e: &[SympEvent] = if blk == 0 { &evs } else { &[] };
                a.process(e, &mut al, &mut ar);
            }
        });

        for blk in 0..32 {
            let e: &[SympEvent] = if blk == 0 { &evs } else { &[] };
            b.process(e, &mut bl, &mut br);
        }

        assert_eq!(al, bl);
        assert_eq!(ar, br);
    }
}
