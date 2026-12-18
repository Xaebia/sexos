//! VOLKER — Zero-Dependency Pure-Rust Modular Signal Chain, Neural Amp (.nam/.aidax),
//! Partitioned FFT Cab IR, Analog Pedalboard, Dynamics, Dynamic EQ & Studio FX Engine.
//!
//! Licensed under GPL-3.0-or-later.

pub mod acoustic_stage;
pub mod analog;
pub mod chain;
pub mod dsp;
pub mod dynamics;
pub mod effect;
pub mod enhancer;
pub mod eq;
pub mod ir;
pub mod moan;
pub mod modfx;
pub mod neural;
pub mod presets_bank;
pub mod prochannel;
pub mod profiler;
pub mod restore;
pub mod sexos;
pub mod simd;
pub mod space;
pub mod telemetry;
pub mod wear;

#[cfg(target_arch = "wasm32")]
pub mod wasm_rt;

pub use acoustic_stage::{AcousticStage, MicArrayKind, Radiator4, RoomGeometry, RoomMaterial, StagePose};
pub use chain::{SlotId, VolkerChain, NUM_SLOTS, PRESET_NAMES};
pub use dsp::SyncDivision;
pub use effect::{ControlGroup, ControlSpec, VoltEffect};
pub use enhancer::{MorphDelay, QuadraMultiFx, SonicContour};
pub use prochannel::{ProChannel, ProChannelCompMode};
pub use telemetry::VoltTelemetry;
