// SPDX-License-Identifier: GPL-3.0-only
//! Module trait, catalog kinds, and port definitions for EuropaRack.

pub mod amp;
pub mod clock;
pub mod env;
pub mod eurorack;
pub mod filter;
pub mod gen;
pub mod host;
pub mod io;
pub mod midi;
pub mod routing;
pub mod utility_fx;
pub mod vco;
pub mod vocal;
pub mod west_coast;

use crate::signal::{PortKind, SignalBuffer};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PortDesc {
    pub id: u8,
    pub name: &'static str,
    pub kind: PortKind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum ModuleKind {
    TrackIn = 0,
    MasterOut = 1,
    PolyMidiToCv = 2,
    AnalogVco = 3,
    Fm4OpMacro = 4,
    ArielFormantCv = 5,
    LadderVcf = 6,
    StateVariableVcf = 7,
    PolyVca = 8,
    Wavefolder = 9,
    PolyAdsr = 10,
    TempoLfo = 11,
    ClockDivider = 12,
    EuclideanSeq = 13,
    TuringQuantizer = 14,
    SampleAndHoldSlew = 15,
    MatrixMixer = 16,
    StereoDelay = 17,
    ModularPluginHost = 18,
    // West Coast Core
    ComplexDualOsc = 19,
    DualVactrolLpg = 20,
    DualSlopeGen = 21,
    SourceOfUncertainty = 22,
    TouchplateSequencer = 23,
    // East Coast / Utility
    AttenuverterOffset = 24,
    BooleanLogic = 25,
    StereoGranularReverb = 26,
    // Clean-Room Eurorack DSP Engines
    MacroOscillatorI = 27,
    MacroOscillatorII = 28,
    SympatheticModalResonator = 29,
    PhysicalVoiceExciter = 30,
    TextureGranularI = 31,
    TextureGranularII = 32,
}

pub trait Module: Send + Sync {
    fn kind(&self) -> ModuleKind;
    fn inputs(&self) -> &[PortDesc];
    fn outputs(&self) -> &[PortDesc];
    fn param_count(&self) -> usize;
    fn get_param(&self, index: usize) -> f32;
    fn set_param(&mut self, index: usize, value: f32);
    fn reset(&mut self);
    fn process_block(&mut self, inputs: &[SignalBuffer], outputs: &mut [SignalBuffer]);

    fn process_quantum(
        &mut self,
        inputs: &[SignalBuffer],
        outputs: &mut [SignalBuffer],
        frames: usize,
    ) {
        let _ = frames;
        self.process_block(inputs, outputs);
    }

    fn telemetry_led(&self) -> Option<f32> {
        None
    }

    fn master_frame(&self, _frame: usize) -> Option<[f32; 2]> {
        None
    }
}

pub fn create_module(kind: ModuleKind) -> alloc::boxed::Box<dyn Module> {
    match kind {
        ModuleKind::TrackIn => alloc::boxed::Box::new(io::TrackIn::new()),
        ModuleKind::MasterOut => alloc::boxed::Box::new(io::MasterOut::new()),
        ModuleKind::PolyMidiToCv => alloc::boxed::Box::new(midi::PolyMidiToCv::new()),
        ModuleKind::AnalogVco => alloc::boxed::Box::new(vco::AnalogVco::new()),
        ModuleKind::Fm4OpMacro => alloc::boxed::Box::new(vco::Fm4OpMacro::new()),
        ModuleKind::ArielFormantCv => alloc::boxed::Box::new(vocal::ArielFormantCv::new()),
        ModuleKind::LadderVcf => alloc::boxed::Box::new(filter::LadderVcf::new()),
        ModuleKind::StateVariableVcf => alloc::boxed::Box::new(filter::StateVariableVcf::new()),
        ModuleKind::PolyVca => alloc::boxed::Box::new(amp::PolyVca::new()),
        ModuleKind::Wavefolder => alloc::boxed::Box::new(amp::Wavefolder::new()),
        ModuleKind::PolyAdsr => alloc::boxed::Box::new(env::PolyAdsr::new()),
        ModuleKind::TempoLfo => alloc::boxed::Box::new(env::TempoLfo::new()),
        ModuleKind::ClockDivider => alloc::boxed::Box::new(clock::ClockDivider::new()),
        ModuleKind::EuclideanSeq => alloc::boxed::Box::new(clock::EuclideanSeq::new()),
        ModuleKind::TuringQuantizer => alloc::boxed::Box::new(gen::TuringQuantizer::new()),
        ModuleKind::SampleAndHoldSlew => alloc::boxed::Box::new(gen::SampleAndHoldSlew::new()),
        ModuleKind::MatrixMixer => alloc::boxed::Box::new(routing::MatrixMixer::new()),
        ModuleKind::StereoDelay => alloc::boxed::Box::new(routing::StereoDelay::new()),
        ModuleKind::ModularPluginHost => alloc::boxed::Box::new(host::ModularPluginHost::new()),
        ModuleKind::ComplexDualOsc => alloc::boxed::Box::new(west_coast::ComplexDualOsc::new()),
        ModuleKind::DualVactrolLpg => alloc::boxed::Box::new(west_coast::DualVactrolLpg::new()),
        ModuleKind::DualSlopeGen => alloc::boxed::Box::new(west_coast::DualSlopeGen::new()),
        ModuleKind::SourceOfUncertainty => {
            alloc::boxed::Box::new(west_coast::SourceOfUncertainty::new())
        }
        ModuleKind::TouchplateSequencer => {
            alloc::boxed::Box::new(west_coast::TouchplateSequencer::new())
        }
        ModuleKind::AttenuverterOffset => {
            alloc::boxed::Box::new(utility_fx::AttenuverterOffset::new())
        }
        ModuleKind::BooleanLogic => alloc::boxed::Box::new(utility_fx::BooleanLogic::new()),
        ModuleKind::StereoGranularReverb => {
            alloc::boxed::Box::new(utility_fx::StereoGranularReverb::new())
        }
        ModuleKind::MacroOscillatorI => {
            alloc::boxed::Box::new(eurorack::MacroOscillatorI::new())
        }
        ModuleKind::MacroOscillatorII => {
            alloc::boxed::Box::new(eurorack::MacroOscillatorII::new())
        }
        ModuleKind::SympatheticModalResonator => {
            alloc::boxed::Box::new(eurorack::SympatheticModalResonator::new())
        }
        ModuleKind::PhysicalVoiceExciter => {
            alloc::boxed::Box::new(eurorack::PhysicalVoiceExciter::new())
        }
        ModuleKind::TextureGranularI => {
            alloc::boxed::Box::new(eurorack::TextureGranularI::new())
        }
        ModuleKind::TextureGranularII => {
            alloc::boxed::Box::new(eurorack::TextureGranularII::new())
        }
    }
}
