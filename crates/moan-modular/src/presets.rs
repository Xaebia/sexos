// SPDX-License-Identifier: GPL-3.0-only
//! Factory presets for EuropaRack (`moan-modular`).

use crate::graph::{Error, PatchGraph};
use crate::modules::ModuleKind;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FactoryPatch {
    ClassicSubtractiveLead,
    GenerativeTuringChoir,
    EuclideanAcidBassline,
    WestCoastWavefoldPluck,
    ParallelFxSplitter,
    PolyphonicLushPad,
    KrellAutogenerativeLpg,
    WestCoastComplexFold,
    SympatheticResonatorPluck,
    GranularShimmerCloud,
    MacroHarmonicChord,
    TouchplatePolyRhythm,
    BowedPhysicalDrone,
    DualSlopeBouncingBall,
    SteppedUncertaintyMelody,
    CrossModComplexPercussion,
}

impl FactoryPatch {
    pub const ALL: [FactoryPatch; 16] = [
        FactoryPatch::ClassicSubtractiveLead,
        FactoryPatch::GenerativeTuringChoir,
        FactoryPatch::EuclideanAcidBassline,
        FactoryPatch::WestCoastWavefoldPluck,
        FactoryPatch::ParallelFxSplitter,
        FactoryPatch::PolyphonicLushPad,
        FactoryPatch::KrellAutogenerativeLpg,
        FactoryPatch::WestCoastComplexFold,
        FactoryPatch::SympatheticResonatorPluck,
        FactoryPatch::GranularShimmerCloud,
        FactoryPatch::MacroHarmonicChord,
        FactoryPatch::TouchplatePolyRhythm,
        FactoryPatch::BowedPhysicalDrone,
        FactoryPatch::DualSlopeBouncingBall,
        FactoryPatch::SteppedUncertaintyMelody,
        FactoryPatch::CrossModComplexPercussion,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Self::ClassicSubtractiveLead => "Classic Subtractive Lead",
            Self::GenerativeTuringChoir => "Generative Turing Choir (Ariel CV)",
            Self::EuclideanAcidBassline => "Euclidean Acid Bassline",
            Self::WestCoastWavefoldPluck => "West-Coast Wavefold Pluck",
            Self::ParallelFxSplitter => "Parallel FX Splitter",
            Self::PolyphonicLushPad => "Polyphonic Lush Pad",
            Self::KrellAutogenerativeLpg => "Krell Autogenerative LPG",
            Self::WestCoastComplexFold => "West Coast Complex Fold",
            Self::SympatheticResonatorPluck => "Sympathetic Resonator Pluck",
            Self::GranularShimmerCloud => "Granular Shimmer Cloud",
            Self::MacroHarmonicChord => "Macro Harmonic Chord",
            Self::TouchplatePolyRhythm => "Touchplate Poly-Rhythm",
            Self::BowedPhysicalDrone => "Bowed Physical Drone",
            Self::DualSlopeBouncingBall => "Dual Slope Bouncing Ball",
            Self::SteppedUncertaintyMelody => "Stepped Uncertainty Melody",
            Self::CrossModComplexPercussion => "Cross-Mod Complex Percussion",
        }
    }

    pub fn build(self) -> Result<PatchGraph, Error> {
        match self {
            Self::ClassicSubtractiveLead => build_subtractive_lead(),
            Self::GenerativeTuringChoir => build_turing_choir(),
            Self::EuclideanAcidBassline => build_euclidean_acid(),
            Self::WestCoastWavefoldPluck => build_wavefold_pluck(),
            Self::ParallelFxSplitter => build_parallel_fx_splitter(),
            Self::PolyphonicLushPad => build_lush_pad(),
            Self::KrellAutogenerativeLpg => build_krell_autogenerative_lpg(),
            Self::WestCoastComplexFold => build_west_coast_complex_fold(),
            Self::SympatheticResonatorPluck => build_sympathetic_resonator_pluck(),
            Self::GranularShimmerCloud => build_granular_shimmer_cloud(),
            Self::MacroHarmonicChord => build_macro_harmonic_chord(),
            Self::TouchplatePolyRhythm => build_touchplate_polyrhythm(),
            Self::BowedPhysicalDrone => build_bowed_physical_drone(),
            Self::DualSlopeBouncingBall => build_dual_slope_bouncing_ball(),
            Self::SteppedUncertaintyMelody => build_stepped_uncertainty_melody(),
            Self::CrossModComplexPercussion => build_cross_mod_complex_percussion(),
        }
    }
}

fn build_subtractive_lead() -> Result<PatchGraph, Error> {
    let mut g = PatchGraph::new();

    let midi = g.add_module(ModuleKind::PolyMidiToCv)?;
    let vco = g.add_module(ModuleKind::AnalogVco)?;
    let vcf = g.add_module(ModuleKind::LadderVcf)?;
    let adsr = g.add_module(ModuleKind::PolyAdsr)?;
    let vca = g.add_module(ModuleKind::PolyVca)?;
    let out = g.add_module(ModuleKind::MasterOut)?;

    if let Some(m) = g.find_node_mut(vcf) {
        m.module.set_param(0, 1800.0);
        m.module.set_param(1, 0.55);
        m.module.set_param(2, 2.2);
    }
    if let Some(m) = g.find_node_mut(adsr) {
        m.module.set_param(0, 4.0);
        m.module.set_param(1, 160.0);
        m.module.set_param(2, 0.55);
        m.module.set_param(3, 200.0);
    }
    if let Some(m) = g.find_node_mut(out) {
        m.module.set_param(0, 2.0);
        m.module.set_param(1, 1.8);
    }

    g.connect(midi, 0, vco, 0, None, None)?;
    g.connect(vco, 0, vcf, 0, None, None)?;
    g.connect(midi, 1, adsr, 0, None, None)?;
    g.connect(adsr, 0, vcf, 1, None, Some(0.8))?;
    g.connect(vcf, 0, vca, 0, None, None)?;
    g.connect(adsr, 0, vca, 1, None, None)?;
    g.connect(vca, 0, out, 0, None, None)?;

    g.compile()?;
    Ok(g)
}

fn build_turing_choir() -> Result<PatchGraph, Error> {
    let mut g = PatchGraph::new();

    let clock = g.add_module(ModuleKind::ClockDivider)?;
    let turing = g.add_module(ModuleKind::TuringQuantizer)?;
    let ariel = g.add_module(ModuleKind::ArielFormantCv)?;
    let lfo = g.add_module(ModuleKind::TempoLfo)?;
    let delay = g.add_module(ModuleKind::StereoDelay)?;
    let out = g.add_module(ModuleKind::MasterOut)?;

    if let Some(m) = g.find_node_mut(clock) {
        m.module.set_param(0, 108.0);
    }
    if let Some(m) = g.find_node_mut(turing) {
        m.module.set_param(0, 0.85);
        m.module.set_param(1, 2.0);
    }
    if let Some(m) = g.find_node_mut(ariel) {
        m.module.set_param(2, 0.7);
        m.module.set_param(3, 0.2);
    }
    if let Some(m) = g.find_node_mut(delay) {
        m.module.set_param(0, 280.0);
        m.module.set_param(1, 0.55);
        m.module.set_param(2, 0.4);
    }

    g.connect(clock, 0, turing, 0, None, None)?;
    g.connect(clock, 2, ariel, 5, None, None)?;
    g.connect(turing, 0, ariel, 0, None, None)?;
    g.connect(lfo, 0, ariel, 1, None, Some(0.4))?;
    g.connect(lfo, 1, ariel, 2, None, Some(0.4))?;
    g.connect(ariel, 0, delay, 0, None, None)?;
    g.connect(delay, 0, out, 0, None, None)?;

    g.compile()?;
    Ok(g)
}

fn build_euclidean_acid() -> Result<PatchGraph, Error> {
    let mut g = PatchGraph::new();

    let clock = g.add_module(ModuleKind::ClockDivider)?;
    let euclid = g.add_module(ModuleKind::EuclideanSeq)?;
    let vco = g.add_module(ModuleKind::AnalogVco)?;
    let svf = g.add_module(ModuleKind::StateVariableVcf)?;
    let adsr = g.add_module(ModuleKind::PolyAdsr)?;
    let vca = g.add_module(ModuleKind::PolyVca)?;
    let out = g.add_module(ModuleKind::MasterOut)?;

    if let Some(m) = g.find_node_mut(clock) {
        m.module.set_param(0, 134.0);
    }
    if let Some(m) = g.find_node_mut(euclid) {
        m.module.set_param(0, 16.0);
        m.module.set_param(1, 7.0);
    }
    if let Some(m) = g.find_node_mut(svf) {
        m.module.set_param(0, 800.0);
        m.module.set_param(1, 6.0);
    }
    if let Some(m) = g.find_node_mut(adsr) {
        m.module.set_param(0, 2.0);
        m.module.set_param(1, 110.0);
        m.module.set_param(2, 0.2);
        m.module.set_param(3, 80.0);
    }
    if let Some(m) = g.find_node_mut(out) {
        m.module.set_param(0, 1.7);
        m.module.set_param(1, 1.8);
    }

    g.connect(clock, 0, euclid, 0, None, None)?;
    g.connect(euclid, 0, adsr, 0, None, None)?;
    g.connect(euclid, 1, vco, 0, None, None)?;
    g.connect(vco, 1, svf, 0, None, None)?;
    g.connect(adsr, 0, svf, 1, None, Some(1.2))?;
    g.connect(svf, 0, vca, 0, None, None)?;
    g.connect(adsr, 0, vca, 1, None, None)?;
    g.connect(vca, 0, out, 0, None, None)?;

    g.compile()?;
    Ok(g)
}

fn build_wavefold_pluck() -> Result<PatchGraph, Error> {
    let mut g = PatchGraph::new();

    let clock = g.add_module(ModuleKind::ClockDivider)?;
    let sh = g.add_module(ModuleKind::SampleAndHoldSlew)?;
    let vco = g.add_module(ModuleKind::AnalogVco)?;
    let folder = g.add_module(ModuleKind::Wavefolder)?;
    let adsr = g.add_module(ModuleKind::PolyAdsr)?;
    let vca = g.add_module(ModuleKind::PolyVca)?;
    let out = g.add_module(ModuleKind::MasterOut)?;

    if let Some(m) = g.find_node_mut(folder) {
        m.module.set_param(0, 4.0);
        m.module.set_param(1, 0.2);
    }

    g.connect(clock, 0, sh, 1, None, None)?;
    g.connect(clock, 1, adsr, 0, None, None)?;
    g.connect(sh, 2, vco, 0, None, Some(0.3))?;
    g.connect(vco, 2, folder, 0, None, None)?;
    g.connect(adsr, 0, folder, 1, None, Some(0.5))?;
    g.connect(folder, 0, vca, 0, None, None)?;
    g.connect(adsr, 0, vca, 1, None, None)?;
    g.connect(vca, 0, out, 0, None, None)?;

    g.compile()?;
    Ok(g)
}

fn build_parallel_fx_splitter() -> Result<PatchGraph, Error> {
    let mut g = PatchGraph::new();

    let track_in = g.add_module(ModuleKind::TrackIn)?;
    let matrix = g.add_module(ModuleKind::MatrixMixer)?;
    let delay = g.add_module(ModuleKind::StereoDelay)?;
    let host = g.add_module(ModuleKind::ModularPluginHost)?;
    let out = g.add_module(ModuleKind::MasterOut)?;

    g.connect(track_in, 0, matrix, 0, None, None)?;
    g.connect(matrix, 0, delay, 0, None, None)?;
    g.connect(matrix, 1, host, 0, None, None)?;
    g.connect(delay, 0, out, 0, None, Some(0.7))?;
    g.connect(host, 0, out, 0, None, Some(0.7))?;

    g.compile()?;
    Ok(g)
}

fn build_lush_pad() -> Result<PatchGraph, Error> {
    let mut g = PatchGraph::new();

    let midi = g.add_module(ModuleKind::PolyMidiToCv)?;
    let fm = g.add_module(ModuleKind::Fm4OpMacro)?;
    let vco = g.add_module(ModuleKind::AnalogVco)?;
    let svf = g.add_module(ModuleKind::StateVariableVcf)?;
    let lfo = g.add_module(ModuleKind::TempoLfo)?;
    let adsr = g.add_module(ModuleKind::PolyAdsr)?;
    let vca = g.add_module(ModuleKind::PolyVca)?;
    let delay = g.add_module(ModuleKind::StereoDelay)?;
    let out = g.add_module(ModuleKind::MasterOut)?;

    if let Some(m) = g.find_node_mut(adsr) {
        m.module.set_param(0, 300.0);
        m.module.set_param(1, 800.0);
        m.module.set_param(2, 0.7);
        m.module.set_param(3, 1000.0);
    }
    if let Some(m) = g.find_node_mut(svf) {
        m.module.set_param(0, 1900.0);
        m.module.set_param(1, 2.0);
    }
    if let Some(m) = g.find_node_mut(out) {
        m.module.set_param(0, 1.6);
        m.module.set_param(1, 1.5);
    }

    g.connect(midi, 0, fm, 0, None, None)?;
    g.connect(midi, 0, vco, 0, None, None)?;
    g.connect(midi, 1, adsr, 0, None, None)?;
    g.connect(fm, 0, svf, 0, None, Some(0.6))?;
    g.connect(vco, 0, svf, 0, None, Some(0.5))?;
    g.connect(lfo, 0, svf, 1, None, Some(0.2))?;
    g.connect(svf, 0, vca, 0, None, None)?;
    g.connect(adsr, 0, vca, 1, None, None)?;
    g.connect(vca, 0, delay, 0, None, None)?;
    g.connect(delay, 0, out, 0, None, None)?;

    g.compile()?;
    Ok(g)
}

fn build_krell_autogenerative_lpg() -> Result<PatchGraph, Error> {
    let mut g = PatchGraph::new();

    let dusg = g.add_module(ModuleKind::DualSlopeGen)?;
    let uncert = g.add_module(ModuleKind::SourceOfUncertainty)?;
    let osc = g.add_module(ModuleKind::ComplexDualOsc)?;
    let folder = g.add_module(ModuleKind::Wavefolder)?;
    let lpg = g.add_module(ModuleKind::DualVactrolLpg)?;
    let rev = g.add_module(ModuleKind::StereoGranularReverb)?;
    let out = g.add_module(ModuleKind::MasterOut)?;

    if let Some(m) = g.find_node_mut(dusg) {
        m.module.set_param(0, 12.0);  // A Rise ms
        m.module.set_param(1, 360.0); // A Fall ms
        m.module.set_param(2, 0.35);  // A Curve
        m.module.set_param(3, 1.0);   // A Cycle ON -> autogenerative loop
    }
    if let Some(m) = g.find_node_mut(uncert) {
        m.module.set_param(0, 3.2); // Bandwidth Hz
        m.module.set_param(1, 6.0); // 7 quantized pitch levels
        m.module.set_param(2, 0.15);
    }
    if let Some(m) = g.find_node_mut(osc) {
        m.module.set_param(0, 196.0); // Carrier G3
        m.module.set_param(1, 1.5);   // Mod ratio
        m.module.set_param(2, 1.8);   // TZFM index
        m.module.set_param(7, 1.4);   // Wavefold
    }
    if let Some(m) = g.find_node_mut(folder) {
        m.module.set_param(0, 2.5);
        m.module.set_param(1, 0.15);
    }
    if let Some(m) = g.find_node_mut(lpg) {
        m.module.set_param(0, 2.0);  // Both LP+VCA
        m.module.set_param(1, 0.0);  // Closed floor between plucks
        m.module.set_param(2, 0.18); // Vactrol recovery memory (~335ms)
        m.module.set_param(3, 1.15); // Gentle resonant ping
    }
    if let Some(m) = g.find_node_mut(rev) {
        m.module.set_param(0, 0.65);
        m.module.set_param(1, 0.58);
        m.module.set_param(2, 0.22);
        m.module.set_param(4, 0.22);
    }

    // Krell feedback topology:
    // DUSG End-Of-Fall clocks Uncertainty & Strikes Vactrol LPG
    g.connect(dusg, 2, uncert, 0, None, None)?;
    g.connect(dusg, 2, lpg, 2, None, None)?;
    // DUSG envelope opens Vactrol LPG and sweeps wavefolder
    g.connect(dusg, 0, lpg, 1, None, Some(0.85))?;
    g.connect(dusg, 0, folder, 1, None, Some(0.5))?;
    // Uncertainty modulates pitch, DUSG speed (organic phrasing), and FM index
    g.connect(uncert, 1, osc, 0, None, Some(0.18))?;
    g.connect(uncert, 0, dusg, 2, None, Some(0.35))?;
    g.connect(uncert, 2, osc, 3, None, Some(0.45))?;
    // Audio chain: ComplexDualOsc -> Wavefolder -> DualVactrolLpg -> StereoGranularReverb -> MasterOut
    g.connect(osc, 2, folder, 0, None, None)?;
    g.connect(folder, 0, lpg, 0, None, None)?;
    g.connect(lpg, 0, rev, 0, None, None)?;
    g.connect(rev, 0, out, 0, None, None)?;

    g.compile()?;
    Ok(g)
}

fn build_west_coast_complex_fold() -> Result<PatchGraph, Error> {
    let mut g = PatchGraph::new();

    let clock = g.add_module(ModuleKind::ClockDivider)?;
    let seq = g.add_module(ModuleKind::TouchplateSequencer)?;
    let dusg = g.add_module(ModuleKind::DualSlopeGen)?;
    let osc = g.add_module(ModuleKind::ComplexDualOsc)?;
    let folder = g.add_module(ModuleKind::Wavefolder)?;
    let lpg = g.add_module(ModuleKind::DualVactrolLpg)?;
    let out = g.add_module(ModuleKind::MasterOut)?;

    if let Some(m) = g.find_node_mut(clock) {
        m.module.set_param(0, 118.0);
    }
    if let Some(m) = g.find_node_mut(dusg) {
        m.module.set_param(0, 6.0);
        m.module.set_param(1, 220.0);
    }
    if let Some(m) = g.find_node_mut(osc) {
        m.module.set_param(1, 2.0);
        m.module.set_param(2, 2.5);
    }
    if let Some(m) = g.find_node_mut(folder) {
        m.module.set_param(0, 3.5);
    }

    g.connect(clock, 0, seq, 0, None, None)?;
    g.connect(seq, 0, osc, 0, None, None)?;
    g.connect(seq, 3, dusg, 0, None, None)?;
    g.connect(seq, 3, lpg, 2, None, None)?;
    g.connect(seq, 2, folder, 1, None, Some(0.4))?;
    g.connect(dusg, 0, lpg, 1, None, None)?;
    g.connect(osc, 0, folder, 0, None, None)?;
    g.connect(folder, 0, lpg, 0, None, None)?;
    g.connect(lpg, 0, out, 0, None, None)?;

    g.compile()?;
    Ok(g)
}

fn build_sympathetic_resonator_pluck() -> Result<PatchGraph, Error> {
    let mut g = PatchGraph::new();

    let clock = g.add_module(ModuleKind::ClockDivider)?;
    let euclid = g.add_module(ModuleKind::EuclideanSeq)?;
    let uncert = g.add_module(ModuleKind::SourceOfUncertainty)?;
    let res = g.add_module(ModuleKind::SympatheticModalResonator)?;
    let rev = g.add_module(ModuleKind::StereoGranularReverb)?;
    let out = g.add_module(ModuleKind::MasterOut)?;

    if let Some(m) = g.find_node_mut(clock) {
        m.module.set_param(0, 124.0);
    }
    if let Some(m) = g.find_node_mut(euclid) {
        m.module.set_param(0, 16.0);
        m.module.set_param(1, 5.0);
    }
    if let Some(m) = g.find_node_mut(res) {
        m.module.set_param(0, 220.0);
        m.module.set_param(1, 0.25);
        m.module.set_param(2, 0.78);
        m.module.set_param(3, 0.85);
    }
    if let Some(m) = g.find_node_mut(out) {
        m.module.set_param(0, 4.0);
        m.module.set_param(1, 8.0);
    }

    g.connect(clock, 0, euclid, 0, None, None)?;
    g.connect(euclid, 1, res, 1, None, None)?;
    g.connect(euclid, 0, res, 2, None, None)?;
    g.connect(uncert, 4, res, 0, None, Some(0.1))?;
    g.connect(res, 0, rev, 0, None, None)?;
    g.connect(rev, 0, out, 0, None, None)?;

    g.compile()?;
    Ok(g)
}

fn build_granular_shimmer_cloud() -> Result<PatchGraph, Error> {
    let mut g = PatchGraph::new();

    let lfo = g.add_module(ModuleKind::TempoLfo)?;
    let osc = g.add_module(ModuleKind::MacroOscillatorI)?;
    let tex = g.add_module(ModuleKind::TextureGranularI)?;
    let rev = g.add_module(ModuleKind::StereoGranularReverb)?;
    let out = g.add_module(ModuleKind::MasterOut)?;

    if let Some(m) = g.find_node_mut(osc) {
        m.module.set_param(0, 6.0); // Chord algorithm
        m.module.set_param(2, 0.5);
        m.module.set_param(3, 0.6);
    }
    if let Some(m) = g.find_node_mut(tex) {
        m.module.set_param(0, 0.3);
        m.module.set_param(1, 0.6);
        m.module.set_param(2, 12.0); // +1 octave shimmer grains
        m.module.set_param(3, 0.7);
        m.module.set_param(7, 0.5);
    }
    if let Some(m) = g.find_node_mut(rev) {
        m.module.set_param(2, 0.45);
        m.module.set_param(4, 0.45);
    }
    if let Some(m) = g.find_node_mut(out) {
        m.module.set_param(0, 1.8);
        m.module.set_param(1, 1.7);
    }

    g.connect(lfo, 0, osc, 1, None, Some(0.4))?;
    g.connect(lfo, 1, tex, 2, None, Some(0.3))?;
    g.connect(osc, 0, tex, 0, None, None)?;
    g.connect(tex, 0, rev, 0, None, None)?;
    g.connect(rev, 0, out, 0, None, None)?;

    g.compile()?;
    Ok(g)
}

fn build_macro_harmonic_chord() -> Result<PatchGraph, Error> {
    let mut g = PatchGraph::new();

    let clock = g.add_module(ModuleKind::ClockDivider)?;
    let turing = g.add_module(ModuleKind::TuringQuantizer)?;
    let osc = g.add_module(ModuleKind::MacroOscillatorI)?;
    let ladder = g.add_module(ModuleKind::LadderVcf)?;
    let lpg = g.add_module(ModuleKind::DualVactrolLpg)?;
    let delay = g.add_module(ModuleKind::StereoDelay)?;
    let out = g.add_module(ModuleKind::MasterOut)?;

    if let Some(m) = g.find_node_mut(osc) {
        m.module.set_param(0, 15.0); // Swarmed Saw
        m.module.set_param(2, 0.45);
        m.module.set_param(3, 0.55);
    }
    if let Some(m) = g.find_node_mut(ladder) {
        m.module.set_param(0, 2400.0);
        m.module.set_param(1, 0.5);
    }
    if let Some(m) = g.find_node_mut(out) {
        m.module.set_param(0, 2.4);
        m.module.set_param(1, 2.2);
    }

    g.connect(clock, 1, turing, 0, None, None)?;
    g.connect(turing, 0, osc, 0, None, None)?;
    g.connect(clock, 1, lpg, 2, None, None)?;
    g.connect(clock, 1, lpg, 1, None, Some(0.8))?;
    g.connect(osc, 0, ladder, 0, None, None)?;
    g.connect(ladder, 0, lpg, 0, None, None)?;
    g.connect(lpg, 0, delay, 0, None, None)?;
    g.connect(delay, 0, out, 0, None, None)?;

    g.compile()?;
    Ok(g)
}

fn build_touchplate_polyrhythm() -> Result<PatchGraph, Error> {
    let mut g = PatchGraph::new();

    let clock = g.add_module(ModuleKind::ClockDivider)?;
    let seq = g.add_module(ModuleKind::TouchplateSequencer)?;
    let osc = g.add_module(ModuleKind::MacroOscillatorII)?;
    let gran = g.add_module(ModuleKind::TextureGranularII)?;
    let out = g.add_module(ModuleKind::MasterOut)?;

    if let Some(m) = g.find_node_mut(clock) {
        m.module.set_param(0, 132.0);
    }
    if let Some(m) = g.find_node_mut(osc) {
        m.module.set_param(0, 7.0); // Modal Bell
        m.module.set_param(5, 0.55);
    }
    if let Some(m) = g.find_node_mut(gran) {
        m.module.set_param(3, 1.0); // Tape quality
        m.module.set_param(5, 0.35);
    }

    g.connect(clock, 0, seq, 0, None, None)?;
    g.connect(seq, 0, osc, 0, None, None)?;
    g.connect(seq, 3, osc, 1, None, None)?;
    g.connect(seq, 2, osc, 2, None, None)?;
    g.connect(osc, 0, gran, 0, None, None)?;
    g.connect(gran, 0, out, 0, None, None)?;

    g.compile()?;
    Ok(g)
}

fn build_bowed_physical_drone() -> Result<PatchGraph, Error> {
    let mut g = PatchGraph::new();

    let lfo = g.add_module(ModuleKind::TempoLfo)?;
    let atten = g.add_module(ModuleKind::AttenuverterOffset)?;
    let phys = g.add_module(ModuleKind::PhysicalVoiceExciter)?;
    let rev = g.add_module(ModuleKind::StereoGranularReverb)?;
    let out = g.add_module(ModuleKind::MasterOut)?;

    if let Some(m) = g.find_node_mut(lfo) {
        m.module.set_param(1, 0.35);
    }
    if let Some(m) = g.find_node_mut(atten) {
        m.module.set_param(0, 0.15);
        m.module.set_param(4, -1.0); // -1V -> A3/C3 drone register
    }
    if let Some(m) = g.find_node_mut(phys) {
        m.module.set_param(0, 0.12); // Bowed string
        m.module.set_param(2, 0.78);
        m.module.set_param(3, 0.52);
        m.module.set_param(4, 0.45);
        m.module.set_param(5, 0.55);
    }
    if let Some(m) = g.find_node_mut(out) {
        m.module.set_param(0, 4.0);
        m.module.set_param(1, 6.0);
    }

    g.connect(lfo, 0, atten, 0, None, None)?;
    g.connect(atten, 0, phys, 1, None, None)?;
    g.connect(lfo, 1, phys, 3, None, Some(0.25))?;
    g.connect(phys, 0, rev, 0, None, None)?;
    g.connect(rev, 0, out, 0, None, None)?;

    g.compile()?;
    Ok(g)
}

fn build_dual_slope_bouncing_ball() -> Result<PatchGraph, Error> {
    let mut g = PatchGraph::new();

    let dusg = g.add_module(ModuleKind::DualSlopeGen)?;
    let osc = g.add_module(ModuleKind::MacroOscillatorII)?;
    let out = g.add_module(ModuleKind::MasterOut)?;

    if let Some(m) = g.find_node_mut(dusg) {
        // Channel A: slow decaying envelope; Channel B: fast cycling trigger accelerated by A
        m.module.set_param(0, 10.0);
        m.module.set_param(1, 1400.0);
        m.module.set_param(3, 1.0); // Cycle A
        m.module.set_param(4, 4.0);
        m.module.set_param(5, 95.0);
        m.module.set_param(7, 1.0); // Cycle B
    }
    if let Some(m) = g.find_node_mut(osc) {
        m.module.set_param(0, 13.0); // Modal Membrane
        m.module.set_param(5, 0.3);
    }

    g.connect(dusg, 0, dusg, 5, None, Some(-0.6))?;
    g.connect(dusg, 5, osc, 1, None, None)?;
    g.connect(dusg, 0, osc, 2, None, Some(0.9))?;
    g.connect(osc, 0, out, 0, None, None)?;

    g.compile()?;
    Ok(g)
}

fn build_stepped_uncertainty_melody() -> Result<PatchGraph, Error> {
    let mut g = PatchGraph::new();

    let clock = g.add_module(ModuleKind::ClockDivider)?;
    let uncert = g.add_module(ModuleKind::SourceOfUncertainty)?;
    let atten = g.add_module(ModuleKind::AttenuverterOffset)?;
    let osc = g.add_module(ModuleKind::ComplexDualOsc)?;
    let lpg = g.add_module(ModuleKind::DualVactrolLpg)?;
    let delay = g.add_module(ModuleKind::StereoDelay)?;
    let out = g.add_module(ModuleKind::MasterOut)?;

    if let Some(m) = g.find_node_mut(clock) {
        m.module.set_param(0, 112.0);
    }
    if let Some(m) = g.find_node_mut(atten) {
        m.module.set_param(0, 0.25);
        m.module.set_param(4, -0.5);
    }

    g.connect(clock, 0, uncert, 0, None, None)?;
    g.connect(uncert, 1, atten, 0, None, None)?;
    g.connect(atten, 0, osc, 0, None, None)?;
    g.connect(clock, 0, lpg, 2, None, None)?;
    g.connect(clock, 0, lpg, 1, None, Some(0.7))?;
    g.connect(osc, 0, lpg, 0, None, None)?;
    g.connect(lpg, 0, delay, 0, None, None)?;
    g.connect(delay, 0, out, 0, None, None)?;

    g.compile()?;
    Ok(g)
}

fn build_cross_mod_complex_percussion() -> Result<PatchGraph, Error> {
    let mut g = PatchGraph::new();

    let clock = g.add_module(ModuleKind::ClockDivider)?;
    let logic = g.add_module(ModuleKind::BooleanLogic)?;
    let osc = g.add_module(ModuleKind::MacroOscillatorII)?;
    let lpg = g.add_module(ModuleKind::DualVactrolLpg)?;
    let gran = g.add_module(ModuleKind::TextureGranularII)?;
    let out = g.add_module(ModuleKind::MasterOut)?;

    if let Some(m) = g.find_node_mut(clock) {
        m.module.set_param(0, 128.0);
    }
    if let Some(m) = g.find_node_mut(osc) {
        m.module.set_param(0, 11.0); // FM Percussion
        m.module.set_param(3, 0.7);
        m.module.set_param(5, 0.38);
    }

    g.connect(clock, 0, logic, 0, None, None)?;
    g.connect(clock, 1, logic, 1, None, None)?;
    g.connect(logic, 2, osc, 1, None, None)?; // XOR rhythm -> Trigger
    g.connect(logic, 1, lpg, 2, None, None)?; // OR rhythm -> LPG Strike
    g.connect(logic, 1, lpg, 1, None, Some(0.8))?;
    g.connect(osc, 0, lpg, 0, None, None)?;
    g.connect(lpg, 0, gran, 0, None, None)?;
    g.connect(gran, 0, out, 0, None, None)?;

    g.compile()?;
    Ok(g)
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use crate::signal::RATE;
    use moan_core::midi::Note;

    #[test]
    fn factory_patches_loudness_crest_and_bounds() {
        let total_frames = RATE as usize; // 1.0 s @ 48 kHz
        let mut ext_audio = std::vec::Vec::with_capacity(total_frames);
        for i in 0..total_frames {
            let s = ((i as f32) * 440.0 * core::f32::consts::TAU / (RATE as f32)).sin() * 0.45;
            let v = (s * 32767.0) as i16;
            ext_audio.push([v, v]);
        }
        let notes = [Note {
            start: 0,
            frames: total_frames as u32,
            key: 60,
            velocity: 105,
        }];

        for &patch in &FactoryPatch::ALL {
            let mut g = patch.build().expect("Factory patch should build");
            let pcm = g
                .bake_to_frames(total_frames, Some(&ext_audio), &notes)
                .expect("Factory patch should bake");

            let mut sum_sq = 0.0_f64;
            let mut sum_mid_sq = 0.0_f64;
            let mut sum_side_sq = 0.0_f64;
            let mut peak = 0.0_f64;
            for &[l, r] in pcm.iter() {
                let fl = l as f64 / 32768.0;
                let fr = r as f64 / 32768.0;
                assert!(fl.is_finite() && fr.is_finite(), "NaN/Inf in {:?}", patch);
                let a = fl.abs().max(fr.abs());
                if a > peak {
                    peak = a;
                }
                sum_sq += fl * fl + fr * fr;
                let mid = 0.5 * (fl + fr);
                let side = 0.5 * (fl - fr);
                sum_mid_sq += mid * mid;
                sum_side_sq += side * side;
            }
            let rms = (sum_sq / (2.0 * total_frames as f64)).sqrt();
            let rms_db = 20.0 * rms.max(1e-9).log10();
            let peak_db = 20.0 * peak.max(1e-9).log10();
            let crest_db = peak_db - rms_db;
            let width = (sum_side_sq / (sum_mid_sq + sum_side_sq).max(1e-12)).sqrt();
            std::eprintln!(
                "{:34} | RMS={:6.2} dBFS | Peak={:6.2} dBFS | Crest={:5.2} dB | Width={:.3}",
                patch.name(),
                rms_db,
                peak_db,
                crest_db,
                width
            );
            assert!(peak <= 1.0, "Peak exceeded 1.0 in {:?}: {}", patch, peak);
            assert!(
                rms_db > -24.0,
                "Factory patch '{}' ({:?}) too quiet: RMS={:.2} dBFS (expected > -24 dBFS)",
                patch.name(),
                patch,
                rms_db
            );
        }
    }
}
