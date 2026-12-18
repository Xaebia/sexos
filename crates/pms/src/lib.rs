//! `pms_education` — clean-room physical modeling suite: strings, brass, reeds, flutes,
//! basses, plucked strings, pianos and drums behind one interface ([`Suite`]), and an
//! ensemble layer that plays them as sections ([`Ensemble`]). No dependencies.

pub mod analyze;
pub mod bass;
pub mod blender;
pub mod body;
pub mod bowed_string;
pub mod coupled_resonator;
pub mod didgeridoo;
pub mod drums;
pub mod dsp;
pub mod ensemble;
pub mod ensemble_engine;
pub mod flute;
pub mod freereed;
pub mod historic_keys;
pub mod instrument;
pub mod mallet;
pub mod midi;
pub mod moan;
mod modal_bank;
pub mod organ;
pub mod percussion_designer;
pub mod piano;
pub mod plucked;
pub mod presets;
pub mod reed;
pub mod resonator_fx;
pub mod reverb;
pub mod sexos;
pub mod smf;
pub mod suite;
pub mod trumpet;
pub mod violin;
pub mod vocal;
pub mod wav;
#[cfg(target_arch = "wasm32")]
pub mod wasm_rt;
pub mod voicing;
pub mod wear;
pub mod world_plucked;
pub mod world_winds;

pub use bass::{BassArticulation, BassKind, BassParams, BassSynth, BassVoice, CabType, StringType};
pub use blender::{BlendLayerConfig, PresetBlender};
pub use bowed_string::{
    Articulation, BowLift, HarmonicsMode, InstrumentKind, MicroTuningPreset, ViolinParams,
};
pub use coupled_resonator::{
    CoupledResonator, ExciterType, ResonatorAKind, ResonatorBKind, RESONATOR_A_MODES,
    RESONATOR_B_MODES,
};
pub use didgeridoo::{
    BreathPattern, DidgeridooKind, DidgeridooParams, DidgeridooSynth, DidgeridooVoice,
};
pub use drums::{BeaterType, DrumKitParams, DrumKitPreset, DrumKitSynth};
pub use ensemble::{Ensemble, Player};
pub use flute::{FluteAcoustics, FluteKind, FluteParams, FluteSynth, FluteVoice, TubeType};
pub use freereed::{FreeReedKind, FreeReedSynth};
pub use historic_keys::{HistoricKeyKind, HistoricKeyParams, HistoricKeySynth};
pub use instrument::{ControlGroup, ControlSpec, PmsInstrument};
pub use mallet::{MalletKind, MalletParams, MalletSynth};
pub use midi::{PolyphonyMode, StringsSynth};
pub use moan::{
    build_ui_schema, resolve_moan_default, AdaptiveUiSchema, EasyMacro, MoanTarget, PmsInstance,
    PmsRack, RackSlot, UiMode,
};
pub use organ::{OrganKind, OrganSynth};
pub use sexos::{
    CycleBudgetGuard, FaultPolicy, L1FusedBlock, ModRoute, SexosBellAudioRing, SexosMidiEvent,
    SexosMidiRing, SexosModBus, SexosPmsHost, SexosResonatorHost, SexosTelemetry,
};
pub use piano::{PianoKind, PianoParams, PianoSynth};
pub use plucked::{PluckedKind, PluckedParams, PluckedSynth};
pub use presets::{FactoryPreset, FACTORY_PRESETS};
pub use reed::{BoreType, ReedAcoustics, ReedKind, ReedParams, ReedSynth, ReedType, ReedVoice};
pub use resonator_fx::{BodyResonatorFx, BodyResonatorPreset};
pub use suite::{InstrumentDef, Suite, CATALOG};
pub use trumpet::{
    BrassAcoustics, BrassKind, MuteType, PipeGesture, PipeModel, TrumpetParams as BrassParams,
    TrumpetParams, TrumpetSynth as BrassSynth, TrumpetSynth, TrumpetVoice as BrassVoice,
    TrumpetVoice,
};
pub use violin::ViolinEnsemble;
pub use vocal::{Phoneme, PhonemeEvent, VocalMode, VocalParams, VocalSynth, VocalVoiceKind};
pub use wear::{Wear, WearDomain};
pub use world_plucked::{WorldPluckedKind, WorldPluckedParams, WorldPluckedSynth};
pub use world_winds::{WorldWindKind, WorldWindSynth};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn midi_sustain_and_legato_work() {
        let mut synth = StringsSynth::new(InstrumentKind::Violin, 48_000.0, 4, 1);
        synth.control_change(64, 127); // sustain down
        synth.note_on(62, 100);
        let (mut l, mut r) = (vec![0.0_f32; 4800], vec![0.0_f32; 4800]);
        synth.render_stereo(&mut l, &mut r);
        let rms1 = (l.iter().map(|x| x * x).sum::<f32>() / l.len() as f32).sqrt();
        assert!(rms1 > 0.005, "Expected audible note, got rms={}", rms1);

        // Release note while sustain pedal is held -> must keep sounding
        synth.note_off(62);
        l.fill(0.0);
        r.fill(0.0);
        synth.render_stereo(&mut l, &mut r);
        let rms2 = (l.iter().map(|x| x * x).sum::<f32>() / l.len() as f32).sqrt();
        assert!(rms2 > 0.005, "Sustain pedal should hold note, rms={}", rms2);

        // Release sustain pedal -> note_off cleanly
        synth.control_change(64, 0);
        synth.panic();
    }

    #[test]
    fn manual_bowing_and_anti_phasing_and_maqam() {
        let mut synth = StringsSynth::new(InstrumentKind::Cello, 48_000.0, 2, 7);
        synth.set_micro_tuning(MicroTuningPreset::MaqamRast);
        synth.params_mut().divisi_anti_phase = 0.75;
        synth.params_mut().source_angle = -0.35;
        synth.params_mut().source_distance = 0.45;
        synth.params_mut().mic_spread = 0.85;
        synth.note_on(50, 96);

        // Sweep manual bow position CC30 from 0 -> 127 over 240 ms
        let (mut l, mut r) = (vec![0.0_f32; 256], vec![0.0_f32; 256]);
        let mut energy = 0.0_f32;
        for step in 0..45 {
            synth.control_change(30, (step * 127 / 44) as u8);
            l.fill(0.0);
            r.fill(0.0);
            synth.render_stereo(&mut l, &mut r);
            energy += l.iter().map(|x| x * x).sum::<f32>();
        }
        assert!(energy > 1e-3, "Manual bowing should excite string, energy={}", energy);
    }

    #[test]
    fn auto_poly_divisi_chord() {
        let mut synth = StringsSynth::new(InstrumentKind::Violin, 48_000.0, 8, 9);
        synth.polyphony = PolyphonyMode::AutoPoly;
        synth.note_on(60, 90);
        synth.note_on(67, 90);
        synth.note_on(76, 90);
        let (mut l, mut r) = (vec![0.0_f32; 9600], vec![0.0_f32; 9600]);
        synth.render_stereo(&mut l, &mut r);
        let pk = l.iter().map(|x| x.abs()).fold(0.0_f32, f32::max);
        assert!(pk > 0.02 && pk <= 1.0, "Poly chord peak out of range: {}", pk);
    }

    #[test]
    fn flute_synth_legato_compression_and_overblow() {
        let mut fl = FluteSynth::new(48_000.0, 123);
        fl.params.compression = 0.55;
        fl.params.pipe_length = 0.50;
        fl.params.random_expression = 0.50;
        fl.note_on(72, 100);
        let (mut l, mut r) = (vec![0.0_f32; 4800], vec![0.0_f32; 4800]);
        fl.render_stereo(&mut l, &mut r);
        let pk1 = l.iter().map(|x| x.abs()).fold(0.0_f32, f32::max);
        assert!(pk1 > 0.05 && pk1 <= 1.0, "Flute C5 peak out of range: {}", pk1);

        // Legato transition C5 -> G5 must stay smooth with zero step clicks
        fl.note_on(79, 96);
        fl.note_off(72);
        l.fill(0.0);
        r.fill(0.0);
        fl.render_stereo(&mut l, &mut r);
        let max_step = l
            .windows(2)
            .map(|w| (w[1] - w[0]).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_step < 0.20, "Unexpected click during flute legato: {}", max_step);
    }

    #[test]
    fn trumpet_lip_reed_and_mutes() {
        let mut tr = TrumpetSynth::new(BrassKind::BbTrumpet, 48_000.0, 99);
        tr.note_on(65, 100); // F4
        let (mut l, mut r) = (vec![0.0_f32; 9600], vec![0.0_f32; 9600]);
        tr.render_stereo(&mut l, &mut r);
        let pk = l.iter().map(|x| x.abs()).fold(0.0_f32, f32::max);
        assert!(pk > 0.02 && pk <= 1.0, "Trumpet F4 peak out of range: {}", pk);

        // Switch to Harmon Stem In Wah + Growl
        tr.params.mute = MuteType::HarmonStemIn;
        tr.params.mute_wah = 0.6;
        tr.params.growl = 0.5;
        tr.note_on(70, 100); // Bb4 slur
        tr.note_off(65);
        l.fill(0.0);
        r.fill(0.0);
        tr.render_stereo(&mut l, &mut r);
        let pk2 = l.iter().map(|x| x.abs()).fold(0.0_f32, f32::max);
        assert!(pk2 > 0.01 && pk2 <= 1.0, "Muted trumpet peak out of range: {}", pk2);
    }

    #[test]
    fn low_mid_brass_slide_horn_rip_and_tuba_pedal() {
        // 1. Tenor Trombone continuous slide + pedal Bb1 (58.3 Hz)
        let mut tb = BrassSynth::new(BrassKind::TenorTrombone, 48_000.0, 101);
        tb.params.pipe_model = PipeModel::Slide;
        tb.note_on(46, 104); // Bb2
        let (mut l, mut r) = (vec![0.0_f32; 12_000], vec![0.0_f32; 12_000]);
        tb.render_stereo(&mut l, &mut r);
        let pk_tb = l.iter().map(|x| x.abs()).fold(0.0_f32, f32::max);
        assert!(pk_tb > 0.02 && pk_tb <= 1.0, "Trombone Bb2 peak out of range: {}", pk_tb);
        // Slide down to pedal Bb1 (MIDI 34)
        tb.note_on(34, 104);
        tb.note_off(46);
        l.fill(0.0);
        r.fill(0.0);
        tb.render_stereo(&mut l, &mut r);
        let pk_ped = l.iter().map(|x| x.abs()).fold(0.0_f32, f32::max);
        assert!(pk_ped > 0.01 && pk_ped <= 1.0, "Trombone pedal Bb1 peak out of range: {}", pk_ped);

        // 2. French Horn F: HornRip + Hand-in-Bell Stopping (Bouché)
        let mut fh = BrassSynth::new(BrassKind::FrenchHornF, 48_000.0, 102);
        fh.params.pipe_gesture = PipeGesture::HornRip;
        fh.params.hand_stop = 0.85;
        fh.note_on(53, 100); // F3
        l.fill(0.0);
        r.fill(0.0);
        fh.render_stereo(&mut l, &mut r);
        fh.note_on(65, 104); // Rip up octave to F4
        fh.note_off(53);
        l.fill(0.0);
        r.fill(0.0);
        fh.render_stereo(&mut l, &mut r);
        let pk_fh = l.iter().map(|x| x.abs()).fold(0.0_f32, f32::max);
        assert!(pk_fh > 0.01 && pk_fh <= 1.0, "French Horn F peak out of range: {}", pk_fh);

        // 3. Contrabass Tuba sub-bass C1 (MIDI 24 = 32.7 Hz)
        let mut tuba = BrassSynth::new(BrassKind::ContrabassTuba, 48_000.0, 103);
        tuba.note_on(24, 108); // C1
        let (mut tl, mut tr) = (vec![0.0_f32; 24_000], vec![0.0_f32; 24_000]);
        tuba.render_stereo(&mut tl, &mut tr);
        let pk_tuba = tl.iter().map(|x| x.abs()).fold(0.0_f32, f32::max);
        assert!(pk_tuba > 0.01 && pk_tuba <= 1.0, "Contrabass Tuba C1 peak out of range: {}", pk_tuba);
    }

    #[test]
    fn woodwind_clarinet_sax_oboe_and_contrabassoon() {
        for &(kind, note, name) in &[
            (ReedKind::BbClarinet, 60u8, "BbClarinet C4"),
            (ReedKind::AltoSax, 57u8, "AltoSax A3"),
            (ReedKind::Oboe, 69u8, "Oboe A4"),
            (ReedKind::Contrabassoon, 24u8, "Contrabassoon C1"),
        ] {
            let mut rw = ReedSynth::new(kind, 48_000.0, 777);
            rw.params.expression = 0.78;
            rw.note_on(note, 104);
            let (mut l, mut r) = (vec![0.0_f32; 16_000], vec![0.0_f32; 16_000]);
            rw.render_stereo(&mut l, &mut r);
            let pk = l.iter().map(|x| x.abs()).fold(0.0_f32, f32::max);
            assert!(pk > 0.02 && pk <= 1.0, "{} peak out of range: {}", name, pk);
        }
    }

    #[test]
    fn bass_electric_slap_pick_and_upright() {
        for &(kind, art, note, name) in &[
            (BassKind::PBass, BassArticulation::Finger, 28u8, "PBass E1 Finger"),
            (BassKind::JBass, BassArticulation::Slap, 28u8, "JBass E1 Slap"),
            (BassKind::JBass, BassArticulation::Pop, 43u8, "JBass G2 Pop"),
            (BassKind::MusicMan, BassArticulation::Pick, 33u8, "MusicMan A1 Pick"),
            (BassKind::Fretless, BassArticulation::Finger, 38u8, "Fretless D2"),
            (BassKind::Upright, BassArticulation::Finger, 28u8, "Upright E1"),
        ] {
            let mut bs = BassSynth::new(kind, 48_000.0, 909);
            bs.params.articulation = art;
            bs.note_on(note, 118);
            let (mut l, mut r) = (vec![0.0_f32; 16_000], vec![0.0_f32; 16_000]);
            bs.render_stereo(&mut l, &mut r);
            let pk = l.iter().map(|x| x.abs()).fold(0.0_f32, f32::max);
            assert!(pk > 0.01 && pk <= 1.0, "{} peak out of range: {}", name, pk);
            assert!(l.iter().all(|x| x.is_finite()), "{} produced NaN/Inf", name);
        }
    }

    #[test]
    fn drums_kick_snare_hihat_and_cymbals() {
        let mut dk = DrumKitSynth::new(DrumKitPreset::MetalPunch, 48_000.0, 4242);
        let mut l = vec![0.0_f32; 24_000];
        let mut r = vec![0.0_f32; 24_000];
        for &(note, name) in &[
            (36u8, "Kick"),
            (38u8, "Snare"),
            (40u8, "Rimshot"),
            (37u8, "Sidestick"),
            (43u8, "FloorTom"),
            (42u8, "ClosedHH"),
            (46u8, "OpenHH"),
            (49u8, "Crash1"),
            (53u8, "RideBell"),
            (52u8, "China"),
        ] {
            dk.panic();
            dk.note_on(note, 118);
            l.fill(0.0);
            r.fill(0.0);
            dk.render_stereo(&mut l, &mut r);
            let pk = l.iter().chain(r.iter()).map(|x| x.abs()).fold(0.0_f32, f32::max);
            assert!(pk > 0.01 && pk <= 1.0, "{} peak out of range: {}", name, pk);
            assert!(l.iter().all(|x| x.is_finite()), "{} produced NaN/Inf", name);
        }
    }

    #[test]
    fn piano_grand_upright_honkytonk_rhodes_and_wurlitzer() {
        for &(kind, note, name) in &[
            (PianoKind::ConcertGrand, 60u8, "ConcertGrand C4"),
            (PianoKind::FeltUpright, 48u8, "FeltUpright C3"),
            (PianoKind::HonkyTonk, 60u8, "HonkyTonk C4"),
            (PianoKind::Fortepiano, 64u8, "Fortepiano E4"),
            (PianoKind::Rhodes, 60u8, "Rhodes C4"),
            (PianoKind::Wurlitzer, 57u8, "Wurlitzer A3"),
        ] {
            let mut pn = PianoSynth::new(kind, 48_000.0, 16, 1337);
            pn.control_change(64, 127); // sustain down
            pn.note_on(note, 112);
            let (mut l, mut r) = (vec![0.0_f32; 24_000], vec![0.0_f32; 24_000]);
            pn.render_stereo(&mut l, &mut r);
            let pk = l.iter().chain(r.iter()).map(|x| x.abs()).fold(0.0_f32, f32::max);
            assert!(pk > 0.01 && pk <= 1.0, "{} peak out of range: {}", name, pk);
            assert!(l.iter().all(|x| x.is_finite()), "{} produced NaN/Inf", name);
        }
    }

    #[test]
    fn plucked_harps_and_classical_guitars() {
        for &(kind, note, name) in &[
            (PluckedKind::ConcertHarp, 60u8, "ConcertHarp C4"),
            (PluckedKind::CelticHarp, 72u8, "CelticHarp C5"),
            (PluckedKind::ClassicalGuitar, 55u8, "ClassicalGuitar G3"),
            (PluckedKind::GuitarArpeggios, 64u8, "GuitarArpeggios E4"),
        ] {
            let mut pl = PluckedSynth::new(48_000.0, kind, 2026);
            pl.note_on(note, 108);
            let (mut l, mut r) = (vec![0.0_f32; 24_000], vec![0.0_f32; 24_000]);
            pl.render_stereo(&mut l, &mut r);
            let pk = l.iter().chain(r.iter()).map(|x| x.abs()).fold(0.0_f32, f32::max);
            assert!(pk > 0.01 && pk <= 1.0, "{} peak out of range: {}", name, pk);
            assert!(l.iter().all(|x| x.is_finite()), "{} produced NaN/Inf", name);
        }
    }
}
