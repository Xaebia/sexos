//! Unified zero-dependency Neural Amp Engine supporting `.nam` (WaveNet & LSTM),
//! `.aidax` (PyTorch SimpleRNN LSTM/GRU), RTNeural Keras sequential models,
//! and 5 built-in factory neural captures.

pub mod json;
pub mod rnn;
pub mod wavenet;

use crate::dsp::{db_to_lin, flush_denormal, Biquad, BiquadKind, DcBlocker, Smoother};
use crate::effect::{ControlGroup, ControlSpec, VoltEffect};
use crate::neural::json::{parse_json, JsonValue};
use crate::neural::rnn::RnnModel;
use crate::neural::wavenet::{Activation, LayerArrayConfig, WaveNet, WaveNetConfig};

const PROCESS_CHUNK: usize = 128;
const RESAMPLE_BUF_CAP: usize = 512;
const RESAMPLE_FIFO_CAP: usize = 512;
const RESAMPLE_FIFO_MASK: usize = RESAMPLE_FIFO_CAP - 1;
const RESAMPLE_PRIME_SAMPLES: usize = 4;
const NUM_BUILTINS: usize = 5;
const DEFAULT_CALIBRATION_DBU: f32 = 12.0;
const DEFAULT_NAM_SAMPLE_RATE: f32 = 48_000.0;
const TARGET_LOUDNESS_DB: f32 = -18.0;
const MAX_AUTO_LEVEL_DB: f32 = 24.0;

/// Format of the currently active neural amp model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelFormat {
    NamWaveNet,
    NamLstm,
    AidaXRnn,
    RtNeural,
    BuiltInCapture,
}

/// Metadata describing an active or loaded neural amp capture.
#[derive(Debug, Clone)]
pub struct ModelInfo {
    pub name: String,
    pub format: ModelFormat,
    pub sample_rate: f32,
    pub input_level_dbu: f32,
    pub output_level_dbu: f32,
    /// Optional NAM v0.5.4 `metadata.loudness` (LUFS, nominal target -18.0).
    pub loudness_db: Option<f32>,
    /// Whether `input_level_dbu` was explicitly specified in the model JSON.
    pub has_input_level_dbu: bool,
    /// Whether `output_level_dbu` was explicitly specified in the model JSON.
    pub has_output_level_dbu: bool,
}

#[derive(Debug, Clone)]
enum NeuralEngine {
    WaveNet(WaveNet),
    Rnn(RnnModel),
}

impl NeuralEngine {
    fn reset(&mut self) {
        match self {
            Self::WaveNet(w) => w.reset(),
            Self::Rnn(r) => r.reset(),
        }
    }

    fn prewarm(&mut self) {
        match self {
            Self::WaveNet(w) => w.prewarm(),
            Self::Rnn(r) => r.prewarm(),
        }
    }

    fn process_block(&mut self, input: &[f32], output: &mut [f32]) {
        match self {
            Self::WaveNet(w) => w.process_block(input, output),
            Self::Rnn(r) => r.process_block(input, output),
        }
    }
}

#[derive(Debug, Clone)]
struct LoadedSlot {
    left: NeuralEngine,
    right: NeuralEngine,
    info: ModelInfo,
}

#[derive(Debug, Clone, Copy)]
struct ToneStack {
    bass: Biquad,
    mid: Biquad,
    treble: Biquad,
}

impl ToneStack {
    fn new() -> Self {
        Self {
            bass: Biquad::bypass(),
            mid: Biquad::bypass(),
            treble: Biquad::bypass(),
        }
    }

    fn reset(&mut self) {
        self.bass.reset();
        self.mid.reset();
        self.treble.reset();
    }

    fn update(&mut self, bass_norm: f32, mid_norm: f32, treble_norm: f32, sr: f32) {
        let bass_db = (bass_norm - 0.5) * 16.0;
        let mid_db = (mid_norm - 0.5) * 14.0;
        let treble_db = (treble_norm - 0.5) * 16.0;
        self.bass
            .set_params(BiquadKind::LowShelf, 140.0, 0.707, bass_db, sr);
        self.mid
            .set_params(BiquadKind::Peak, 750.0, 1.1, mid_db, sr);
        self.treble
            .set_params(BiquadKind::HighShelf, 3200.0, 0.707, treble_db, sr);
    }

    #[inline(always)]
    fn tick(&mut self, x: f32) -> f32 {
        let x = self.bass.tick(x);
        let x = self.mid.tick(x);
        self.treble.tick(x)
    }
}

/// 4th-order Butterworth low-pass anti-aliasing / anti-imaging filter.
#[derive(Debug, Clone, Copy)]
struct ButterworthLp4 {
    s1: Biquad,
    s2: Biquad,
}

impl ButterworthLp4 {
    fn new() -> Self {
        Self {
            s1: Biquad::bypass(),
            s2: Biquad::bypass(),
        }
    }

    fn set_cutoff(&mut self, cutoff_hz: f32, sr: f32) {
        self.s1
            .set_params(BiquadKind::LowPass, cutoff_hz, 0.541_196_1, 0.0, sr);
        self.s2
            .set_params(BiquadKind::LowPass, cutoff_hz, 1.306_563, 0.0, sr);
    }

    fn reset(&mut self) {
        self.s1.reset();
        self.s2.reset();
    }

    #[inline(always)]
    fn tick(&mut self, x: f32) -> f32 {
        self.s2.tick(self.s1.tick(x))
    }
}

/// Zero-allocation Catmull-Rom cubic streaming resampler.
#[derive(Debug, Clone, Copy)]
struct CubicResampler {
    ratio: f64, // src_sr / dst_sr
    phase: f64,
    h: [f32; 4],
}

impl CubicResampler {
    fn new() -> Self {
        Self {
            ratio: 1.0,
            phase: 0.0,
            h: [0.0; 4],
        }
    }

    fn set_rates(&mut self, src_sr: f32, dst_sr: f32) {
        self.ratio = (src_sr as f64) / (dst_sr as f64).max(1.0);
        self.reset();
    }

    fn reset(&mut self) {
        self.phase = 0.0;
        self.h = [0.0; 4];
    }

    fn process(&mut self, input: &[f32], output: &mut [f32]) -> usize {
        let mut out_idx = 0;
        for &s in input {
            self.h[0] = self.h[1];
            self.h[1] = self.h[2];
            self.h[2] = self.h[3];
            self.h[3] = s;

            while self.phase < 1.0 && out_idx < output.len() {
                let t = self.phase as f32;
                let c0 = self.h[1];
                let c1 = 0.5 * (self.h[2] - self.h[0]);
                let c2 = self.h[0] - 2.5 * self.h[1] + 2.0 * self.h[2] - 0.5 * self.h[3];
                let c3 = 0.5 * (self.h[3] - self.h[0]) + 1.5 * (self.h[1] - self.h[2]);
                output[out_idx] = ((c3 * t + c2) * t + c1) * t + c0;
                out_idx += 1;
                self.phase += self.ratio;
            }
            self.phase -= 1.0;
        }
        out_idx
    }
}

/// Fixed-capacity ring FIFO used to absorb +/-1 sample jitter on non-integer rate ratios.
#[derive(Debug, Clone)]
struct SampleFifo {
    buf: [f32; RESAMPLE_FIFO_CAP],
    read: usize,
    write: usize,
    len: usize,
}

impl SampleFifo {
    fn new() -> Self {
        Self {
            buf: [0.0; RESAMPLE_FIFO_CAP],
            read: 0,
            write: 0,
            len: 0,
        }
    }

    fn reset_primed(&mut self, prime: usize) {
        self.buf.fill(0.0);
        self.read = 0;
        self.write = prime & RESAMPLE_FIFO_MASK;
        self.len = prime.min(RESAMPLE_FIFO_CAP);
    }

    fn push_slice(&mut self, src: &[f32]) {
        for &s in src {
            if self.len < RESAMPLE_FIFO_CAP {
                self.buf[self.write] = s;
                self.write = (self.write + 1) & RESAMPLE_FIFO_MASK;
                self.len += 1;
            }
        }
    }

    fn pop_into(&mut self, dst: &mut [f32]) {
        for out in dst.iter_mut() {
            if self.len > 0 {
                *out = self.buf[self.read];
                self.read = (self.read + 1) & RESAMPLE_FIFO_MASK;
                self.len -= 1;
            } else {
                *out = 0.0;
            }
        }
    }
}

/// Pre-allocated stereo sample-rate adapter (`host_sr <-> model_sr`).
#[derive(Debug, Clone)]
struct StereoResampler {
    active: bool,
    host_sr: f32,
    model_sr: f32,
    downsample_in: bool, // host_sr > model_sr
    in_lp_l: ButterworthLp4,
    in_lp_r: ButterworthLp4,
    out_lp_l: ButterworthLp4,
    out_lp_r: ButterworthLp4,
    to_model_l: CubicResampler,
    to_model_r: CubicResampler,
    to_host_l: CubicResampler,
    to_host_r: CubicResampler,
    fifo_l: SampleFifo,
    fifo_r: SampleFifo,
    // Pre-allocated scratch buffers
    filt_l: [f32; PROCESS_CHUNK],
    filt_r: [f32; PROCESS_CHUNK],
    model_in_l: [f32; RESAMPLE_BUF_CAP],
    model_in_r: [f32; RESAMPLE_BUF_CAP],
    model_out_l: [f32; RESAMPLE_BUF_CAP],
    model_out_r: [f32; RESAMPLE_BUF_CAP],
    host_tmp_l: [f32; RESAMPLE_BUF_CAP],
    host_tmp_r: [f32; RESAMPLE_BUF_CAP],
}

impl StereoResampler {
    fn new() -> Self {
        Self {
            active: false,
            host_sr: DEFAULT_NAM_SAMPLE_RATE,
            model_sr: DEFAULT_NAM_SAMPLE_RATE,
            downsample_in: false,
            in_lp_l: ButterworthLp4::new(),
            in_lp_r: ButterworthLp4::new(),
            out_lp_l: ButterworthLp4::new(),
            out_lp_r: ButterworthLp4::new(),
            to_model_l: CubicResampler::new(),
            to_model_r: CubicResampler::new(),
            to_host_l: CubicResampler::new(),
            to_host_r: CubicResampler::new(),
            fifo_l: SampleFifo::new(),
            fifo_r: SampleFifo::new(),
            filt_l: [0.0; PROCESS_CHUNK],
            filt_r: [0.0; PROCESS_CHUNK],
            model_in_l: [0.0; RESAMPLE_BUF_CAP],
            model_in_r: [0.0; RESAMPLE_BUF_CAP],
            model_out_l: [0.0; RESAMPLE_BUF_CAP],
            model_out_r: [0.0; RESAMPLE_BUF_CAP],
            host_tmp_l: [0.0; RESAMPLE_BUF_CAP],
            host_tmp_r: [0.0; RESAMPLE_BUF_CAP],
        }
    }

    fn configure(&mut self, host_sr: f32, model_sr: f32) {
        let needs_resample = (host_sr - model_sr).abs() > 1.0;
        if self.active == needs_resample
            && (self.host_sr - host_sr).abs() <= 0.5
            && (self.model_sr - model_sr).abs() <= 0.5
        {
            return;
        }
        self.host_sr = host_sr;
        self.model_sr = model_sr;
        self.active = needs_resample;
        self.downsample_in = host_sr > model_sr;

        if needs_resample {
            let cutoff = 0.45 * host_sr.min(model_sr);
            let filter_sr = host_sr.max(model_sr);
            self.in_lp_l.set_cutoff(cutoff, filter_sr);
            self.in_lp_r.set_cutoff(cutoff, filter_sr);
            self.out_lp_l.set_cutoff(cutoff, filter_sr);
            self.out_lp_r.set_cutoff(cutoff, filter_sr);
            self.to_model_l.set_rates(host_sr, model_sr);
            self.to_model_r.set_rates(host_sr, model_sr);
            self.to_host_l.set_rates(model_sr, host_sr);
            self.to_host_r.set_rates(model_sr, host_sr);
        }
        self.reset();
    }

    fn reset(&mut self) {
        self.in_lp_l.reset();
        self.in_lp_r.reset();
        self.out_lp_l.reset();
        self.out_lp_r.reset();
        self.to_model_l.reset();
        self.to_model_r.reset();
        self.to_host_l.reset();
        self.to_host_r.reset();
        let prime = if self.active {
            RESAMPLE_PRIME_SAMPLES
        } else {
            0
        };
        self.fifo_l.reset_primed(prime);
        self.fifo_r.reset_primed(prime);
    }

    /// Maximum host samples that can be processed in one chunk without exceeding `RESAMPLE_BUF_CAP`.
    #[inline]
    fn max_host_chunk(&self) -> usize {
        if !self.active || self.downsample_in {
            PROCESS_CHUNK
        } else {
            let safe = ((RESAMPLE_BUF_CAP - 16) as f64 * (self.host_sr as f64)
                / (self.model_sr as f64)) as usize;
            safe.clamp(1, PROCESS_CHUNK)
        }
    }

    /// Process `n` host-rate samples through `slot` at `model_sr`, writing `n` host-rate outputs.
    fn process_stereo(
        &mut self,
        slot: &mut LoadedSlot,
        in_l: &[f32],
        in_r: &[f32],
        out_l: &mut [f32],
        out_r: &mut [f32],
    ) {
        let n = in_l.len();
        let m = if self.downsample_in {
            // host_sr > model_sr: anti-alias at host_sr, downsample to model_sr
            for i in 0..n {
                self.filt_l[i] = self.in_lp_l.tick(in_l[i]);
                self.filt_r[i] = self.in_lp_r.tick(in_r[i]);
            }
            let ml = self
                .to_model_l
                .process(&self.filt_l[..n], &mut self.model_in_l);
            let mr = self
                .to_model_r
                .process(&self.filt_r[..n], &mut self.model_in_r);
            ml.min(mr)
        } else {
            // host_sr < model_sr: upsample to model_sr, anti-image at model_sr
            let ml = self.to_model_l.process(in_l, &mut self.model_in_l);
            let mr = self.to_model_r.process(in_r, &mut self.model_in_r);
            let m = ml.min(mr);
            for i in 0..m {
                self.model_in_l[i] = self.in_lp_l.tick(self.model_in_l[i]);
                self.model_in_r[i] = self.in_lp_r.tick(self.model_in_r[i]);
            }
            m
        };

        if m > 0 {
            slot.left
                .process_block(&self.model_in_l[..m], &mut self.model_out_l[..m]);
            slot.right
                .process_block(&self.model_in_r[..m], &mut self.model_out_r[..m]);

            let k = if self.downsample_in {
                // Upsample model_sr -> host_sr, then anti-image at host_sr
                let kl = self
                    .to_host_l
                    .process(&self.model_out_l[..m], &mut self.host_tmp_l);
                let kr = self
                    .to_host_r
                    .process(&self.model_out_r[..m], &mut self.host_tmp_r);
                let k = kl.min(kr);
                for i in 0..k {
                    self.host_tmp_l[i] = self.out_lp_l.tick(self.host_tmp_l[i]);
                    self.host_tmp_r[i] = self.out_lp_r.tick(self.host_tmp_r[i]);
                }
                k
            } else {
                // Anti-alias at model_sr, then downsample model_sr -> host_sr
                for i in 0..m {
                    self.model_out_l[i] = self.out_lp_l.tick(self.model_out_l[i]);
                    self.model_out_r[i] = self.out_lp_r.tick(self.model_out_r[i]);
                }
                let kl = self
                    .to_host_l
                    .process(&self.model_out_l[..m], &mut self.host_tmp_l);
                let kr = self
                    .to_host_r
                    .process(&self.model_out_r[..m], &mut self.host_tmp_r);
                kl.min(kr)
            };

            self.fifo_l.push_slice(&self.host_tmp_l[..k]);
            self.fifo_r.push_slice(&self.host_tmp_r[..k]);
        }

        self.fifo_l.pop_into(out_l);
        self.fifo_r.pop_into(out_r);
    }
}

static NEURAL_AMP_CONTROLS: [ControlSpec; 9] = [
    ControlSpec::new("model", "Amp Model", ControlGroup::Amp, 0.0, false, ""),
    ControlSpec::new("input_gain", "Input", ControlGroup::Amp, 0.5, true, "dB"),
    ControlSpec::new("output_gain", "Output", ControlGroup::Amp, 0.5, true, "dB"),
    ControlSpec::new("bass", "Bass", ControlGroup::Eq, 0.5, true, "dB"),
    ControlSpec::new("mid", "Mid", ControlGroup::Eq, 0.5, true, "dB"),
    ControlSpec::new("treble", "Treble", ControlGroup::Eq, 0.5, true, "dB"),
    ControlSpec::new("calibrate", "dBu Cal", ControlGroup::Amp, 0.0, false, ""),
    ControlSpec::new("mix", "Mix", ControlGroup::Global, 1.0, false, "%"),
    ControlSpec::new("bypass", "Bypass", ControlGroup::Global, 0.0, false, ""),
];

/// Unified stereo Neural Amp Processor implementing [`VoltEffect`].
pub struct NeuralAmpProcessor {
    sr: f32,
    builtins: Vec<LoadedSlot>,
    external: Option<LoadedSlot>,
    active_slot: usize, // 0..=4 built-in, 5 external

    // Normalized parameters
    model_norm: f32,
    input_gain_norm: f32,
    output_gain_norm: f32,
    bass_norm: f32,
    mid_norm: f32,
    treble_norm: f32,
    calibrate_norm: f32,
    mix_norm: f32,
    bypassed: bool,

    // Auto-level compensation (from NAM v0.5.4 metadata.loudness or runtime override)
    auto_level_enabled: bool,
    auto_level_override_db: Option<f32>,

    // Smoothers & per-channel DSP
    in_gain_sm: Smoother,
    out_gain_sm: Smoother,
    mix_sm: Smoother,
    dc_l: DcBlocker,
    dc_r: DcBlocker,
    tone_l: ToneStack,
    tone_r: ToneStack,
    resampler: Box<StereoResampler>,

    // Pre-allocated chunk scratch buffers (zero allocations in process())
    dry_l: [f32; PROCESS_CHUNK],
    dry_r: [f32; PROCESS_CHUNK],
    in_l: [f32; PROCESS_CHUNK],
    in_r: [f32; PROCESS_CHUNK],
    out_l: [f32; PROCESS_CHUNK],
    out_r: [f32; PROCESS_CHUNK],
}

impl Default for NeuralAmpProcessor {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl NeuralAmpProcessor {
    pub fn new(sr: f32) -> Self {
        let sr = sr.max(8000.0);
        let builtins = build_factory_captures(sr);
        let mut proc = Self {
            sr,
            builtins,
            external: None,
            active_slot: 0,
            model_norm: 0.0,
            input_gain_norm: 0.5,
            output_gain_norm: 0.5,
            bass_norm: 0.5,
            mid_norm: 0.5,
            treble_norm: 0.5,
            calibrate_norm: 0.0,
            mix_norm: 1.0,
            bypassed: false,
            auto_level_enabled: true,
            auto_level_override_db: None,
            in_gain_sm: Smoother::new(1.0, 8.0, sr),
            out_gain_sm: Smoother::new(1.0, 8.0, sr),
            mix_sm: Smoother::new(1.0, 8.0, sr),
            dc_l: DcBlocker::new(sr),
            dc_r: DcBlocker::new(sr),
            tone_l: ToneStack::new(),
            tone_r: ToneStack::new(),
            resampler: Box::new(StereoResampler::new()),
            dry_l: [0.0; PROCESS_CHUNK],
            dry_r: [0.0; PROCESS_CHUNK],
            in_l: [0.0; PROCESS_CHUNK],
            in_r: [0.0; PROCESS_CHUNK],
            out_l: [0.0; PROCESS_CHUNK],
            out_r: [0.0; PROCESS_CHUNK],
        };
        proc.update_tone_stack();
        proc.update_gain_targets();
        proc
    }

    /// Auto-detect and load a `.nam` (WaveNet/LSTM), `.aidax` (PyTorch SimpleRNN),
    /// or RTNeural Keras sequential JSON model, pre-warm it, and activate slot 5.
    pub fn load_model_json(&mut self, json_str: &str) -> Result<ModelInfo, String> {
        let root = parse_json(json_str)?;

        let (engine, format, default_name) = if let Some(arch) =
            root.get("architecture").and_then(JsonValue::as_str)
        {
            match arch {
                "WaveNet" => (
                    NeuralEngine::WaveNet(WaveNet::from_json(&root)?),
                    ModelFormat::NamWaveNet,
                    "External NAM WaveNet",
                ),
                "LSTM" => (
                    NeuralEngine::Rnn(RnnModel::from_nam_lstm_json(&root)?),
                    ModelFormat::NamLstm,
                    "External NAM LSTM",
                ),
                other => {
                    return Err(format!("Unsupported .nam architecture '{}'", other));
                }
            }
        } else if root.get("model_data").is_some() && root.get("state_dict").is_some() {
            (
                NeuralEngine::Rnn(RnnModel::from_aidax_json(&root)?),
                ModelFormat::AidaXRnn,
                "External AIDA-X RNN",
            )
        } else if root.get("layers").is_some() {
            (
                NeuralEngine::Rnn(RnnModel::from_rtneural_json(&root)?),
                ModelFormat::RtNeural,
                "External RTNeural",
            )
        } else {
            return Err(
                "Unrecognized neural model JSON: expected .nam, .aidax, or RTNeural format"
                    .to_string(),
            );
        };

        let meta = root.get("metadata");
        let name = meta
            .and_then(|m| m.get("name"))
            .or_else(|| root.get("name"))
            .and_then(JsonValue::as_str)
            .unwrap_or(default_name)
            .to_string();
        let default_sr = match format {
            ModelFormat::NamWaveNet | ModelFormat::NamLstm => DEFAULT_NAM_SAMPLE_RATE,
            _ => self.sr,
        };
        let sample_rate = root
            .get_f32("sample_rate")
            .or_else(|| meta.and_then(|m| m.get_f32("sample_rate")))
            .filter(|&sr| sr >= 8000.0)
            .unwrap_or(default_sr);
        let parsed_in_dbu = meta
            .and_then(|m| m.get_f32("input_level_dbu"))
            .or_else(|| root.get_f32("input_level_dbu"));
        let parsed_out_dbu = meta
            .and_then(|m| m.get_f32("output_level_dbu"))
            .or_else(|| root.get_f32("output_level_dbu"));
        let loudness_db = meta
            .and_then(|m| m.get_f32("loudness"))
            .or_else(|| root.get_f32("loudness"));

        let info = ModelInfo {
            name,
            format,
            sample_rate,
            input_level_dbu: parsed_in_dbu.unwrap_or(DEFAULT_CALIBRATION_DBU),
            output_level_dbu: parsed_out_dbu.unwrap_or(DEFAULT_CALIBRATION_DBU),
            loudness_db,
            has_input_level_dbu: parsed_in_dbu.is_some(),
            has_output_level_dbu: parsed_out_dbu.is_some(),
        };

        let mut left = engine;
        left.prewarm();
        let right = left.clone();

        self.external = Some(LoadedSlot {
            left,
            right,
            info: info.clone(),
        });
        self.active_slot = NUM_BUILTINS;
        self.model_norm = 1.0;
        self.auto_level_override_db = None;
        self.sync_resampler();
        self.update_gain_targets();

        Ok(info)
    }

    /// Set an explicit runtime auto-level compensation gain in dB (e.g., from an external
    /// catalog's measured `loudness_db` offset). Clamped to `[-24.0, +24.0]` dB.
    pub fn set_auto_level_db(&mut self, gain_db: f32) {
        if gain_db.is_finite() {
            self.auto_level_override_db = Some(gain_db.clamp(-MAX_AUTO_LEVEL_DB, MAX_AUTO_LEVEL_DB));
            self.update_gain_targets();
        }
    }

    /// Clear any manual auto-level override and fall back to the active model's `metadata.loudness`.
    pub fn clear_auto_level_db(&mut self) {
        self.auto_level_override_db = None;
        self.update_gain_targets();
    }

    /// Enable or disable automatic loudness compensation from NAM v0.5.4 `metadata.loudness`.
    pub fn set_auto_level_enabled(&mut self, enabled: bool) {
        self.auto_level_enabled = enabled;
        self.update_gain_targets();
    }

    /// Active auto-level compensation gain in dB currently applied to the output stage.
    pub fn auto_level_db(&self) -> f32 {
        if let Some(override_db) = self.auto_level_override_db {
            return override_db;
        }
        if self.auto_level_enabled {
            if let Some(lufs) = self.model_info().loudness_db {
                return (TARGET_LOUDNESS_DB - lufs).clamp(-MAX_AUTO_LEVEL_DB, MAX_AUTO_LEVEL_DB);
            }
        }
        0.0
    }

    /// Returns true if the active model is being sample-rate adapted (`host_sr != model.sample_rate`).
    pub fn is_resampling(&self) -> bool {
        self.resampler.active
    }

    fn sync_resampler(&mut self) {
        let model_sr = self.model_info().sample_rate;
        self.resampler.configure(self.sr, model_sr);
    }

    /// Return metadata for the currently active model slot.
    pub fn model_info(&self) -> &ModelInfo {
        if self.active_slot >= NUM_BUILTINS {
            if let Some(ext) = &self.external {
                return &ext.info;
            }
        }
        &self.builtins[self.active_slot.min(NUM_BUILTINS - 1)].info
    }

    fn update_tone_stack(&mut self) {
        self.tone_l
            .update(self.bass_norm, self.mid_norm, self.treble_norm, self.sr);
        self.tone_r
            .update(self.bass_norm, self.mid_norm, self.treble_norm, self.sr);
    }

    fn update_gain_targets(&mut self) {
        let mut in_db = (self.input_gain_norm - 0.5) * 36.0;
        let mut out_db = (self.output_gain_norm - 0.5) * 36.0;

        if self.calibrate_norm >= 0.5 {
            let info = self.model_info();
            // Calibrate against nominal +12 dBu interface headroom
            in_db += DEFAULT_CALIBRATION_DBU - info.input_level_dbu;
            out_db += info.output_level_dbu - DEFAULT_CALIBRATION_DBU;
        }
        out_db += self.auto_level_db();

        self.in_gain_sm.set_target(db_to_lin(in_db));
        self.out_gain_sm.set_target(db_to_lin(out_db));
        self.mix_sm.set_target(self.mix_norm);
    }
}

impl VoltEffect for NeuralAmpProcessor {
    fn id(&self) -> &'static str {
        "neural_amp"
    }

    fn name(&self) -> &'static str {
        "VOLT Neural Amp"
    }

    fn family(&self) -> &'static str {
        "Amp"
    }

    fn controls(&self) -> &'static [ControlSpec] {
        &NEURAL_AMP_CONTROLS
    }

    fn set_control(&mut self, id: &str, norm: f32) -> bool {
        let v = norm.clamp(0.0, 1.0);
        match id {
            "model" => {
                self.model_norm = v;
                let max_idx = if self.external.is_some() {
                    NUM_BUILTINS
                } else {
                    NUM_BUILTINS - 1
                };
                self.active_slot = ((v * (NUM_BUILTINS as f32)).round() as usize).min(max_idx);
                self.sync_resampler();
                self.update_gain_targets();
                true
            }
            "input_gain" => {
                self.input_gain_norm = v;
                self.update_gain_targets();
                true
            }
            "output_gain" => {
                self.output_gain_norm = v;
                self.update_gain_targets();
                true
            }
            "bass" => {
                self.bass_norm = v;
                self.update_tone_stack();
                true
            }
            "mid" => {
                self.mid_norm = v;
                self.update_tone_stack();
                true
            }
            "treble" => {
                self.treble_norm = v;
                self.update_tone_stack();
                true
            }
            "calibrate" => {
                self.calibrate_norm = v;
                self.update_gain_targets();
                true
            }
            "mix" => {
                self.mix_norm = v;
                self.update_gain_targets();
                true
            }
            "bypass" => {
                self.bypassed = v >= 0.5;
                true
            }
            _ => false,
        }
    }

    fn get_control(&self, id: &str) -> Option<f32> {
        match id {
            "model" => Some(self.model_norm),
            "input_gain" => Some(self.input_gain_norm),
            "output_gain" => Some(self.output_gain_norm),
            "bass" => Some(self.bass_norm),
            "mid" => Some(self.mid_norm),
            "treble" => Some(self.treble_norm),
            "calibrate" => Some(self.calibrate_norm),
            "mix" => Some(self.mix_norm),
            "bypass" => Some(if self.bypassed { 1.0 } else { 0.0 }),
            _ => None,
        }
    }

    fn set_sample_rate(&mut self, sr: f32) {
        self.sr = sr.max(8000.0);
        for slot in &mut self.builtins {
            slot.info.sample_rate = self.sr;
        }
        self.in_gain_sm.set_time(8.0, self.sr);
        self.out_gain_sm.set_time(8.0, self.sr);
        self.mix_sm.set_time(8.0, self.sr);
        self.dc_l.set_sample_rate(self.sr);
        self.dc_r.set_sample_rate(self.sr);
        self.sync_resampler();
        self.update_tone_stack();
    }

    fn reset(&mut self) {
        for slot in &mut self.builtins {
            slot.left.reset();
            slot.right.reset();
        }
        if let Some(ext) = &mut self.external {
            ext.left.reset();
            ext.right.reset();
        }
        self.dc_l.reset();
        self.dc_r.reset();
        self.tone_l.reset();
        self.tone_r.reset();
        self.resampler.reset();
    }

    fn process(&mut self, left: &mut [f32], right: &mut [f32]) {
        if self.bypassed {
            return;
        }
        let total = left.len().min(right.len());
        let max_chunk = self.resampler.max_host_chunk();
        let mut offset = 0;

        while offset < total {
            let n = (total - offset).min(max_chunk);

            for i in 0..n {
                let g_in = self.in_gain_sm.next();
                let dl = left[offset + i];
                let dr = right[offset + i];
                self.dry_l[i] = dl;
                self.dry_r[i] = dr;
                self.in_l[i] = dl * g_in;
                self.in_r[i] = dr * g_in;
            }

            {
                let slot = if self.active_slot >= NUM_BUILTINS && self.external.is_some() {
                    self.external.as_mut().unwrap()
                } else {
                    let idx = self.active_slot.min(NUM_BUILTINS - 1);
                    &mut self.builtins[idx]
                };
                if self.resampler.active {
                    self.resampler.process_stereo(
                        slot,
                        &self.in_l[..n],
                        &self.in_r[..n],
                        &mut self.out_l[..n],
                        &mut self.out_r[..n],
                    );
                } else {
                    slot.left.process_block(&self.in_l[..n], &mut self.out_l[..n]);
                    slot.right
                        .process_block(&self.in_r[..n], &mut self.out_r[..n]);
                }
            }

            for i in 0..n {
                let g_out = self.out_gain_sm.next();
                let mix = self.mix_sm.next();

                let wl = self.tone_l.tick(self.dc_l.tick(self.out_l[i])) * g_out;
                let wr = self.tone_r.tick(self.dc_r.tick(self.out_r[i])) * g_out;

                let out_l = flush_denormal(self.dry_l[i] * (1.0 - mix) + wl * mix);
                let out_r = flush_denormal(self.dry_r[i] * (1.0 - mix) + wr * mix);
                // High-headroom safety ceiling prevents biquad slam spikes while transparent below +/-4.0
                left[offset + i] = 8.0 * crate::dsp::fast_tanh(out_l * 0.125);
                right[offset + i] = 8.0 * crate::dsp::fast_tanh(out_r * 0.125);
            }

            offset += n;
        }
    }

    fn bypassed(&self) -> bool {
        self.bypassed
    }

    fn set_bypassed(&mut self, bypassed: bool) {
        self.bypassed = bypassed;
    }
}

/// Voicing parameters for synthesizing compact factory WaveNet amp captures.
struct BuiltinVoicing {
    name: &'static str,
    drive: f32,
    asymmetry: f32,
    presence: f32,
    low_weight: f32,
    head_scale: f32,
    activation: Activation,
    gated: bool,
}

fn build_factory_captures(sr: f32) -> Vec<LoadedSlot> {
    const VOICINGS: [BuiltinVoicing; NUM_BUILTINS] = [
        BuiltinVoicing {
            name: "Clean Boutique",
            drive: 1.15,
            asymmetry: 0.04,
            presence: 0.22,
            low_weight: 0.18,
            head_scale: 0.58,
            activation: Activation::Tanh,
            gated: false,
        },
        BuiltinVoicing {
            name: "Edge of Breakup",
            drive: 2.35,
            asymmetry: 0.12,
            presence: 0.28,
            low_weight: 0.16,
            head_scale: 0.44,
            activation: Activation::Tanh,
            gated: false,
        },
        BuiltinVoicing {
            name: "British Crunch",
            drive: 4.2,
            asymmetry: 0.16,
            presence: 0.35,
            low_weight: 0.10,
            head_scale: 0.36,
            activation: Activation::Tanh,
            gated: true,
        },
        BuiltinVoicing {
            name: "Modern High-Gain",
            drive: 7.5,
            asymmetry: 0.10,
            presence: 0.42,
            low_weight: 0.06,
            head_scale: 0.32,
            activation: Activation::FastTanh,
            gated: true,
        },
        BuiltinVoicing {
            name: "Bass SVT",
            drive: 2.6,
            asymmetry: 0.09,
            presence: 0.08,
            low_weight: 0.48,
            head_scale: 0.46,
            activation: Activation::Tanh,
            gated: false,
        },
    ];

    VOICINGS
        .iter()
        .map(|v| {
            let mut wn = synthesize_voiced_wavenet(v);
            wn.prewarm();
            let left = NeuralEngine::WaveNet(wn);
            let right = left.clone();
            LoadedSlot {
                left,
                right,
                info: ModelInfo {
                    name: v.name.to_string(),
                    format: ModelFormat::BuiltInCapture,
                    sample_rate: sr,
                    input_level_dbu: DEFAULT_CALIBRATION_DBU,
                    output_level_dbu: DEFAULT_CALIBRATION_DBU,
                    loudness_db: None,
                    has_input_level_dbu: false,
                    has_output_level_dbu: false,
                },
            }
        })
        .collect()
}

/// Build a real compact 2-layer causal WaveNet with musically voiced tube-stage weights.
fn synthesize_voiced_wavenet(v: &BuiltinVoicing) -> WaveNet {
    let channels = 4usize;
    let bottleneck = 4usize;
    let kernel_size = 3usize;
    let dilations = vec![1usize, 2usize];
    let z_ch = if v.gated { bottleneck * 2 } else { bottleneck };

    let mut weights = Vec::new();

    // 1. rechannel (4 x 1): split into clean/warm/bite/sub-harmonic paths
    weights.extend_from_slice(&[
        v.drive * 0.65,
        -v.drive * 0.55,
        v.drive * (0.45 + v.presence),
        v.drive * (0.35 + v.low_weight),
    ]);

    // 2. Layers
    for (layer_idx, &_dil) in dilations.iter().enumerate() {
        let stage_gain = if layer_idx == 0 { 0.45 } else { 0.65 };

        // conv weights: [z_ch][channels][kernel_size]
        for oc in 0..z_ch {
            let is_gate = v.gated && oc >= bottleneck;
            let ch_target = oc % channels;
            for ic in 0..channels {
                if ic == ch_target {
                    if is_gate {
                        // Gate path responds smoothly to signal envelope/level
                        weights.extend_from_slice(&[0.12, 0.20, 0.25]);
                    } else if ch_target == 2 {
                        // Presence / high-pass-leaning tap
                        weights.extend_from_slice(&[
                            -0.25 * v.presence,
                            -0.10 * v.presence,
                            stage_gain * (0.7 + v.presence),
                        ]);
                    } else if ch_target == 3 {
                        // Warm low-pass-leaning tap
                        weights.extend_from_slice(&[
                            stage_gain * (0.30 + v.low_weight * 0.4),
                            stage_gain * (0.35 + v.low_weight * 0.4),
                            stage_gain * (0.35 + v.low_weight * 0.2),
                        ]);
                    } else {
                        // Primary tube gain stage
                        weights.extend_from_slice(&[
                            stage_gain * 0.15,
                            stage_gain * 0.25,
                            stage_gain * 0.65,
                        ]);
                    }
                } else {
                    // Subtle inter-channel harmonic coupling
                    let c = if (ic + oc) % 2 == 0 { 0.04 } else { -0.03 };
                    weights.extend_from_slice(&[0.0, c * 0.5, c]);
                }
            }
        }

        // conv bias: [z_ch] (asymmetry creates even-order tube harmonics)
        for oc in 0..z_ch {
            if v.gated && oc >= bottleneck {
                weights.push(0.85); // open gate bias
            } else {
                let sign = if oc % 2 == 0 { 1.0 } else { -0.65 };
                weights.push(v.asymmetry * sign);
            }
        }

        // input_mixin: [z_ch][1]
        for oc in 0..z_ch {
            if v.gated && oc >= bottleneck {
                weights.push(0.25 * v.drive.min(3.0));
            } else {
                let sign = if oc == 1 { -1.0 } else { 1.0 };
                weights.push(sign * v.drive * (0.28 + 0.06 * (oc as f32)));
            }
        }

        // 1x1 residual: [channels][bottleneck] + [channels] bias
        for oc in 0..channels {
            for ic in 0..bottleneck {
                if oc == ic {
                    weights.push(0.25);
                } else {
                    weights.push(0.0);
                }
            }
        }
        for _ in 0..channels {
            weights.push(0.0);
        }
    }

    // 3. head_rechannel: [1][bottleneck] + bias
    weights.extend_from_slice(&[0.45, -0.35, 0.25 + v.presence * 0.35, 0.25 + v.low_weight * 0.4]);
    weights.push(0.0);

    // 4. head_scale
    weights.push(v.head_scale);

    let cfg = WaveNetConfig {
        layers: vec![LayerArrayConfig {
            input_size: 1,
            condition_size: 1,
            head_size: 1,
            channels,
            bottleneck,
            kernel_size,
            dilations,
            activation: v.activation,
            gated: v.gated,
            head_bias: true,
        }],
        head_scale: v.head_scale,
    };

    WaveNet::from_config_and_weights(cfg, &weights).expect("valid builtin WaveNet")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_builtin_captures_produce_clean_musical_output() {
        let mut amp = NeuralAmpProcessor::new(48_000.0);
        for slot in 0..NUM_BUILTINS {
            amp.set_control("model", slot as f32 / (NUM_BUILTINS as f32));
            let info = amp.model_info();
            assert_eq!(info.format, ModelFormat::BuiltInCapture);

            let mut l: Vec<f32> = (0..256)
                .map(|i| (2.0 * core::f32::consts::PI * 220.0 * i as f32 / 48_000.0).sin() * 0.35)
                .collect();
            let mut r = l.clone();
            amp.process(&mut l, &mut r);

            assert!(l.iter().all(|v| v.is_finite()));
            assert!(r.iter().all(|v| v.is_finite()));
            let rms = (l.iter().map(|v| v * v).sum::<f32>() / l.len() as f32).sqrt();
            assert!(
                rms > 0.02 && rms < 2.5,
                "Slot {} ({}) unexpected RMS {}",
                slot,
                amp.model_info().name,
                rms
            );
        }
    }

    #[test]
    fn auto_detect_and_load_aidax_model() {
        let mut amp = NeuralAmpProcessor::new(48_000.0);
        let aidax_json = r#"{
            "name": "Test AIDA-X GRU",
            "model_data": {
                "unit_type": "GRU",
                "input_size": 1,
                "hidden_size": 2,
                "num_layers": 1,
                "skip": 1
            },
            "state_dict": {
                "rec.weight_ih_l0": [[0.2], [-0.2], [0.3], [0.1], [0.5], [-0.4]],
                "rec.weight_hh_l0": [[0.1, 0.0], [0.0, 0.1], [0.1, -0.1], [-0.1, 0.1], [0.1, 0.1], [-0.1, 0.1]],
                "rec.bias_ih_l0": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                "rec.bias_hh_l0": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                "lin.weight": [[0.35, -0.35]],
                "lin.bias": [0.0]
            }
        }"#;

        let info = amp.load_model_json(aidax_json).expect("load aidax");
        assert_eq!(info.format, ModelFormat::AidaXRnn);
        assert_eq!(info.name, "Test AIDA-X GRU");
        assert_eq!(amp.model_info().format, ModelFormat::AidaXRnn);

        let mut l = vec![0.4f32; 128];
        let mut r = vec![-0.4f32; 128];
        amp.process(&mut l, &mut r);
        assert!(l.iter().all(|v| v.is_finite()));
        assert!(l[127].abs() > 0.1);
        assert!(r[127].abs() > 0.1);
    }

    /// Build a compact valid NAM v0.5.4 WaveNet JSON with multi-tap dilations [1, 2, 4, 8]
    /// and optional metadata fields for calibration and resampling tests.
    fn make_test_nam_json(
        sample_rate: Option<f32>,
        loudness: Option<f32>,
        in_dbu: Option<f32>,
        out_dbu: Option<f32>,
    ) -> String {
        // 1 layer array: channels=2, bottleneck=2, kernel_size=3, dilations=[1,2,4,8], gated=false
        // Weight count:
        // rechannel: 2*1 = 2
        // 4 layers, each:
        //   conv weights: 2*2*3 = 12, conv bias: 2
        //   input_mixin: 2*1 = 2
        //   1x1 residual: 2*2 = 4, 1x1 bias: 2
        //   total per layer = 22 -> 4*22 = 88
        // head_rechannel: 1*2 + 1 bias = 3
        // head_scale: 1
        let mut w: Vec<f32> = Vec::new();
        // rechannel
        w.extend_from_slice(&[1.4, -0.9]);
        // 4 dilated layers
        for layer in 0..4 {
            let g = 0.25 + 0.08 * (layer as f32);
            // conv [2][2][3]
            w.extend_from_slice(&[
                g * 0.3, g * 0.4, g * 0.7,  0.05, -0.04, 0.06,
                -0.05, 0.04, -0.06,         g * 0.25, g * 0.35, g * 0.6,
            ]);
            // conv bias [2] (slight asymmetry for even harmonics)
            w.extend_from_slice(&[0.08, -0.05]);
            // input_mixin [2][1]
            w.extend_from_slice(&[0.5, -0.4]);
            // 1x1 [2][2] + bias [2]
            w.extend_from_slice(&[0.35, 0.0, 0.0, 0.35, 0.0, 0.0]);
        }
        // head_rechannel [1][2] + bias [1]
        w.extend_from_slice(&[0.55, -0.45, 0.0]);
        // head_scale
        w.push(0.5);

        let weights_str: String = w
            .iter()
            .map(|v| format!("{:.5}", v))
            .collect::<Vec<_>>()
            .join(",");

        let sr_field = match sample_rate {
            Some(sr) => format!(r#""sample_rate": {},"#, sr),
            None => String::new(),
        };
        let mut meta_parts = vec![r#""name": "Test NAM v0.5.4""#.to_string()];
        if let Some(l) = loudness {
            meta_parts.push(format!(r#""loudness": {}"#, l));
        }
        if let Some(i) = in_dbu {
            meta_parts.push(format!(r#""input_level_dbu": {}"#, i));
        }
        if let Some(o) = out_dbu {
            meta_parts.push(format!(r#""output_level_dbu": {}"#, o));
        }

        format!(
            r#"{{
                "version": "0.5.4",
                "architecture": "WaveNet",
                {sr_field}
                "metadata": {{ {meta} }},
                "config": {{
                    "layers": [{{
                        "input_size": 1,
                        "condition_size": 1,
                        "head_size": 1,
                        "channels": 2,
                        "bottleneck": 2,
                        "kernel_size": 3,
                        "dilations": [1, 2, 4, 8],
                        "activation": "Tanh",
                        "gated": false,
                        "head_bias": true
                    }}],
                    "head_scale": 0.5
                }},
                "weights": [{weights_str}]
            }}"#,
            meta = meta_parts.join(", ")
        )
    }

    #[test]
    fn nam_v054_metadata_and_auto_level_compensation() {
        let json = make_test_nam_json(Some(48_000.0), Some(-24.0), Some(18.0), Some(14.0));
        let mut amp = NeuralAmpProcessor::new(48_000.0);
        let info = amp.load_model_json(&json).expect("load nam v0.5.4");

        assert_eq!(info.format, ModelFormat::NamWaveNet);
        assert_eq!(info.sample_rate, 48_000.0);
        assert_eq!(info.loudness_db, Some(-24.0));
        assert!(info.has_input_level_dbu);
        assert!(info.has_output_level_dbu);
        assert!((info.input_level_dbu - 18.0).abs() < 1e-4);
        assert!((info.output_level_dbu - 14.0).abs() < 1e-4);
        // -18.0 - (-24.0) = +6.0 dB automatic compensation
        assert!((amp.auto_level_db() - 6.0).abs() < 1e-4);

        // Compare output RMS with auto-level ON (+6 dB) vs OFF (0 dB)
        let sig: Vec<f32> = (0..4096)
            .map(|i| (2.0 * core::f32::consts::PI * 220.0 * i as f32 / 48_000.0).sin() * 0.25)
            .collect();

        let mut l_auto = sig.clone();
        let mut r_auto = sig.clone();
        amp.process(&mut l_auto, &mut r_auto);
        let rms_auto =
            (l_auto[2048..].iter().map(|v| v * v).sum::<f32>() / 2048.0).sqrt();

        amp.set_auto_level_enabled(false);
        amp.reset();
        let mut l_raw = sig.clone();
        let mut r_raw = sig.clone();
        amp.process(&mut l_raw, &mut r_raw);
        let rms_raw = (l_raw[2048..].iter().map(|v| v * v).sum::<f32>() / 2048.0).sqrt();

        let gain_db = 20.0 * (rms_auto / rms_raw).log10();
        assert!(
            (gain_db - 6.0).abs() < 0.25,
            "Expected ~+6.0 dB auto-level gain, got {:.2} dB",
            gain_db
        );

        // Manual runtime override via set_auto_level_db
        amp.set_auto_level_db(-3.5);
        assert!((amp.auto_level_db() - (-3.5)).abs() < 1e-4);
        amp.clear_auto_level_db();
        assert!((amp.auto_level_db() - 0.0).abs() < 1e-4); // auto_level_enabled is false
        amp.set_auto_level_enabled(true);
        assert!((amp.auto_level_db() - 6.0).abs() < 1e-4);
    }

    #[test]
    fn resample_48k_model_at_96k_preserves_pitch_tone_and_envelope() {
        // Model without explicit sample_rate defaults to 48 kHz per NAM spec
        let json = make_test_nam_json(None, None, None, None);

        let mut amp_48 = NeuralAmpProcessor::new(48_000.0);
        let info_48 = amp_48.load_model_json(&json).expect("load 48k");
        assert_eq!(info_48.sample_rate, 48_000.0);
        assert!(!amp_48.is_resampling());

        let mut amp_96 = NeuralAmpProcessor::new(96_000.0);
        let info_96 = amp_96.load_model_json(&json).expect("load 96k");
        assert_eq!(info_96.sample_rate, 48_000.0);
        assert!(amp_96.is_resampling());

        // Generate identical 0.25s multi-harmonic decaying pluck at 48 kHz and 96 kHz
        let dur_s = 0.25f32;
        let gen = |sr: f32| -> Vec<f32> {
            let n = (sr * dur_s) as usize;
            (0..n)
                .map(|i| {
                    let t = i as f32 / sr;
                    let env = (-t / 0.09).exp() * (1.0 - (-t / 0.004).exp());
                    let s = 0.65 * (2.0 * core::f32::consts::PI * 220.0 * t).sin()
                        + 0.35 * (2.0 * core::f32::consts::PI * 554.37 * t).sin();
                    0.45 * env * s
                })
                .collect()
        };

        let mut l48 = gen(48_000.0);
        let mut r48 = l48.clone();
        amp_48.process(&mut l48, &mut r48);

        let mut l96 = gen(96_000.0);
        let mut r96 = l96.clone();
        // Process in realistic 128-sample host blocks
        for (cl, cr) in l96.chunks_mut(128).zip(r96.chunks_mut(128)) {
            amp_96.process(cl, cr);
        }

        assert!(l96.iter().all(|v| v.is_finite()));
        assert!(r96.iter().all(|v| v.is_finite()));

        // Decimate 96 kHz output by 2 to compare sample-by-sample against 48 kHz reference
        let l96_dec: Vec<f32> = l96.iter().step_by(2).copied().collect();
        let n = l48.len().min(l96_dec.len());

        // Find best constant integer lag in [0..24] samples (FIFO prime + filter group delay)
        let mut best_corr = -1.0f64;
        let mut best_lag = 0usize;
        let start = 200;
        let end = n - 32;
        for lag in 0..24 {
            let (mut num, mut d1, mut d2) = (0.0f64, 0.0f64, 0.0f64);
            for i in start..end {
                let a = l48[i] as f64;
                let b = l96_dec[i + lag] as f64;
                num += a * b;
                d1 += a * a;
                d2 += b * b;
            }
            let corr = num / (d1 * d2).sqrt().max(1e-12);
            if corr > best_corr {
                best_corr = corr;
                best_lag = lag;
            }
        }

        let rms48 = (l48[start..end].iter().map(|v| (*v as f64).powi(2)).sum::<f64>()
            / (end - start) as f64)
            .sqrt();
        let rms96 = (l96_dec[start + best_lag..end + best_lag]
            .iter()
            .map(|v| (*v as f64).powi(2))
            .sum::<f64>()
            / (end - start) as f64)
            .sqrt();
        let rms_diff_db = (20.0 * (rms96 / rms48).log10()).abs();

        assert!(
            best_corr > 0.99,
            "96 kHz resampled 48 kHz model waveform correlation too low: {:.5} (lag={})",
            best_corr,
            best_lag
        );
        assert!(
            rms_diff_db < 0.5,
            "96 kHz resampled 48 kHz model RMS mismatch: {:.3} dB",
            rms_diff_db
        );

        // Also verify non-integer ratio: 44.1 kHz host running 48 kHz model
        let mut amp_441 = NeuralAmpProcessor::new(44_100.0);
        amp_441.load_model_json(&json).expect("load 44.1k");
        assert!(amp_441.is_resampling());
        let mut l441 = gen(44_100.0);
        let mut r441 = l441.clone();
        for (cl, cr) in l441.chunks_mut(128).zip(r441.chunks_mut(128)) {
            amp_441.process(cl, cr);
        }
        assert!(l441.iter().all(|v| v.is_finite()));
        let rms441 = (l441[200..].iter().map(|v| (*v as f64).powi(2)).sum::<f64>()
            / (l441.len() - 200) as f64)
            .sqrt();
        let rms_diff_441_db = (20.0 * (rms441 / rms48).log10()).abs();
        assert!(
            rms_diff_441_db < 0.75,
            "44.1 kHz resampled 48 kHz model RMS mismatch: {:.3} dB",
            rms_diff_441_db
        );
    }
}
