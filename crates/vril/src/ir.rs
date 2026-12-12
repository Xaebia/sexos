//! Zero-dependency Radix-2 FFT, zero-latency Uniform Partitioned Overlap-Add (UPOLS)
//! stereo/mono IR convolver, `.wav` parser, and procedural studio cabinet IR synthesizer.

use core::f32::consts::PI;

use crate::dsp::{flush_denormal, Biquad, BiquadKind, DelayLine, Smoother};
use crate::effect::{ControlGroup, ControlSpec, VoltEffect};

pub const PARTITION_SIZE: usize = 128;
pub const FFT_SIZE: usize = PARTITION_SIZE * 2;
const MAX_IR_SAMPLES: usize = 16_384;
const NUM_BUILTIN_CABS: usize = 5;

/// Single-precision complex number for Radix-2 FFT.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Complex {
    pub re: f32,
    pub im: f32,
}

impl Complex {
    #[inline(always)]
    pub const fn new(re: f32, im: f32) -> Self {
        Self { re, im }
    }

    #[inline(always)]
    pub fn mul(self, rhs: Self) -> Self {
        Self {
            re: self.re * rhs.re - self.im * rhs.im,
            im: self.re * rhs.im + self.im * rhs.re,
        }
    }

    #[inline(always)]
    pub fn add(self, rhs: Self) -> Self {
        Self {
            re: self.re + rhs.re,
            im: self.im + rhs.im,
        }
    }

    #[inline(always)]
    pub fn sub(self, rhs: Self) -> Self {
        Self {
            re: self.re - rhs.re,
            im: self.im - rhs.im,
        }
    }
}

/// Zero-dependency in-place Radix-2 Cooley-Tukey complex FFT.
///
/// `buf.len()` must be a power of two. When `inverse` is `true`, scales by `1 / N`.
pub fn fft_inplace(buf: &mut [Complex], inverse: bool) {
    let n = buf.len();
    debug_assert!(n.is_power_of_two(), "FFT length must be a power of two");
    if n <= 1 {
        return;
    }

    // Bit-reversal permutation
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            buf.swap(i, j);
        }
    }

    // Cooley-Tukey butterfly stages
    let sign = if inverse { 1.0_f32 } else { -1.0_f32 };
    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let angle = sign * 2.0 * PI / (len as f32);
        let wlen = Complex::new(angle.cos(), angle.sin());

        let mut i = 0usize;
        while i < n {
            let mut w = Complex::new(1.0, 0.0);
            for k in 0..half {
                let u = buf[i + k];
                let v = buf[i + k + half].mul(w);
                buf[i + k] = u.add(v);
                buf[i + k + half] = u.sub(v);
                w = w.mul(wlen);
            }
            i += len;
        }
        len <<= 1;
    }

    if inverse {
        let inv_n = 1.0 / (n as f32);
        for c in buf.iter_mut() {
            c.re *= inv_n;
            c.im *= inv_n;
        }
    }
}

/// Metadata for a built-in or loaded WAV cabinet impulse response.
#[derive(Debug, Clone)]
pub struct IrInfo {
    pub name: String,
    pub sample_rate: u32,
    pub channels: u16,
    pub length_samples: usize,
    pub bit_depth: u16,
}

/// Parsed WAV audio data (mono or stereo, normalized to `[-1.0, 1.0]`).
#[derive(Debug, Clone)]
pub struct ParsedWav {
    pub info: IrInfo,
    pub left: Vec<f32>,
    pub right: Vec<f32>,
}

/// Zero-dependency `.wav` parser supporting PCM 16/24/32-bit and IEEE 32-bit float (mono/stereo).
pub fn parse_wav_bytes(bytes: &[u8]) -> Result<ParsedWav, String> {
    if bytes.len() < 44 {
        return Err("WAV file too short".to_string());
    }
    if &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("Not a valid RIFF/WAVE file".to_string());
    }

    let mut pos = 12usize;
    let mut audio_format: u16 = 0;
    let mut channels: u16 = 0;
    let mut sample_rate: u32 = 0;
    let mut bits_per_sample: u16 = 0;
    let mut found_fmt = false;
    let mut data_slice: Option<&[u8]> = None;

    while pos + 8 <= bytes.len() {
        let chunk_id = &bytes[pos..pos + 4];
        let chunk_size = u32::from_le_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]) as usize;
        pos += 8;

        let end = (pos + chunk_size).min(bytes.len());
        if chunk_id == b"fmt " {
            if chunk_size < 16 || pos + 16 > bytes.len() {
                return Err("Truncated WAV fmt chunk".to_string());
            }
            audio_format = u16::from_le_bytes([bytes[pos], bytes[pos + 1]]);
            channels = u16::from_le_bytes([bytes[pos + 2], bytes[pos + 3]]);
            sample_rate = u32::from_le_bytes([
                bytes[pos + 4],
                bytes[pos + 5],
                bytes[pos + 6],
                bytes[pos + 7],
            ]);
            bits_per_sample = u16::from_le_bytes([bytes[pos + 14], bytes[pos + 15]]);

            // WAVE_FORMAT_EXTENSIBLE (0xFFFE): read SubFormat first two bytes
            if audio_format == 0xFFFE && chunk_size >= 40 && pos + 26 <= bytes.len() {
                audio_format = u16::from_le_bytes([bytes[pos + 24], bytes[pos + 25]]);
            }
            found_fmt = true;
        } else if chunk_id == b"data" {
            data_slice = Some(&bytes[pos..end]);
        }

        // Chunks are word-aligned (padded to even byte boundary)
        pos = end + (chunk_size & 1);
    }

    if !found_fmt {
        return Err("Missing WAV 'fmt ' chunk".to_string());
    }
    let data = data_slice.ok_or_else(|| "Missing WAV 'data' chunk".to_string())?;
    if channels != 1 && channels != 2 {
        return Err(format!("Unsupported WAV channel count: {}", channels));
    }
    if sample_rate == 0 {
        return Err("Invalid WAV sample rate 0".to_string());
    }

    let bytes_per_sample = (bits_per_sample / 8) as usize;
    if bytes_per_sample == 0 {
        return Err("Invalid WAV bit depth".to_string());
    }
    let frame_bytes = bytes_per_sample * (channels as usize);
    let num_frames = data.len() / frame_bytes;
    if num_frames == 0 {
        return Err("WAV data chunk contains 0 samples".to_string());
    }

    let mut left = Vec::with_capacity(num_frames);
    let mut right = Vec::with_capacity(num_frames);

    for f in 0..num_frames {
        let frame_off = f * frame_bytes;
        let sl = decode_sample(audio_format, bits_per_sample, &data[frame_off..frame_off + bytes_per_sample])?;
        let sr_sample = if channels == 2 {
            let r_off = frame_off + bytes_per_sample;
            decode_sample(audio_format, bits_per_sample, &data[r_off..r_off + bytes_per_sample])?
        } else {
            sl
        };
        left.push(sl);
        right.push(sr_sample);
    }

    Ok(ParsedWav {
        info: IrInfo {
            name: "Custom Loaded WAV".to_string(),
            sample_rate,
            channels,
            length_samples: num_frames,
            bit_depth: bits_per_sample,
        },
        left,
        right,
    })
}

fn decode_sample(audio_format: u16, bits: u16, raw: &[u8]) -> Result<f32, String> {
    match (audio_format, bits) {
        (1, 16) => {
            let v = i16::from_le_bytes([raw[0], raw[1]]);
            Ok((v as f32) / 32768.0)
        }
        (1, 24) => {
            let sign_ext = if (raw[2] & 0x80) != 0 { 0xFF } else { 0x00 };
            let v = i32::from_le_bytes([raw[0], raw[1], raw[2], sign_ext]);
            Ok((v as f32) / 8_388_608.0)
        }
        (1, 32) => {
            let v = i32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
            Ok((v as f32) / 2_147_483_648.0)
        }
        (3, 32) => {
            let v = f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
            Ok(if v.is_finite() { v } else { 0.0 })
        }
        _ => Err(format!(
            "Unsupported WAV format={} bits={}",
            audio_format, bits
        )),
    }
}

/// Zero-latency mono Uniform Partitioned Overlap-Add (UPOLS) convolver.
///
/// Partition 0 (`0..128`) runs via direct time-domain FIR for true 0-sample latency
/// at any host buffer size; partitions `1..P-1` run via 256-point Radix-2 FFT FDL.
/// Performs zero heap allocations during `process_sample()` / `process_block()`.
#[derive(Debug, Clone)]
pub struct PartitionedConvolver {
    h0: [f32; PARTITION_SIZE],
    direct_ring: [f32; PARTITION_SIZE],
    direct_pos: usize,

    ir_parts: Vec<[Complex; FFT_SIZE]>,
    fdl: Vec<[Complex; FFT_SIZE]>,
    fdl_head: usize,

    in_block: [f32; PARTITION_SIZE],
    block_pos: usize,
    tail_out: [f32; PARTITION_SIZE],
    overlap: [f32; PARTITION_SIZE],

    fft_scratch: [Complex; FFT_SIZE],
    acc_scratch: [Complex; FFT_SIZE],
}

impl Default for PartitionedConvolver {
    fn default() -> Self {
        Self::new()
    }
}

impl PartitionedConvolver {
    pub fn new() -> Self {
        let mut c = Self {
            h0: [0.0; PARTITION_SIZE],
            direct_ring: [0.0; PARTITION_SIZE],
            direct_pos: 0,
            ir_parts: Vec::new(),
            fdl: Vec::new(),
            fdl_head: 0,
            in_block: [0.0; PARTITION_SIZE],
            block_pos: 0,
            tail_out: [0.0; PARTITION_SIZE],
            overlap: [0.0; PARTITION_SIZE],
            fft_scratch: [Complex::default(); FFT_SIZE],
            acc_scratch: [Complex::default(); FFT_SIZE],
        };
        c.h0[0] = 1.0;
        c
    }

    /// Load a new mono impulse response (rebuilds frequency-domain partitions).
    pub fn load_ir(&mut self, ir: &[f32]) {
        let len = ir.len().min(MAX_IR_SAMPLES);
        self.h0.fill(0.0);
        if len == 0 {
            self.h0[0] = 1.0;
            self.ir_parts.clear();
            self.fdl.clear();
            self.reset();
            return;
        }

        let head_len = len.min(PARTITION_SIZE);
        self.h0[..head_len].copy_from_slice(&ir[..head_len]);

        let total_parts = (len + PARTITION_SIZE - 1) / PARTITION_SIZE;
        let tail_parts = total_parts.saturating_sub(1);
        self.ir_parts.clear();
        self.ir_parts.reserve(tail_parts);

        for p in 1..total_parts {
            let start = p * PARTITION_SIZE;
            let end = (start + PARTITION_SIZE).min(len);
            let mut spec = [Complex::default(); FFT_SIZE];
            for (i, &s) in ir[start..end].iter().enumerate() {
                spec[i] = Complex::new(s, 0.0);
            }
            fft_inplace(&mut spec, false);
            self.ir_parts.push(spec);
        }

        self.fdl.clear();
        self.fdl.resize(tail_parts, [Complex::default(); FFT_SIZE]);
        self.reset();
    }

    pub fn reset(&mut self) {
        self.direct_ring.fill(0.0);
        self.direct_pos = 0;
        for slot in &mut self.fdl {
            slot.fill(Complex::default());
        }
        self.fdl_head = 0;
        self.in_block.fill(0.0);
        self.block_pos = 0;
        self.tail_out.fill(0.0);
        self.overlap.fill(0.0);
    }

    #[inline]
    pub fn process_sample(&mut self, x: f32) -> f32 {
        // 1. Direct time-domain convolution for partition 0 (zero latency)
        const MASK: usize = PARTITION_SIZE - 1;
        let wp = self.direct_pos;
        self.direct_ring[wp] = x;

        let mut y0 = 0.0f32;
        for k in 0..PARTITION_SIZE {
            y0 += self.h0[k] * self.direct_ring[wp.wrapping_sub(k) & MASK];
        }
        self.direct_pos = (wp + 1) & MASK;

        // 2. Add precomputed tail from UPOLS frequency delay line
        let bp = self.block_pos;
        let y = y0 + self.tail_out[bp];
        self.in_block[bp] = x;
        self.block_pos = bp + 1;

        if self.block_pos == PARTITION_SIZE {
            self.block_pos = 0;
            self.process_tail_block();
        }

        flush_denormal(y)
    }

    pub fn process_block(&mut self, buf: &mut [f32]) {
        for s in buf.iter_mut() {
            *s = self.process_sample(*s);
        }
    }

    fn process_tail_block(&mut self) {
        let num_parts = self.ir_parts.len();
        if num_parts == 0 {
            self.tail_out.fill(0.0);
            return;
        }

        // FFT of the just-completed 128-sample input block (zero-padded to 256)
        for i in 0..PARTITION_SIZE {
            self.fft_scratch[i] = Complex::new(self.in_block[i], 0.0);
        }
        for i in PARTITION_SIZE..FFT_SIZE {
            self.fft_scratch[i] = Complex::default();
        }
        fft_inplace(&mut self.fft_scratch, false);

        // Push into FDL
        let head = self.fdl_head;
        self.fdl[head] = self.fft_scratch;

        // Multiply-accumulate across all tail partitions
        self.acc_scratch.fill(Complex::default());
        for p in 0..num_parts {
            let fdl_idx = (head + num_parts - p) % num_parts;
            let x_spec = &self.fdl[fdl_idx];
            let h_spec = &self.ir_parts[p];
            for k in 0..FFT_SIZE {
                let prod = x_spec[k].mul(h_spec[k]);
                self.acc_scratch[k].re += prod.re;
                self.acc_scratch[k].im += prod.im;
            }
        }

        fft_inplace(&mut self.acc_scratch, true);

        for i in 0..PARTITION_SIZE {
            self.tail_out[i] = self.acc_scratch[i].re + self.overlap[i];
            self.overlap[i] = self.acc_scratch[PARTITION_SIZE + i].re;
        }

        self.fdl_head = (head + 1) % num_parts;
    }
}

/// Zero-latency 4-channel True-Stereo (`L->L`, `L->R`, `R->L`, `R->R`) UPOLS convolver
/// for concert-hall early-field IRs and directional instrument body IRs.
#[derive(Debug, Clone)]
pub struct TrueStereoConvolver {
    ll: PartitionedConvolver,
    lr: PartitionedConvolver,
    rl: PartitionedConvolver,
    rr: PartitionedConvolver,
}

impl Default for TrueStereoConvolver {
    fn default() -> Self {
        Self::new()
    }
}

impl TrueStereoConvolver {
    pub fn new() -> Self {
        let mut lr = PartitionedConvolver::new();
        let mut rl = PartitionedConvolver::new();
        lr.load_ir(&[0.0]);
        rl.load_ir(&[0.0]);
        Self {
            ll: PartitionedConvolver::new(),
            lr,
            rl,
            rr: PartitionedConvolver::new(),
        }
    }

    pub fn load_quad_ir(&mut self, ll: &[f32], lr: &[f32], rl: &[f32], rr: &[f32]) {
        self.ll.load_ir(ll);
        self.lr.load_ir(lr);
        self.rl.load_ir(rl);
        self.rr.load_ir(rr);
    }

    pub fn reset(&mut self) {
        self.ll.reset();
        self.lr.reset();
        self.rl.reset();
        self.rr.reset();
    }

    #[inline]
    pub fn process_sample(&mut self, in_l: f32, in_r: f32) -> (f32, f32) {
        let out_l = self.ll.process_sample(in_l) + self.rl.process_sample(in_r);
        let out_r = self.lr.process_sample(in_l) + self.rr.process_sample(in_r);
        (flush_denormal(out_l), flush_denormal(out_r))
    }

    pub fn process_stereo_block(&mut self, left: &mut [f32], right: &mut [f32]) {
        let n = left.len().min(right.len());
        for i in 0..n {
            let (ol, or) = self.process_sample(left[i], right[i]);
            left[i] = ol;
            right[i] = or;
        }
    }
}

/// Stereo cabinet slot holding either dual-mono or 4-channel True-Stereo convolvers.
#[derive(Debug, Clone)]
enum CabConvolver {
    DualMono {
        left: PartitionedConvolver,
        right: PartitionedConvolver,
    },
    TrueStereo(Box<TrueStereoConvolver>),
}

impl CabConvolver {
    #[inline]
    fn process_sample(&mut self, in_l: f32, in_r: f32) -> (f32, f32) {
        match self {
            Self::DualMono { left, right } => {
                (left.process_sample(in_l), right.process_sample(in_r))
            }
            Self::TrueStereo(ts) => ts.process_sample(in_l, in_r),
        }
    }

    fn reset(&mut self) {
        match self {
            Self::DualMono { left, right } => {
                left.reset();
                right.reset();
            }
            Self::TrueStereo(ts) => ts.reset(),
        }
    }

    #[inline]
    fn is_true_stereo(&self) -> bool {
        matches!(self, Self::TrueStereo(_))
    }
}

/// Stereo cabinet slot holding pre-partitioned convolvers and metadata.
#[derive(Debug, Clone)]
struct CabSlot {
    conv: CabConvolver,
    info: IrInfo,
}

static CAB_IR_CONTROLS: [ControlSpec; 7] = [
    ControlSpec::new("cab_select", "Cabinet", ControlGroup::Cabinet, 0.4, false, ""),
    ControlSpec::new("mic_pos", "Mic Pos", ControlGroup::Cabinet, 0.45, false, ""),
    ControlSpec::new("low_cut", "Low Cut", ControlGroup::Eq, 0.25, false, "Hz"),
    ControlSpec::new("high_cut", "High Cut", ControlGroup::Eq, 0.75, false, "Hz"),
    ControlSpec::new("room", "Room", ControlGroup::Space, 0.15, false, "%"),
    ControlSpec::new("mix", "Mix", ControlGroup::Global, 1.0, false, "%"),
    ControlSpec::new("bypass", "Bypass", ControlGroup::Global, 0.0, false, ""),
];

/// Zero-latency stereo Cabinet IR Processor implementing [`VoltEffect`].
pub struct CabIrProcessor {
    sr: f32,
    builtins: Vec<CabSlot>,
    custom: Option<CabSlot>,
    secondary: Option<CabSlot>,
    active_slot: usize, // 0..=4 built-in, 5 custom WAV
    ir_blend: f32,      // 0.0 = 100% IR A, 1.0 = 100% IR B (zero CPU for B when 0.0 or unloaded)

    // Controls
    cab_select_norm: f32,
    mic_pos_norm: f32,
    low_cut_norm: f32,
    high_cut_norm: f32,
    room_norm: f32,
    mix_norm: f32,
    bypassed: bool,

    // Filters & room ambience
    hpf_l: Biquad,
    hpf_r: Biquad,
    lpf_l: Biquad,
    lpf_r: Biquad,
    mic_shelf_l: Biquad,
    mic_shelf_r: Biquad,
    room_dly_l: DelayLine,
    room_dly_r: DelayLine,
    room_lp_l: f32,
    room_lp_r: f32,

    room_sm: Smoother,
    mix_sm: Smoother,
}

impl Default for CabIrProcessor {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl CabIrProcessor {
    pub fn new(sr: f32) -> Self {
        let sr = sr.max(8000.0);
        let builtins = build_builtin_cabs(sr);
        let mut proc = Self {
            sr,
            builtins,
            custom: None,
            secondary: None,
            active_slot: 2, // Default to 4x12 V30 Modern
            ir_blend: 0.0,
            cab_select_norm: 0.4,
            mic_pos_norm: 0.45,
            low_cut_norm: 0.25,
            high_cut_norm: 0.75,
            room_norm: 0.15,
            mix_norm: 1.0,
            bypassed: false,
            hpf_l: Biquad::bypass(),
            hpf_r: Biquad::bypass(),
            lpf_l: Biquad::bypass(),
            lpf_r: Biquad::bypass(),
            mic_shelf_l: Biquad::bypass(),
            mic_shelf_r: Biquad::bypass(),
            room_dly_l: DelayLine::new((sr * 0.05) as usize),
            room_dly_r: DelayLine::new((sr * 0.05) as usize),
            room_lp_l: 0.0,
            room_lp_r: 0.0,
            room_sm: Smoother::new(0.15, 10.0, sr),
            mix_sm: Smoother::new(1.0, 10.0, sr),
        };
        proc.update_filters();
        proc
    }

    /// Parse and load a `.wav` impulse response into slot 5 and activate it.
    pub fn load_wav_bytes(&mut self, bytes: &[u8]) -> Result<IrInfo, String> {
        let parsed = parse_wav_bytes(bytes)?;
        let left = resample_linear(&parsed.left, parsed.info.sample_rate as f32, self.sr);
        let right = resample_linear(&parsed.right, parsed.info.sample_rate as f32, self.sr);

        let mut conv_l = PartitionedConvolver::new();
        let mut conv_r = PartitionedConvolver::new();
        conv_l.load_ir(&left);
        conv_r.load_ir(&right);

        let info = parsed.info;
        self.custom = Some(CabSlot {
            conv: CabConvolver::DualMono {
                left: conv_l,
                right: conv_r,
            },
            info: info.clone(),
        });
        self.active_slot = NUM_BUILTIN_CABS;
        self.cab_select_norm = 1.0;
        Ok(info)
    }

    /// Load a 4-channel True-Stereo (`L->L`, `L->R`, `R->L`, `R->R`) impulse response
    /// into slot 5 and activate it. Performs resampling on load; `process()` remains
    /// strictly zero-allocation.
    pub fn load_true_stereo_ir(
        &mut self,
        ll: &[f32],
        lr: &[f32],
        rl: &[f32],
        rr: &[f32],
        src_sr: f32,
    ) -> IrInfo {
        let src_sr = src_sr.max(8000.0);
        let ll_rs = resample_linear(ll, src_sr, self.sr);
        let lr_rs = resample_linear(lr, src_sr, self.sr);
        let rl_rs = resample_linear(rl, src_sr, self.sr);
        let rr_rs = resample_linear(rr, src_sr, self.sr);

        let max_len = ll_rs
            .len()
            .max(lr_rs.len())
            .max(rl_rs.len())
            .max(rr_rs.len());

        let mut ts = Box::new(TrueStereoConvolver::new());
        ts.load_quad_ir(&ll_rs, &lr_rs, &rl_rs, &rr_rs);

        let info = IrInfo {
            name: "Custom True-Stereo IR".to_string(),
            sample_rate: self.sr as u32,
            channels: 4,
            length_samples: max_len,
            bit_depth: 32,
        };
        self.custom = Some(CabSlot {
            conv: CabConvolver::TrueStereo(ts),
            info: info.clone(),
        });
        self.active_slot = NUM_BUILTIN_CABS;
        self.cab_select_norm = 1.0;
        info
    }

    /// Load a secondary stereo/dual-mono cabinet IR (Slot B) for phase-aligned dual-IR
    /// mic blending. Performs resampling on load; `process()` remains strictly zero-allocation
    /// and costs 0 CPU when unloaded or when `ir_blend == 0.0`.
    pub fn load_secondary_ir(&mut self, ir_l: &[f32], ir_r: &[f32], src_sr: f32) -> IrInfo {
        let src_sr = src_sr.max(8000.0);
        let left = resample_linear(ir_l, src_sr, self.sr);
        let right = resample_linear(ir_r, src_sr, self.sr);
        let max_len = left.len().max(right.len());

        let mut conv_l = PartitionedConvolver::new();
        let mut conv_r = PartitionedConvolver::new();
        conv_l.load_ir(&left);
        conv_r.load_ir(&right);

        let info = IrInfo {
            name: "Secondary Cab IR (B)".to_string(),
            sample_rate: self.sr as u32,
            channels: 2,
            length_samples: max_len,
            bit_depth: 32,
        };
        self.secondary = Some(CabSlot {
            conv: CabConvolver::DualMono {
                left: conv_l,
                right: conv_r,
            },
            info: info.clone(),
        });
        info
    }

    /// Unload the secondary cabinet IR (Slot B).
    pub fn clear_secondary_ir(&mut self) {
        self.secondary = None;
    }

    /// Set dual-IR blend (`0.0` = 100% IR A, `1.0` = 100% IR B, `0.5` = 50/50 phase-aligned blend).
    #[inline]
    pub fn set_ir_blend(&mut self, blend: f32) {
        self.ir_blend = blend.clamp(0.0, 1.0);
    }

    /// Current dual-IR blend factor (`0.0..=1.0`).
    #[inline]
    pub fn ir_blend(&self) -> f32 {
        self.ir_blend
    }

    /// Metadata for the secondary cabinet IR slot, if loaded.
    pub fn secondary_ir_info(&self) -> Option<&IrInfo> {
        self.secondary.as_ref().map(|s| &s.info)
    }

    /// Returns `true` if the currently active cabinet slot uses 4-channel True-Stereo convolution.
    #[inline]
    pub fn is_true_stereo_active(&self) -> bool {
        if self.active_slot >= NUM_BUILTIN_CABS {
            if let Some(c) = &self.custom {
                return c.conv.is_true_stereo();
            }
        }
        self.builtins[self.active_slot.min(NUM_BUILTIN_CABS - 1)]
            .conv
            .is_true_stereo()
    }

    /// Metadata for the active cabinet IR slot.
    pub fn ir_info(&self) -> &IrInfo {
        if self.active_slot >= NUM_BUILTIN_CABS {
            if let Some(c) = &self.custom {
                return &c.info;
            }
        }
        &self.builtins[self.active_slot.min(NUM_BUILTIN_CABS - 1)].info
    }

    fn update_filters(&mut self) {
        // Low-cut: 20 Hz .. 240 Hz (exponential)
        let low_hz = 20.0 * (12.0_f32).powf(self.low_cut_norm);
        // High-cut: 2200 Hz .. 18000 Hz (exponential)
        let high_hz = 2200.0 * (18000.0_f32 / 2200.0).powf(self.high_cut_norm);
        // Mic position: 0.0 = cone center (bright +4.5 dB), 1.0 = cone edge (warm -5.5 dB)
        let mic_db = 4.5 - self.mic_pos_norm * 10.0;

        self.hpf_l
            .set_params(BiquadKind::HighPass, low_hz, 0.707, 0.0, self.sr);
        self.hpf_r
            .set_params(BiquadKind::HighPass, low_hz, 0.707, 0.0, self.sr);
        self.lpf_l
            .set_params(BiquadKind::LowPass, high_hz, 0.707, 0.0, self.sr);
        self.lpf_r
            .set_params(BiquadKind::LowPass, high_hz, 0.707, 0.0, self.sr);
        self.mic_shelf_l
            .set_params(BiquadKind::HighShelf, 2600.0, 0.707, mic_db, self.sr);
        self.mic_shelf_r
            .set_params(BiquadKind::HighShelf, 2600.0, 0.707, mic_db, self.sr);
    }
}

impl VoltEffect for CabIrProcessor {
    fn id(&self) -> &'static str {
        "cab_ir"
    }

    fn name(&self) -> &'static str {
        "VOLT Studio Cab IR"
    }

    fn family(&self) -> &'static str {
        "Cabinet"
    }

    fn controls(&self) -> &'static [ControlSpec] {
        &CAB_IR_CONTROLS
    }

    fn set_control(&mut self, id: &str, norm: f32) -> bool {
        let v = norm.clamp(0.0, 1.0);
        match id {
            "cab_select" => {
                self.cab_select_norm = v;
                let max_idx = if self.custom.is_some() {
                    NUM_BUILTIN_CABS
                } else {
                    NUM_BUILTIN_CABS - 1
                };
                self.active_slot = ((v * (NUM_BUILTIN_CABS as f32)).round() as usize).min(max_idx);
                true
            }
            "mic_pos" => {
                self.mic_pos_norm = v;
                self.update_filters();
                true
            }
            "low_cut" => {
                self.low_cut_norm = v;
                self.update_filters();
                true
            }
            "high_cut" => {
                self.high_cut_norm = v;
                self.update_filters();
                true
            }
            "room" => {
                self.room_norm = v;
                self.room_sm.set_target(v);
                true
            }
            "mix" => {
                self.mix_norm = v;
                self.mix_sm.set_target(v);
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
            "cab_select" => Some(self.cab_select_norm),
            "mic_pos" => Some(self.mic_pos_norm),
            "low_cut" => Some(self.low_cut_norm),
            "high_cut" => Some(self.high_cut_norm),
            "room" => Some(self.room_norm),
            "mix" => Some(self.mix_norm),
            "bypass" => Some(if self.bypassed { 1.0 } else { 0.0 }),
            _ => None,
        }
    }

    fn set_sample_rate(&mut self, sr: f32) {
        self.sr = sr.max(8000.0);
        self.builtins = build_builtin_cabs(self.sr);
        self.room_dly_l = DelayLine::new((self.sr * 0.05) as usize);
        self.room_dly_r = DelayLine::new((self.sr * 0.05) as usize);
        self.room_sm.set_time(10.0, self.sr);
        self.mix_sm.set_time(10.0, self.sr);
        self.update_filters();
    }

    fn reset(&mut self) {
        for slot in &mut self.builtins {
            slot.conv.reset();
        }
        if let Some(c) = &mut self.custom {
            c.conv.reset();
        }
        if let Some(s) = &mut self.secondary {
            s.conv.reset();
        }
        self.hpf_l.reset();
        self.hpf_r.reset();
        self.lpf_l.reset();
        self.lpf_r.reset();
        self.mic_shelf_l.reset();
        self.mic_shelf_r.reset();
        self.room_dly_l.reset();
        self.room_dly_r.reset();
        self.room_lp_l = 0.0;
        self.room_lp_r = 0.0;
    }

    fn process(&mut self, left: &mut [f32], right: &mut [f32]) {
        if self.bypassed {
            return;
        }
        let n = left.len().min(right.len());
        let tap1_l = self.sr * 0.0083;
        let tap2_l = self.sr * 0.0179;
        let tap1_r = self.sr * 0.0111;
        let tap2_r = self.sr * 0.0227;

        let blend = self.ir_blend;
        let use_b = self.secondary.is_some() && blend > 0.0;
        let use_a = !use_b || blend < 1.0;
        let inv_blend = 1.0 - blend;

        for i in 0..n {
            let dry_l = left[i];
            let dry_r = right[i];

            let (mut wet_l, mut wet_r) = if use_a && use_b {
                let slot_a = if self.active_slot >= NUM_BUILTIN_CABS && self.custom.is_some() {
                    self.custom.as_mut().unwrap()
                } else {
                    let idx = self.active_slot.min(NUM_BUILTIN_CABS - 1);
                    &mut self.builtins[idx]
                };
                let (al, ar) = slot_a.conv.process_sample(dry_l, dry_r);
                let (bl, br) = self
                    .secondary
                    .as_mut()
                    .unwrap()
                    .conv
                    .process_sample(dry_l, dry_r);
                (al * inv_blend + bl * blend, ar * inv_blend + br * blend)
            } else if use_b {
                self.secondary
                    .as_mut()
                    .unwrap()
                    .conv
                    .process_sample(dry_l, dry_r)
            } else {
                let slot_a = if self.active_slot >= NUM_BUILTIN_CABS && self.custom.is_some() {
                    self.custom.as_mut().unwrap()
                } else {
                    let idx = self.active_slot.min(NUM_BUILTIN_CABS - 1);
                    &mut self.builtins[idx]
                };
                slot_a.conv.process_sample(dry_l, dry_r)
            };

            wet_l = self.lpf_l.tick(self.hpf_l.tick(self.mic_shelf_l.tick(wet_l)));
            wet_r = self.lpf_r.tick(self.hpf_r.tick(self.mic_shelf_r.tick(wet_r)));

            let room = self.room_sm.next();
            if room > 1e-4 {
                self.room_dly_l.push(wet_l);
                self.room_dly_r.push(wet_r);
                let er_l = 0.55 * self.room_dly_l.read_cubic(tap1_l)
                    + 0.35 * self.room_dly_r.read_cubic(tap2_l);
                let er_r = 0.55 * self.room_dly_r.read_cubic(tap1_r)
                    + 0.35 * self.room_dly_l.read_cubic(tap2_r);
                self.room_lp_l = flush_denormal(self.room_lp_l + 0.35 * (er_l - self.room_lp_l));
                self.room_lp_r = flush_denormal(self.room_lp_r + 0.35 * (er_r - self.room_lp_r));
                wet_l += self.room_lp_l * room * 0.45;
                wet_r += self.room_lp_r * room * 0.45;
            }

            let mix = self.mix_sm.next();
            left[i] = flush_denormal(dry_l * (1.0 - mix) + wet_l * mix);
            right[i] = flush_denormal(dry_r * (1.0 - mix) + wet_r * mix);
        }
    }

    fn latency_samples(&self) -> usize {
        0
    }

    fn bypassed(&self) -> bool {
        self.bypassed
    }

    fn set_bypassed(&mut self, bypassed: bool) {
        self.bypassed = bypassed;
    }
}

/// Specification for synthesizing a studio cabinet IR via speaker + box acoustics.
struct CabRecipe {
    name: &'static str,
    low_res_hz: f32,
    low_res_db: f32,
    mid_dip_hz: f32,
    mid_dip_db: f32,
    cone_peak_hz: f32,
    cone_peak_db: f32,
    rolloff_hz: f32,
    hpf_hz: f32,
    box_modes: [(f32, f32, f32); 3], // (freq_hz, decay_ms, amp)
}

fn build_builtin_cabs(sr: f32) -> Vec<CabSlot> {
    const RECIPES: [CabRecipe; NUM_BUILTIN_CABS] = [
        CabRecipe {
            name: "1x12 Tweed",
            low_res_hz: 115.0,
            low_res_db: 4.5,
            mid_dip_hz: 620.0,
            mid_dip_db: -2.0,
            cone_peak_hz: 2400.0,
            cone_peak_db: 5.0,
            rolloff_hz: 4600.0,
            hpf_hz: 75.0,
            box_modes: [(195.0, 9.0, 0.14), (440.0, 6.0, 0.09), (1280.0, 3.5, 0.06)],
        },
        CabRecipe {
            name: "2x12 British Blue",
            low_res_hz: 105.0,
            low_res_db: 3.8,
            mid_dip_hz: 520.0,
            mid_dip_db: -2.5,
            cone_peak_hz: 2900.0,
            cone_peak_db: 6.0,
            rolloff_hz: 5200.0,
            hpf_hz: 70.0,
            box_modes: [(168.0, 11.0, 0.12), (390.0, 7.0, 0.08), (1550.0, 4.0, 0.07)],
        },
        CabRecipe {
            name: "4x12 V30 Modern",
            low_res_hz: 98.0,
            low_res_db: 5.5,
            mid_dip_hz: 420.0,
            mid_dip_db: -4.2,
            cone_peak_hz: 2650.0,
            cone_peak_db: 6.5,
            rolloff_hz: 4900.0,
            hpf_hz: 68.0,
            box_modes: [(132.0, 12.0, 0.15), (310.0, 7.5, 0.09), (1850.0, 3.2, 0.08)],
        },
        CabRecipe {
            name: "4x10 Bass",
            low_res_hz: 68.0,
            low_res_db: 5.0,
            mid_dip_hz: 580.0,
            mid_dip_db: -2.5,
            cone_peak_hz: 1650.0,
            cone_peak_db: 3.5,
            rolloff_hz: 4200.0,
            hpf_hz: 38.0,
            box_modes: [(92.0, 14.0, 0.16), (240.0, 9.0, 0.10), (920.0, 4.5, 0.06)],
        },
        CabRecipe {
            name: "8x10 Classic Bass",
            low_res_hz: 58.0,
            low_res_db: 6.2,
            mid_dip_hz: 360.0,
            mid_dip_db: -3.2,
            cone_peak_hz: 1150.0,
            cone_peak_db: 4.0,
            rolloff_hz: 3300.0,
            hpf_hz: 32.0,
            box_modes: [(74.0, 16.0, 0.18), (185.0, 10.5, 0.11), (680.0, 5.0, 0.07)],
        },
    ];

    RECIPES
        .iter()
        .map(|r| {
            let (ir_l, ir_r) = synthesize_cab_ir(r, sr);
            let mut conv_l = PartitionedConvolver::new();
            let mut conv_r = PartitionedConvolver::new();
            conv_l.load_ir(&ir_l);
            conv_r.load_ir(&ir_r);
            CabSlot {
                conv: CabConvolver::DualMono {
                    left: conv_l,
                    right: conv_r,
                },
                info: IrInfo {
                    name: r.name.to_string(),
                    sample_rate: sr as u32,
                    channels: 2,
                    length_samples: ir_l.len(),
                    bit_depth: 32,
                },
            }
        })
        .collect()
}

/// Synthesize a realistic 512-sample stereo studio cabinet IR (speaker voicing + box modes + mic proximity).
fn synthesize_cab_ir(r: &CabRecipe, sr: f32) -> (Vec<f32>, Vec<f32>) {
    let len = 512usize;
    let mut hpf = Biquad::bypass();
    let mut low_res = Biquad::bypass();
    let mut mid_dip = Biquad::bypass();
    let mut cone_peak = Biquad::bypass();
    let mut lpf1 = Biquad::bypass();
    let mut lpf2 = Biquad::bypass();

    hpf.set_params(BiquadKind::HighPass, r.hpf_hz, 0.85, 0.0, sr);
    low_res.set_params(BiquadKind::Peak, r.low_res_hz, 1.8, r.low_res_db, sr);
    mid_dip.set_params(BiquadKind::Peak, r.mid_dip_hz, 1.3, r.mid_dip_db, sr);
    cone_peak.set_params(BiquadKind::Peak, r.cone_peak_hz, 1.9, r.cone_peak_db, sr);
    lpf1.set_params(BiquadKind::LowPass, r.rolloff_hz, 0.8, 0.0, sr);
    lpf2.set_params(BiquadKind::LowPass, r.rolloff_hz * 1.18, 0.707, 0.0, sr);

    let mut ir_l = vec![0.0f32; len];
    let mut ir_r = vec![0.0f32; len];

    for n in 0..len {
        let x = if n == 0 { 1.0 } else { 0.0 };
        let mut y = hpf.tick(x);
        y = low_res.tick(y);
        y = mid_dip.tick(y);
        y = cone_peak.tick(y);
        y = lpf1.tick(y);
        y = lpf2.tick(y);

        // Cabinet internal box modes (damped sinusoids) with subtle stereo mic offset
        let t_sec = (n as f32) / sr;
        let mut mode_l = 0.0f32;
        let mut mode_r = 0.0f32;
        for (m_idx, &(freq, decay_ms, amp)) in r.box_modes.iter().enumerate() {
            let env = (-t_sec / (decay_ms * 0.001)).exp();
            let ph_l = 2.0 * PI * freq * t_sec;
            let ph_r = 2.0 * PI * (freq * 1.012) * t_sec + (m_idx as f32) * 0.35;
            mode_l += amp * env * ph_l.sin();
            mode_r += amp * env * ph_r.sin();
        }

        // Smooth fade-out on final 32 samples to guarantee zero truncation click
        let win = if n >= len - 32 {
            let u = (len - 1 - n) as f32 / 32.0;
            0.5 - 0.5 * (PI * u).cos()
        } else {
            1.0
        };

        // Box modes add a few dB of woody low-mid resonance. (At the old 0.22 weight the
        // modes rang ~+19 dB above the speaker response and made every cab boomy.)
        ir_l[n] = (y + mode_l * 0.035) * win;
        ir_r[n] = (y + mode_r * 0.035) * win;
    }

    // Loudness-normalize on a log-frequency (pink) weighting across the musical band, so
    // switching cabinets keeps level and the cab never adds 7-11 dB of hidden gain.
    // (Plain energy normalization boosted band-limited IRs far above unity.)
    let mut acc = 0.0f32;
    let mut count = 0.0f32;
    let mut f = 80.0f32;
    while f <= 5000.0 {
        let w = 2.0 * PI * f / sr;
        let (mut re, mut im) = (0.0f32, 0.0f32);
        for (k, &h) in ir_l.iter().enumerate() {
            let ph = w * k as f32;
            re += h * ph.cos();
            im -= h * ph.sin();
        }
        acc += re * re + im * im;
        count += 1.0;
        f *= 1.06;
    }
    let mean_pow = (acc / count.max(1.0)).max(1e-12);
    let norm = 1.0 / mean_pow.sqrt();
    for i in 0..len {
        ir_l[i] *= norm;
        ir_r[i] *= norm;
    }

    (ir_l, ir_r)
}

fn resample_linear(input: &[f32], src_sr: f32, dst_sr: f32) -> Vec<f32> {
    if input.is_empty() || (src_sr - dst_sr).abs() < 1.0 {
        return input.to_vec();
    }
    let ratio = src_sr / dst_sr;
    let out_len = (((input.len() as f32) / ratio).round() as usize)
        .max(1)
        .min(MAX_IR_SAMPLES);
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = (i as f32) * ratio;
        let idx = pos as usize;
        let frac = pos - (idx as f32);
        let s0 = input[idx.min(input.len() - 1)];
        let s1 = input[(idx + 1).min(input.len() - 1)];
        out.push(s0 + (s1 - s0) * frac);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fft_roundtrip_exact() {
        let mut buf = [Complex::default(); 256];
        for i in 0..256 {
            buf[i] = Complex::new((i as f32 * 0.17).sin(), (i as f32 * 0.09).cos());
        }
        let orig = buf;
        fft_inplace(&mut buf, false);
        fft_inplace(&mut buf, true);
        for i in 0..256 {
            assert!((buf[i].re - orig[i].re).abs() < 1e-4);
            assert!((buf[i].im - orig[i].im).abs() < 1e-4);
        }
    }

    #[test]
    fn upols_convolver_matches_direct_time_domain_convolution_zero_latency() {
        // 420-sample IR spans 4 partitions (128 direct + 3 FFT tail partitions)
        let ir: Vec<f32> = (0..420)
            .map(|i| ((-0.012 * i as f32).exp()) * (i as f32 * 0.23).cos())
            .collect();
        let input: Vec<f32> = (0..700)
            .map(|i| (i as f32 * 0.11).sin() * 0.6 + if i == 0 || i == 127 || i == 255 { 1.0 } else { 0.0 })
            .collect();

        // Direct reference convolution
        let mut expected = vec![0.0f32; input.len()];
        for n in 0..input.len() {
            let mut acc = 0.0f32;
            let k_max = ir.len().min(n + 1);
            for k in 0..k_max {
                acc += ir[k] * input[n - k];
            }
            expected[n] = acc;
        }

        let mut conv = PartitionedConvolver::new();
        conv.load_ir(&ir);
        let mut actual = input.clone();
        // Process in irregular chunks (37, 111, 200, rest) to prove block-size independence
        conv.process_block(&mut actual[..37]);
        conv.process_block(&mut actual[37..148]);
        conv.process_block(&mut actual[148..348]);
        conv.process_block(&mut actual[348..]);

        for n in 0..input.len() {
            let err = (actual[n] - expected[n]).abs();
            assert!(
                err < 1e-3,
                "Sample {} mismatch: actual={} expected={} err={}",
                n,
                actual[n],
                expected[n],
                err
            );
        }
    }

    fn make_wav(audio_format: u16, channels: u16, sr: u32, bits: u16, data: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        let byte_rate = sr * (channels as u32) * (bits as u32 / 8);
        let block_align = channels * (bits / 8);
        let riff_size = 36 + data.len() as u32;

        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&riff_size.to_le_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(b"fmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&audio_format.to_le_bytes());
        out.extend_from_slice(&channels.to_le_bytes());
        out.extend_from_slice(&sr.to_le_bytes());
        out.extend_from_slice(&byte_rate.to_le_bytes());
        out.extend_from_slice(&block_align.to_le_bytes());
        out.extend_from_slice(&bits.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(data);
        out
    }

    #[test]
    fn wav_parser_supports_pcm16_pcm24_pcm32_and_float32() {
        // PCM 16-bit mono
        let mut d16 = Vec::new();
        d16.extend_from_slice(&16384i16.to_le_bytes());
        d16.extend_from_slice(&(-16384i16).to_le_bytes());
        let w16 = parse_wav_bytes(&make_wav(1, 1, 48000, 16, &d16)).unwrap();
        assert_eq!(w16.left.len(), 2);
        assert!((w16.left[0] - 0.5).abs() < 1e-4);
        assert!((w16.left[1] + 0.5).abs() < 1e-4);

        // PCM 24-bit mono (+0.5 = 0x400000)
        let d24 = [0x00u8, 0x00, 0x40, 0x00, 0x00, 0xC0];
        let w24 = parse_wav_bytes(&make_wav(1, 1, 48000, 24, &d24)).unwrap();
        assert!((w24.left[0] - 0.5).abs() < 1e-4);
        assert!((w24.left[1] + 0.5).abs() < 1e-4);

        // PCM 32-bit stereo
        let mut d32 = Vec::new();
        d32.extend_from_slice(&(1_073_741_824i32).to_le_bytes());
        d32.extend_from_slice(&(-1_073_741_824i32).to_le_bytes());
        let w32 = parse_wav_bytes(&make_wav(1, 2, 48000, 32, &d32)).unwrap();
        assert_eq!(w32.info.channels, 2);
        assert!((w32.left[0] - 0.5).abs() < 1e-4);
        assert!((w32.right[0] + 0.5).abs() < 1e-4);

        // IEEE float 32-bit mono
        let mut df32 = Vec::new();
        df32.extend_from_slice(&0.75f32.to_le_bytes());
        df32.extend_from_slice(&(-0.25f32).to_le_bytes());
        let wf32 = parse_wav_bytes(&make_wav(3, 1, 48000, 32, &df32)).unwrap();
        assert!((wf32.left[0] - 0.75).abs() < 1e-6);
        assert!((wf32.left[1] + 0.25).abs() < 1e-6);
    }

    #[test]
    fn cab_ir_processor_builtins_and_custom_wav() {
        let mut cab = CabIrProcessor::new(48_000.0);
        assert_eq!(cab.latency_samples(), 0);

        for slot in 0..NUM_BUILTIN_CABS {
            cab.set_control("cab_select", slot as f32 / NUM_BUILTIN_CABS as f32);
            let mut l = vec![0.0f32; 256];
            let mut r = vec![0.0f32; 256];
            l[0] = 1.0;
            r[0] = 1.0;
            cab.process(&mut l, &mut r);
            assert!(l.iter().all(|v| v.is_finite()));
            let energy: f32 = l.iter().map(|v| v * v).sum();
            assert!(energy > 0.05, "Cab {} produced too little energy", slot);
        }

        // Load a custom 2-sample Dirac impulse WAV
        let mut data = Vec::new();
        data.extend_from_slice(&1.0f32.to_le_bytes());
        data.extend_from_slice(&0.0f32.to_le_bytes());
        let wav = make_wav(3, 1, 48000, 32, &data);
        let info = cab.load_wav_bytes(&wav).unwrap();
        assert_eq!(info.length_samples, 2);
        assert_eq!(cab.ir_info().name, "Custom Loaded WAV");
        assert!(!cab.is_true_stereo_active());
    }

    #[test]
    fn true_stereo_convolver_exact_cross_bleed() {
        // Quad IR spanning both partition 0 (direct FIR) and partition 1 (FFT FDL tail):
        //   LL: tap 0 = 0.8, tap 140 = 0.2
        //   LR (L -> R cross-bleed): tap 3 = 0.5, tap 145 = 0.25
        //   RL (R -> L cross-bleed): tap 5 = 0.4, tap 150 = 0.15
        //   RR: tap 0 = 0.7, tap 142 = 0.1
        let mut ll = vec![0.0_f32; 160];
        let mut lr = vec![0.0_f32; 160];
        let mut rl = vec![0.0_f32; 160];
        let mut rr = vec![0.0_f32; 160];
        ll[0] = 0.8;
        ll[140] = 0.2;
        lr[3] = 0.5;
        lr[145] = 0.25;
        rl[5] = 0.4;
        rl[150] = 0.15;
        rr[0] = 0.7;
        rr[142] = 0.1;

        let mut conv = TrueStereoConvolver::new();
        conv.load_quad_ir(&ll, &lr, &rl, &rr);

        // Feed a mono-left Dirac impulse: L[0] = 1.0, R = 0.0
        let mut l = vec![0.0_f32; 200];
        let mut r = vec![0.0_f32; 200];
        l[0] = 1.0;
        conv.process_stereo_block(&mut l, &mut r);

        for i in 0..160 {
            assert!(
                (l[i] - ll[i]).abs() < 1e-4,
                "Mono-L impulse LL mismatch at {i}: got {}, expected {}",
                l[i],
                ll[i]
            );
            assert!(
                (r[i] - lr[i]).abs() < 1e-4,
                "Mono-L impulse LR cross-bleed mismatch at {i}: got {}, expected {}",
                r[i],
                lr[i]
            );
        }

        // Now reset and feed a mono-right Dirac impulse: L = 0.0, R[0] = 1.0
        conv.reset();
        let mut l2 = vec![0.0_f32; 200];
        let mut r2 = vec![0.0_f32; 200];
        r2[0] = 1.0;
        conv.process_stereo_block(&mut l2, &mut r2);

        for i in 0..160 {
            assert!(
                (l2[i] - rl[i]).abs() < 1e-4,
                "Mono-R impulse RL cross-bleed mismatch at {i}: got {}, expected {}",
                l2[i],
                rl[i]
            );
            assert!(
                (r2[i] - rr[i]).abs() < 1e-4,
                "Mono-R impulse RR mismatch at {i}: got {}, expected {}",
                r2[i],
                rr[i]
            );
        }
    }

    #[test]
    fn cab_ir_processor_true_stereo_cross_bleed() {
        let mut cab = CabIrProcessor::new(48_000.0);
        // Disable room ambience so right-channel output comes strictly from LR cross-bleed
        cab.set_control("room", 0.0);
        cab.set_control("mix", 1.0);
        cab.set_control("mic_pos", 0.45);
        cab.set_control("low_cut", 0.0);
        cab.set_control("high_cut", 1.0);
        // Settle smoothers
        let mut warm_l = vec![0.0_f32; 2048];
        let mut warm_r = vec![0.0_f32; 2048];
        cab.process(&mut warm_l, &mut warm_r);

        // Quad IR: LL = [1.0], LR = [0.0, 0.0, 0.5], RL = [0.0], RR = [0.0]
        let info = cab.load_true_stereo_ir(&[1.0], &[0.0, 0.0, 0.5], &[0.0], &[0.0], 48_000.0);
        assert_eq!(info.channels, 4);
        assert!(cab.is_true_stereo_active());

        // Feed mono-left impulse
        let mut l = vec![0.0_f32; 64];
        let mut r = vec![0.0_f32; 64];
        l[0] = 1.0;
        cab.process(&mut l, &mut r);

        // Because L and R pass through identical LTI filter chains (mic_shelf -> hpf -> lpf),
        // R[n] must equal 0.5 * L[n - 2] for n >= 2, and 0.0 for n < 2!
        assert!(r[0].abs() < 1e-6 && r[1].abs() < 1e-6);
        let energy_l: f32 = l.iter().map(|v| v * v).sum();
        let energy_r: f32 = r.iter().map(|v| v * v).sum();
        assert!(energy_l > 0.1, "expected non-trivial left impulse energy");
        assert!(energy_r > 0.02, "expected non-trivial right cross-bleed energy");
        for n in 2..64 {
            let err = (r[n] - 0.5 * l[n - 2]).abs();
            assert!(
                err < 1e-4,
                "CabIrProcessor True-Stereo LR cross-bleed mismatch at {n}: r={} expected={}",
                r[n],
                0.5 * l[n - 2]
            );
        }
    }

    #[test]
    fn dual_ir_blend_exact_a_b_and_midpoint() {
        let make_cab = || {
            let mut cab = CabIrProcessor::new(48_000.0);
            cab.set_control("room", 0.0);
            cab.set_control("mix", 1.0);
            cab.set_control("mic_pos", 0.45);
            cab.set_control("low_cut", 0.0);
            cab.set_control("high_cut", 1.0);
            // Settle smoothers
            let mut wl = vec![0.0_f32; 2048];
            let mut wr = vec![0.0_f32; 2048];
            cab.process(&mut wl, &mut wr);
            cab
        };

        // IR A: custom WAV with distinct L/R taps spanning partition 0 and partition 1
        let mut ir_a_l = vec![0.0_f32; 160];
        let mut ir_a_r = vec![0.0_f32; 160];
        ir_a_l[0] = 0.8;
        ir_a_l[10] = -0.3;
        ir_a_l[140] = 0.2;
        ir_a_r[0] = 0.6;
        ir_a_r[15] = 0.25;
        ir_a_r[145] = -0.15;

        let mut wav_a_data = Vec::with_capacity(160 * 8);
        for i in 0..160 {
            wav_a_data.extend_from_slice(&ir_a_l[i].to_le_bytes());
            wav_a_data.extend_from_slice(&ir_a_r[i].to_le_bytes());
        }
        let wav_a = make_wav(3, 2, 48000, 32, &wav_a_data);

        // IR B: distinct secondary IR
        let mut ir_b_l = vec![0.0_f32; 160];
        let mut ir_b_r = vec![0.0_f32; 160];
        ir_b_l[0] = 0.4;
        ir_b_l[5] = 0.5;
        ir_b_l[135] = -0.25;
        ir_b_r[0] = 0.9;
        ir_b_r[8] = -0.4;
        ir_b_r[150] = 0.3;

        // Reference A only (secondary unloaded)
        let mut cab_ref_a = make_cab();
        cab_ref_a.load_wav_bytes(&wav_a).unwrap();
        let mut ref_a_l = vec![0.0_f32; 200];
        let mut ref_a_r = vec![0.0_f32; 200];
        ref_a_l[0] = 1.0;
        ref_a_r[0] = 1.0;
        cab_ref_a.process(&mut ref_a_l, &mut ref_a_r);

        // Blend = 0.0 with secondary loaded must match IR A exactly
        let mut cab_0 = make_cab();
        cab_0.load_wav_bytes(&wav_a).unwrap();
        cab_0.load_secondary_ir(&ir_b_l, &ir_b_r, 48_000.0);
        cab_0.set_ir_blend(0.0);
        let mut out_0_l = vec![0.0_f32; 200];
        let mut out_0_r = vec![0.0_f32; 200];
        out_0_l[0] = 1.0;
        out_0_r[0] = 1.0;
        cab_0.process(&mut out_0_l, &mut out_0_r);
        for i in 0..200 {
            assert_eq!(out_0_l[i].to_bits(), ref_a_l[i].to_bits(), "blend=0.0 L mismatch at {i}");
            assert_eq!(out_0_r[i].to_bits(), ref_a_r[i].to_bits(), "blend=0.0 R mismatch at {i}");
        }

        // Reference B only (loaded as primary WAV)
        let mut wav_b_data = Vec::with_capacity(160 * 8);
        for i in 0..160 {
            wav_b_data.extend_from_slice(&ir_b_l[i].to_le_bytes());
            wav_b_data.extend_from_slice(&ir_b_r[i].to_le_bytes());
        }
        let wav_b = make_wav(3, 2, 48000, 32, &wav_b_data);
        let mut cab_ref_b = make_cab();
        cab_ref_b.load_wav_bytes(&wav_b).unwrap();
        let mut ref_b_l = vec![0.0_f32; 200];
        let mut ref_b_r = vec![0.0_f32; 200];
        ref_b_l[0] = 1.0;
        ref_b_r[0] = 1.0;
        cab_ref_b.process(&mut ref_b_l, &mut ref_b_r);

        // Blend = 1.0 must match IR B exactly
        let mut cab_1 = make_cab();
        cab_1.load_wav_bytes(&wav_a).unwrap();
        cab_1.load_secondary_ir(&ir_b_l, &ir_b_r, 48_000.0);
        cab_1.set_ir_blend(1.0);
        let mut out_1_l = vec![0.0_f32; 200];
        let mut out_1_r = vec![0.0_f32; 200];
        out_1_l[0] = 1.0;
        out_1_r[0] = 1.0;
        cab_1.process(&mut out_1_l, &mut out_1_r);
        for i in 0..200 {
            assert!(
                (out_1_l[i] - ref_b_l[i]).abs() < 1e-6,
                "blend=1.0 L mismatch at {i}: {} vs {}",
                out_1_l[i],
                ref_b_l[i]
            );
            assert!(
                (out_1_r[i] - ref_b_r[i]).abs() < 1e-6,
                "blend=1.0 R mismatch at {i}: {} vs {}",
                out_1_r[i],
                ref_b_r[i]
            );
        }

        // Blend = 0.5 must equal exact 0.5 * (A + B)
        let mut cab_mid = make_cab();
        cab_mid.load_wav_bytes(&wav_a).unwrap();
        cab_mid.load_secondary_ir(&ir_b_l, &ir_b_r, 48_000.0);
        cab_mid.set_ir_blend(0.5);
        let mut out_mid_l = vec![0.0_f32; 200];
        let mut out_mid_r = vec![0.0_f32; 200];
        out_mid_l[0] = 1.0;
        out_mid_r[0] = 1.0;
        cab_mid.process(&mut out_mid_l, &mut out_mid_r);
        for i in 0..200 {
            let exp_l = 0.5 * (ref_a_l[i] + ref_b_l[i]);
            let exp_r = 0.5 * (ref_a_r[i] + ref_b_r[i]);
            assert!(
                (out_mid_l[i] - exp_l).abs() < 1e-5,
                "blend=0.5 L mismatch at {i}: got {}, expected {}",
                out_mid_l[i],
                exp_l
            );
            assert!(
                (out_mid_r[i] - exp_r).abs() < 1e-5,
                "blend=0.5 R mismatch at {i}: got {}, expected {}",
                out_mid_r[i],
                exp_r
            );
        }
    }
}
