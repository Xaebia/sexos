//! Pure-Rust NAM WaveNet engine supporting `.nam` A1 & A2 architectures.
//!
//! Uses block-based causal dilated Conv1D with power-of-two ring buffers and
//! pre-allocated scratch memory so `process_block()` performs zero heap allocations.

use crate::dsp::{fast_sigmoid, fast_tanh, flush_denormal};
use crate::neural::json::JsonValue;
use crate::simd::mul_acc_f32;

const CHUNK_SIZE: usize = 64;

/// Supported WaveNet activation functions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Activation {
    Tanh,
    FastTanh,
    ReLU,
    LeakyReLU,
    SiLU,
    Sigmoid,
    HardTanh,
}

impl Activation {
    pub fn from_name(name: &str) -> Result<Self, String> {
        match name.trim().to_ascii_lowercase().as_str() {
            "tanh" => Ok(Self::Tanh),
            "fasttanh" | "fast_tanh" => Ok(Self::FastTanh),
            "relu" => Ok(Self::ReLU),
            "leakyrelu" | "leaky_relu" => Ok(Self::LeakyReLU),
            "silu" | "swish" => Ok(Self::SiLU),
            "sigmoid" => Ok(Self::Sigmoid),
            "hardtanh" | "htanh" | "hard_tanh" => Ok(Self::HardTanh),
            other => Err(format!("Unsupported WaveNet activation '{}'", other)),
        }
    }

    #[inline(always)]
    pub fn apply(self, x: f32) -> f32 {
        match self {
            Self::Tanh => x.tanh(),
            Self::FastTanh => fast_tanh(x),
            Self::ReLU => x.max(0.0),
            Self::LeakyReLU => {
                if x >= 0.0 {
                    x
                } else {
                    0.01 * x
                }
            }
            Self::SiLU => x * fast_sigmoid(x),
            Self::Sigmoid => fast_sigmoid(x),
            Self::HardTanh => x.clamp(-1.0, 1.0),
        }
    }
}

/// Configuration for a single NAM WaveNet `LayerArray`.
#[derive(Debug, Clone)]
pub struct LayerArrayConfig {
    pub input_size: usize,
    pub condition_size: usize,
    pub head_size: usize,
    pub channels: usize,
    pub bottleneck: usize,
    pub kernel_size: usize,
    pub dilations: Vec<usize>,
    pub activation: Activation,
    pub gated: bool,
    pub head_bias: bool,
}

/// Top-level NAM WaveNet configuration.
#[derive(Debug, Clone)]
pub struct WaveNetConfig {
    pub layers: Vec<LayerArrayConfig>,
    pub head_scale: f32,
}

/// 1x1 convolution (pointwise affine transform): `y = W * x + b`.
#[derive(Debug, Clone)]
struct Conv1x1 {
    in_channels: usize,
    out_channels: usize,
    weights: Vec<f32>, // [out_channels][in_channels]
    bias: Vec<f32>,    // [out_channels] or empty
}

impl Conv1x1 {
    fn from_slice(
        in_channels: usize,
        out_channels: usize,
        has_bias: bool,
        cursor: &mut WeightCursor<'_>,
    ) -> Result<Self, String> {
        let w_len = out_channels * in_channels;
        let weights = cursor.take(w_len)?;
        let bias = if has_bias {
            cursor.take(out_channels)?
        } else {
            Vec::new()
        };
        Ok(Self {
            in_channels,
            out_channels,
            weights,
            bias,
        })
    }

    /// `input`: `[in_channels][len]`, `output`: `[out_channels][len]`.
    fn process_overwrite(&self, input: &[f32], output: &mut [f32], len: usize) {
        let has_bias = !self.bias.is_empty();
        for oc in 0..self.out_channels {
            let out_row = &mut output[oc * len..(oc + 1) * len];
            let b = if has_bias { self.bias[oc] } else { 0.0 };
            out_row.fill(b);
            let w_base = oc * self.in_channels;
            for ic in 0..self.in_channels {
                let w = self.weights[w_base + ic];
                let in_row = &input[ic * len..(ic + 1) * len];
                mul_acc_f32(out_row, in_row, w);
            }
        }
    }

    /// Accumulates into `output`: `output += W * input + b`.
    fn process_accumulate(&self, input: &[f32], output: &mut [f32], len: usize) {
        let has_bias = !self.bias.is_empty();
        for oc in 0..self.out_channels {
            let out_row = &mut output[oc * len..(oc + 1) * len];
            if has_bias {
                let b = self.bias[oc];
                for v in out_row.iter_mut() {
                    *v += b;
                }
            }
            let w_base = oc * self.in_channels;
            for ic in 0..self.in_channels {
                let w = self.weights[w_base + ic];
                let in_row = &input[ic * len..(ic + 1) * len];
                mul_acc_f32(out_row, in_row, w);
            }
        }
    }
}

/// Causal dilated Conv1D with power-of-two ring buffer per input channel.
#[derive(Debug, Clone)]
struct DilatedConv1D {
    in_channels: usize,
    out_channels: usize,
    kernel_size: usize,
    dilation: usize,
    weights: Vec<f32>, // [out_channels][in_channels][kernel_size]
    bias: Vec<f32>,    // [out_channels]
    ring: Vec<f32>,    // [in_channels][ring_cap]
    ring_cap: usize,
    ring_mask: usize,
    write_pos: usize,
}

impl DilatedConv1D {
    fn from_slice(
        in_channels: usize,
        out_channels: usize,
        kernel_size: usize,
        dilation: usize,
        cursor: &mut WeightCursor<'_>,
    ) -> Result<Self, String> {
        let w_len = out_channels * in_channels * kernel_size;
        let weights = cursor.take(w_len)?;
        let bias = cursor.take(out_channels)?;
        let min_len = (kernel_size.saturating_sub(1) * dilation + CHUNK_SIZE).max(2);
        let ring_cap = min_len.next_power_of_two();
        Ok(Self {
            in_channels,
            out_channels,
            kernel_size,
            dilation,
            weights,
            bias,
            ring: vec![0.0; in_channels * ring_cap],
            ring_cap,
            ring_mask: ring_cap - 1,
            write_pos: 0,
        })
    }

    fn reset(&mut self) {
        self.ring.fill(0.0);
        self.write_pos = 0;
    }

    fn receptive_field(&self) -> usize {
        self.kernel_size.saturating_sub(1) * self.dilation
    }

    /// `input`: `[in_channels][len]`, `output`: `[out_channels][len]`.
    fn process(&mut self, input: &[f32], output: &mut [f32], len: usize) {
        let cap = self.ring_cap;
        let mask = self.ring_mask;
        let k_size = self.kernel_size;
        let dil = self.dilation;
        let in_ch = self.in_channels;
        let out_ch = self.out_channels;
        let start_wp = self.write_pos;

        // Write `len` contiguous input frames per channel into the ring buffer.
        // Because `cap >= (k_size - 1) * dil + CHUNK_SIZE` and `len <= CHUNK_SIZE`,
        // writing this chunk never overwrites any delayed tap still needed by `0..len`.
        let first_w = len.min(cap - start_wp);
        let second_w = len - first_w;
        for ic in 0..in_ch {
            let in_row = &input[ic * len..(ic + 1) * len];
            let ring_ic = &mut self.ring[ic * cap..(ic + 1) * cap];
            ring_ic[start_wp..start_wp + first_w].copy_from_slice(&in_row[..first_w]);
            if second_w > 0 {
                ring_ic[..second_w].copy_from_slice(&in_row[first_w..len]);
            }
        }

        // Vectorized dilated convolution via contiguous `mul_acc_f32` slices.
        for oc in 0..out_ch {
            let out_row = &mut output[oc * len..(oc + 1) * len];
            out_row.fill(self.bias[oc]);
            let oc_base = oc * in_ch * k_size;
            for ic in 0..in_ch {
                let ring_ic = &self.ring[ic * cap..(ic + 1) * cap];
                let w_base = oc_base + ic * k_size;
                for k in 0..k_size {
                    let w = self.weights[w_base + k];
                    let delay = (k_size - 1 - k) * dil;
                    let r_start = start_wp.wrapping_sub(delay) & mask;
                    let first = len.min(cap - r_start);
                    mul_acc_f32(&mut out_row[..first], &ring_ic[r_start..r_start + first], w);
                    if first < len {
                        mul_acc_f32(&mut out_row[first..len], &ring_ic[..len - first], w);
                    }
                }
            }
        }

        self.write_pos = (start_wp + len) & mask;
    }
}

#[derive(Debug, Clone)]
struct WaveNetLayer {
    conv: DilatedConv1D,
    input_mixin: Conv1x1,
    one_by_one: Conv1x1,
    activation: Activation,
    gated: bool,
}

impl WaveNetLayer {
    fn reset(&mut self) {
        self.conv.reset();
    }

    fn receptive_field(&self) -> usize {
        self.conv.receptive_field()
    }
}

#[derive(Debug, Clone)]
struct LayerArray {
    rechannel: Conv1x1,
    layers: Vec<WaveNetLayer>,
    head_rechannel: Conv1x1,
    channels: usize,
    bottleneck: usize,
    head_size: usize,
}

impl LayerArray {
    fn reset(&mut self) {
        for layer in &mut self.layers {
            layer.reset();
        }
    }

    fn receptive_field(&self) -> usize {
        self.layers.iter().map(WaveNetLayer::receptive_field).sum()
    }
}

struct WeightCursor<'a> {
    data: &'a [f32],
    pos: usize,
}

impl<'a> WeightCursor<'a> {
    fn new(data: &'a [f32]) -> Self {
        Self { data, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    fn take(&mut self, n: usize) -> Result<Vec<f32>, String> {
        if self.pos + n > self.data.len() {
            return Err(format!(
                "WaveNet weights underflow: needed {} more floats at offset {}, total {}",
                n,
                self.pos,
                self.data.len()
            ));
        }
        let slice = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(slice.to_vec())
    }

    fn take_one(&mut self) -> Result<f32, String> {
        if self.pos >= self.data.len() {
            return Err("WaveNet weights underflow on scalar".to_string());
        }
        let v = self.data[self.pos];
        self.pos += 1;
        Ok(v)
    }
}

/// Pure-Rust NAM WaveNet processor with zero-allocation `process_block`.
#[derive(Debug, Clone)]
pub struct WaveNet {
    arrays: Vec<LayerArray>,
    head_scale: f32,
    // Pre-allocated scratch buffers for CHUNK_SIZE frames
    layer_a: Vec<f32>,
    layer_b: Vec<f32>,
    z_buf: Vec<f32>,
    act_buf: Vec<f32>,
    head_acc: Vec<f32>,
    head_out: Vec<f32>,
}

impl WaveNet {
    /// Parse a `.nam` JSON root object into a ready-to-run [`WaveNet`].
    pub fn from_json(root: &JsonValue) -> Result<Self, String> {
        let cfg_obj = root
            .get("config")
            .ok_or_else(|| "Missing 'config' object in WaveNet JSON".to_string())?;
        let layers_json = cfg_obj
            .get("layers")
            .or_else(|| cfg_obj.get("layers_configs"))
            .and_then(JsonValue::as_array)
            .ok_or_else(|| "Missing 'layers' / 'layers_configs' array in WaveNet config".to_string())?;

        if layers_json.is_empty() {
            return Err("WaveNet config has empty layers array".to_string());
        }

        let mut layer_configs = Vec::with_capacity(layers_json.len());
        for (idx, item) in layers_json.iter().enumerate() {
            let input_size = item
                .get("input_size")
                .and_then(JsonValue::as_usize)
                .ok_or_else(|| format!("LayerArray {} missing 'input_size'", idx))?;
            let condition_size = item
                .get("condition_size")
                .and_then(JsonValue::as_usize)
                .unwrap_or(1);
            let head_size = item
                .get("head_size")
                .and_then(JsonValue::as_usize)
                .ok_or_else(|| format!("LayerArray {} missing 'head_size'", idx))?;
            let channels = item
                .get("channels")
                .and_then(JsonValue::as_usize)
                .ok_or_else(|| format!("LayerArray {} missing 'channels'", idx))?;
            let bottleneck = item
                .get("bottleneck")
                .and_then(JsonValue::as_usize)
                .unwrap_or(channels);
            let kernel_size = item
                .get("kernel_size")
                .and_then(JsonValue::as_usize)
                .ok_or_else(|| format!("LayerArray {} missing 'kernel_size'", idx))?;
            let dilations_arr = item
                .get("dilations")
                .and_then(JsonValue::as_array)
                .ok_or_else(|| format!("LayerArray {} missing 'dilations'", idx))?;
            let mut dilations = Vec::with_capacity(dilations_arr.len());
            for d in dilations_arr {
                let dv = d
                    .as_usize()
                    .filter(|&v| v >= 1)
                    .ok_or_else(|| format!("Invalid dilation in LayerArray {}", idx))?;
                dilations.push(dv);
            }
            let act_str = item
                .get("activation")
                .and_then(JsonValue::as_str)
                .unwrap_or("Tanh");
            let activation = Activation::from_name(act_str)?;
            let gated = item
                .get("gated")
                .and_then(JsonValue::as_bool)
                .unwrap_or(false);
            let head_bias = item
                .get("head_bias")
                .and_then(JsonValue::as_bool)
                .unwrap_or(false);

            layer_configs.push(LayerArrayConfig {
                input_size,
                condition_size,
                head_size,
                channels,
                bottleneck,
                kernel_size,
                dilations,
                activation,
                gated,
                head_bias,
            });
        }

        let head_scale = cfg_obj
            .get("head_scale")
            .and_then(JsonValue::as_f32)
            .unwrap_or(1.0);

        let weights_arr = root
            .get("weights")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| "Missing 'weights' array in WaveNet JSON".to_string())?;
        let mut weights = Vec::with_capacity(weights_arr.len());
        for w in weights_arr {
            weights.push(
                w.as_f32()
                    .ok_or_else(|| "Non-numeric entry in WaveNet weights".to_string())?,
            );
        }

        Self::from_config_and_weights(
            WaveNetConfig {
                layers: layer_configs,
                head_scale,
            },
            &weights,
        )
    }

    /// Construct a [`WaveNet`] directly from a [`WaveNetConfig`] and flat weight slice.
    pub fn from_config_and_weights(
        config: WaveNetConfig,
        weights: &[f32],
    ) -> Result<Self, String> {
        if config.layers.is_empty() {
            return Err("WaveNet requires at least one LayerArray".to_string());
        }

        let mut cursor = WeightCursor::new(weights);
        let mut arrays = Vec::with_capacity(config.layers.len());

        let mut max_ch = 1usize;
        let mut max_z = 1usize;
        let mut max_b = 1usize;
        let mut max_head = 1usize;

        for cfg in &config.layers {
            if cfg.channels == 0 || cfg.bottleneck == 0 || cfg.kernel_size == 0 || cfg.head_size == 0
            {
                return Err("WaveNet layer dimensions must be non-zero".to_string());
            }

            let rechannel = Conv1x1::from_slice(cfg.input_size, cfg.channels, false, &mut cursor)?;
            let z_ch = if cfg.gated {
                cfg.bottleneck * 2
            } else {
                cfg.bottleneck
            };

            let mut layers = Vec::with_capacity(cfg.dilations.len());
            for &dilation in &cfg.dilations {
                let conv = DilatedConv1D::from_slice(
                    cfg.channels,
                    z_ch,
                    cfg.kernel_size,
                    dilation,
                    &mut cursor,
                )?;
                let input_mixin =
                    Conv1x1::from_slice(cfg.condition_size, z_ch, false, &mut cursor)?;
                let one_by_one =
                    Conv1x1::from_slice(cfg.bottleneck, cfg.channels, true, &mut cursor)?;
                layers.push(WaveNetLayer {
                    conv,
                    input_mixin,
                    one_by_one,
                    activation: cfg.activation,
                    gated: cfg.gated,
                });
            }

            let head_rechannel =
                Conv1x1::from_slice(cfg.bottleneck, cfg.head_size, cfg.head_bias, &mut cursor)?;

            max_ch = max_ch.max(cfg.channels).max(cfg.input_size);
            max_z = max_z.max(z_ch);
            max_b = max_b.max(cfg.bottleneck);
            max_head = max_head.max(cfg.head_size).max(cfg.bottleneck);

            arrays.push(LayerArray {
                rechannel,
                layers,
                head_rechannel,
                channels: cfg.channels,
                bottleneck: cfg.bottleneck,
                head_size: cfg.head_size,
            });
        }

        // Standard NAM `.nam` files include `head_scale` as the final float in `weights`.
        let head_scale = if cursor.remaining() == 1 {
            cursor.take_one()?
        } else {
            config.head_scale
        };

        Ok(Self {
            arrays,
            head_scale,
            layer_a: vec![0.0; max_ch * CHUNK_SIZE],
            layer_b: vec![0.0; max_ch * CHUNK_SIZE],
            z_buf: vec![0.0; max_z * CHUNK_SIZE],
            act_buf: vec![0.0; max_b * CHUNK_SIZE],
            head_acc: vec![0.0; max_head * CHUNK_SIZE],
            head_out: vec![0.0; max_head * CHUNK_SIZE],
        })
    }

    /// Total causal receptive field in samples.
    pub fn receptive_field(&self) -> usize {
        self.arrays.iter().map(LayerArray::receptive_field).sum()
    }

    /// Clear all Conv1D ring buffers.
    pub fn reset(&mut self) {
        for arr in &mut self.arrays {
            arr.reset();
        }
    }

    /// Pre-warm the network by feeding silence for its receptive field length.
    pub fn prewarm(&mut self) {
        self.reset();
        let total = self.receptive_field().clamp(64, 8192);
        let zeros = [0.0f32; CHUNK_SIZE];
        let mut discard = [0.0f32; CHUNK_SIZE];
        let mut remaining = total;
        while remaining > 0 {
            let n = remaining.min(CHUNK_SIZE);
            self.process_chunk(&zeros[..n], &mut discard[..n]);
            remaining -= n;
        }
    }

    /// Process a mono audio block with zero heap allocations.
    pub fn process_block(&mut self, input: &[f32], output: &mut [f32]) {
        let total = input.len().min(output.len());
        let mut offset = 0;
        while offset < total {
            let n = (total - offset).min(CHUNK_SIZE);
            self.process_chunk(&input[offset..offset + n], &mut output[offset..offset + n]);
            offset += n;
        }
    }

    fn process_chunk(&mut self, input: &[f32], output: &mut [f32]) {
        let len = input.len();
        if len == 0 {
            return;
        }

        // Initial layer_a holds the mono input (1 channel).
        self.layer_a[..len].copy_from_slice(input);
        let mut prev_head_size = 0usize;

        for arr_idx in 0..self.arrays.len() {
            let arr = &mut self.arrays[arr_idx];
            let ch = arr.channels;
            let b = arr.bottleneck;

            // Rechannel input -> layer_b (channels)
            arr.rechannel
                .process_overwrite(&self.layer_a[..arr.rechannel.in_channels * len], &mut self.layer_b[..ch * len], len);
            // Move into layer_a as running layer state
            self.layer_a[..ch * len].copy_from_slice(&self.layer_b[..ch * len]);

            // Initialize head accumulator from previous array's head output if shapes match
            if arr_idx > 0 && prev_head_size == b {
                self.head_acc[..b * len].copy_from_slice(&self.head_out[..b * len]);
            } else {
                self.head_acc[..b * len].fill(0.0);
            }

            for layer in &mut arr.layers {
                let z_ch = if layer.gated { b * 2 } else { b };
                layer
                    .conv
                    .process(&self.layer_a[..ch * len], &mut self.z_buf[..z_ch * len], len);
                layer
                    .input_mixin
                    .process_accumulate(input, &mut self.z_buf[..z_ch * len], len);

                // Activation (gated or ungated)
                if layer.gated {
                    let act = layer.activation;
                    for c in 0..b {
                        let z1 = &self.z_buf[c * len..(c + 1) * len];
                        let z2 = &self.z_buf[(c + b) * len..(c + b + 1) * len];
                        let dst = &mut self.act_buf[c * len..(c + 1) * len];
                        for t in 0..len {
                            dst[t] = act.apply(z1[t]) * fast_sigmoid(z2[t]);
                        }
                    }
                } else {
                    let act = layer.activation;
                    for c in 0..b {
                        let z1 = &self.z_buf[c * len..(c + 1) * len];
                        let dst = &mut self.act_buf[c * len..(c + 1) * len];
                        for t in 0..len {
                            dst[t] = act.apply(z1[t]);
                        }
                    }
                }

                // Skip connection into head accumulator
                mul_acc_f32(&mut self.head_acc[..b * len], &self.act_buf[..b * len], 1.0);

                // Residual connection: layer_a += one_by_one(act_buf)
                layer.one_by_one.process_accumulate(
                    &self.act_buf[..b * len],
                    &mut self.layer_a[..ch * len],
                    len,
                );
            }

            arr.head_rechannel.process_overwrite(
                &self.head_acc[..b * len],
                &mut self.head_out[..arr.head_size * len],
                len,
            );
            prev_head_size = arr.head_size;
        }

        let scale = self.head_scale;
        for t in 0..len {
            output[t] = flush_denormal(self.head_out[t] * scale);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::neural::json::parse_json;

    fn build_tiny_wavenet_json(gated: bool, bottleneck: usize) -> String {
        let channels = 2usize;
        let kernel_size = 2usize;
        let dilations = [1usize, 2usize];
        let z_ch = if gated { bottleneck * 2 } else { bottleneck };

        let mut weights = Vec::new();
        // rechannel: 2 x 1
        weights.extend_from_slice(&[0.5, -0.5]);
        for _ in dilations {
            // conv: z_ch * channels * kernel_size + z_ch bias
            for i in 0..(z_ch * channels * kernel_size) {
                weights.push(if i % 2 == 0 { 0.25 } else { -0.15 });
            }
            for _ in 0..z_ch {
                weights.push(0.02);
            }
            // input_mixin: z_ch * 1
            for _ in 0..z_ch {
                weights.push(0.35);
            }
            // 1x1: channels * bottleneck + channels bias
            for _ in 0..(channels * bottleneck) {
                weights.push(0.2);
            }
            for _ in 0..channels {
                weights.push(0.0);
            }
        }
        // head_rechannel: 1 * bottleneck + 1 bias
        for _ in 0..bottleneck {
            weights.push(0.6);
        }
        weights.push(0.01);
        // head_scale at end of weights
        weights.push(0.8);

        let w_str = weights
            .iter()
            .map(|v| format!("{}", v))
            .collect::<Vec<_>>()
            .join(", ");

        format!(
            r#"{{
                "version": "0.5.4",
                "architecture": "WaveNet",
                "config": {{
                    "layers": [{{
                        "input_size": 1,
                        "condition_size": 1,
                        "head_size": 1,
                        "channels": {channels},
                        "bottleneck": {bottleneck},
                        "kernel_size": {kernel_size},
                        "dilations": [1, 2],
                        "activation": "Tanh",
                        "gated": {gated},
                        "head_bias": true
                    }}],
                    "head_scale": 0.8
                }},
                "weights": [{w_str}]
            }}"#
        )
    }

    #[test]
    fn wavenet_a1_and_a2_process_and_chunk_invariance() {
        for (gated, bottleneck) in [(false, 2), (true, 2), (true, 1)] {
            let json = parse_json(&build_tiny_wavenet_json(gated, bottleneck)).unwrap();
            let mut net_full = WaveNet::from_json(&json).unwrap();
            let mut net_split = WaveNet::from_json(&json).unwrap();

            net_full.prewarm();
            net_split.prewarm();

            let input: Vec<f32> = (0..150)
                .map(|i| (i as f32 * 0.13).sin() * 0.7)
                .collect();
            let mut out_full = vec![0.0; 150];
            let mut out_split = vec![0.0; 150];

            net_full.process_block(&input, &mut out_full);
            // Process in irregular small blocks to prove ring-buffer continuity
            net_split.process_block(&input[..17], &mut out_split[..17]);
            net_split.process_block(&input[17..80], &mut out_split[17..80]);
            net_split.process_block(&input[80..], &mut out_split[80..]);

            for (a, b) in out_full.iter().zip(out_split.iter()) {
                assert!(a.is_finite());
                assert!((a - b).abs() < 1e-6, "Mismatch {} vs {}", a, b);
            }
            let rms = (out_full.iter().map(|x| x * x).sum::<f32>() / out_full.len() as f32).sqrt();
            assert!(rms > 1e-3, "Output should be non-trivial, rms={}", rms);
        }
    }
}
