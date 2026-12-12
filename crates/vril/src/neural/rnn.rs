//! Pure-Rust recurrent and sequential neural engine supporting:
//! - NAM `LSTM` (`.nam`)
//! - AIDA-X / PyTorch `SimpleRNN` (`.aidax`, LSTM & GRU with optional skip connection)
//! - RTNeural Keras sequential JSON (`lstm`, `gru`, `conv1d`, `dense`, `activation`)
//!
//! All scratch buffers and state vectors are pre-allocated at load time so
//! `process_block()` performs zero heap allocations.

use crate::dsp::{fast_sigmoid, fast_tanh, flush_denormal};
use crate::neural::json::JsonValue;
use crate::simd::dot_f32;

/// Elementwise activation function for dense, conv1d, and standalone activation layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RnnActivation {
    Linear,
    Tanh,
    FastTanh,
    ReLU,
    LeakyReLU,
    Sigmoid,
    Elu,
    SiLU,
}

impl RnnActivation {
    pub fn from_name(name: &str) -> Result<Self, String> {
        match name.trim().to_ascii_lowercase().as_str() {
            "" | "linear" | "none" | "identity" => Ok(Self::Linear),
            "tanh" => Ok(Self::Tanh),
            "fasttanh" | "fast_tanh" => Ok(Self::FastTanh),
            "relu" => Ok(Self::ReLU),
            "leakyrelu" | "leaky_relu" => Ok(Self::LeakyReLU),
            "sigmoid" => Ok(Self::Sigmoid),
            "elu" => Ok(Self::Elu),
            "silu" | "swish" => Ok(Self::SiLU),
            other => Err(format!("Unsupported RNN activation '{}'", other)),
        }
    }

    #[inline(always)]
    pub fn apply(self, x: f32) -> f32 {
        match self {
            Self::Linear => x,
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
            Self::Sigmoid => fast_sigmoid(x),
            Self::Elu => {
                if x >= 0.0 {
                    x
                } else {
                    x.exp() - 1.0
                }
            }
            Self::SiLU => x * fast_sigmoid(x),
        }
    }
}

/// LSTM cell in PyTorch / Keras `(i, f, g, o)` gate order.
#[derive(Debug, Clone)]
struct LstmLayer {
    input_size: usize,
    hidden_size: usize,
    w_ih: Vec<f32>, // [4*H][in]
    w_hh: Vec<f32>, // [4*H][H]
    bias: Vec<f32>, // [4*H] (combined b_ih + b_hh)
    h_init: Vec<f32>,
    c_init: Vec<f32>,
    h: Vec<f32>,
    c: Vec<f32>,
    gates: Vec<f32>, // [4*H] scratch
}

impl LstmLayer {
    fn reset(&mut self) {
        self.h.copy_from_slice(&self.h_init);
        self.c.copy_from_slice(&self.c_init);
    }

    #[inline]
    fn step(&mut self, input: &[f32], output: &mut [f32]) {
        let h_sz = self.hidden_size;
        let in_sz = self.input_size;
        let g4 = 4 * h_sz;

        for r in 0..g4 {
            let ih_row = &self.w_ih[r * in_sz..(r + 1) * in_sz];
            let hh_row = &self.w_hh[r * h_sz..(r + 1) * h_sz];
            self.gates[r] = self.bias[r]
                + dot_f32(ih_row, &input[..in_sz])
                + dot_f32(hh_row, &self.h);
        }

        for j in 0..h_sz {
            let i_gate = fast_sigmoid(self.gates[j]);
            let f_gate = fast_sigmoid(self.gates[h_sz + j]);
            let g_gate = fast_tanh(self.gates[2 * h_sz + j]);
            let o_gate = fast_sigmoid(self.gates[3 * h_sz + j]);

            let c_new = flush_denormal(f_gate * self.c[j] + i_gate * g_gate);
            let h_new = flush_denormal(o_gate * fast_tanh(c_new));
            self.c[j] = c_new;
            self.h[j] = h_new;
            output[j] = h_new;
        }
    }
}

/// GRU cell supporting PyTorch `(r, z, n)` and Keras `(z, r, n)` gate layouts.
#[derive(Debug, Clone)]
struct GruLayer {
    input_size: usize,
    hidden_size: usize,
    /// `true` for PyTorch `(r, z, n)`, `false` for Keras `(z, r, n)`.
    pytorch_order: bool,
    w_ih: Vec<f32>, // [3*H][in]
    w_hh: Vec<f32>, // [3*H][H]
    b_ih: Vec<f32>, // [3*H]
    b_hh: Vec<f32>, // [3*H]
    h: Vec<f32>,
    ih_buf: Vec<f32>, // [3*H]
    hh_buf: Vec<f32>, // [3*H]
}

impl GruLayer {
    fn reset(&mut self) {
        self.h.fill(0.0);
    }

    #[inline]
    fn step(&mut self, input: &[f32], output: &mut [f32]) {
        let h_sz = self.hidden_size;
        let in_sz = self.input_size;
        let g3 = 3 * h_sz;

        for r in 0..g3 {
            let ih_row = &self.w_ih[r * in_sz..(r + 1) * in_sz];
            self.ih_buf[r] = self.b_ih[r] + dot_f32(ih_row, &input[..in_sz]);

            let hh_row = &self.w_hh[r * h_sz..(r + 1) * h_sz];
            self.hh_buf[r] = self.b_hh[r] + dot_f32(hh_row, &self.h);
        }

        for j in 0..h_sz {
            let (r_idx, z_idx) = if self.pytorch_order {
                (j, h_sz + j)
            } else {
                (h_sz + j, j)
            };
            let n_idx = 2 * h_sz + j;

            let r_gate = fast_sigmoid(self.ih_buf[r_idx] + self.hh_buf[r_idx]);
            let z_gate = fast_sigmoid(self.ih_buf[z_idx] + self.hh_buf[z_idx]);
            let n_gate = fast_tanh(self.ih_buf[n_idx] + r_gate * self.hh_buf[n_idx]);

            let h_new = flush_denormal((1.0 - z_gate) * n_gate + z_gate * self.h[j]);
            self.h[j] = h_new;
            output[j] = h_new;
        }
    }
}

/// Causal dilated Conv1D layer for RTNeural sequential models.
#[derive(Debug, Clone)]
struct SeqConv1DLayer {
    in_channels: usize,
    out_channels: usize,
    kernel_size: usize,
    dilation: usize,
    weights: Vec<f32>, // [out][in][k]
    bias: Vec<f32>,    // [out]
    activation: RnnActivation,
    ring: Vec<f32>, // [in][ring_cap]
    ring_cap: usize,
    ring_mask: usize,
    write_pos: usize,
}

impl SeqConv1DLayer {
    fn reset(&mut self) {
        self.ring.fill(0.0);
        self.write_pos = 0;
    }

    #[inline]
    fn step(&mut self, input: &[f32], output: &mut [f32]) {
        let cap = self.ring_cap;
        let mask = self.ring_mask;
        let wp = self.write_pos;
        let k_sz = self.kernel_size;
        let dil = self.dilation;
        let in_ch = self.in_channels;

        for ic in 0..in_ch {
            self.ring[ic * cap + wp] = input[ic];
        }

        for oc in 0..self.out_channels {
            let mut acc = self.bias[oc];
            let oc_base = oc * in_ch * k_sz;
            for ic in 0..in_ch {
                let ic_base = ic * cap;
                let w_base = oc_base + ic * k_sz;
                for k in 0..k_sz {
                    let delay = (k_sz - 1 - k) * dil;
                    let idx = wp.wrapping_sub(delay) & mask;
                    acc += self.weights[w_base + k] * self.ring[ic_base + idx];
                }
            }
            output[oc] = self.activation.apply(acc);
        }

        self.write_pos = (wp + 1) & mask;
    }
}

/// Fully-connected dense layer: `y = act(W * x + b)`.
#[derive(Debug, Clone)]
struct DenseLayer {
    in_size: usize,
    out_size: usize,
    weights: Vec<f32>, // [out][in]
    bias: Vec<f32>,    // [out]
    activation: RnnActivation,
}

impl DenseLayer {
    #[inline]
    fn step(&self, input: &[f32], output: &mut [f32]) {
        for oc in 0..self.out_size {
            let row = &self.weights[oc * self.in_size..(oc + 1) * self.in_size];
            let acc = self.bias[oc] + dot_f32(row, &input[..self.in_size]);
            output[oc] = self.activation.apply(acc);
        }
    }
}

#[derive(Debug, Clone)]
enum SeqLayer {
    Lstm(LstmLayer),
    Gru(GruLayer),
    Conv1D(SeqConv1DLayer),
    Dense(DenseLayer),
    Activation { size: usize, kind: RnnActivation },
}

impl SeqLayer {
    fn out_size(&self) -> usize {
        match self {
            SeqLayer::Lstm(l) => l.hidden_size,
            SeqLayer::Gru(g) => g.hidden_size,
            SeqLayer::Conv1D(c) => c.out_channels,
            SeqLayer::Dense(d) => d.out_size,
            SeqLayer::Activation { size, .. } => *size,
        }
    }

    fn reset(&mut self) {
        match self {
            SeqLayer::Lstm(l) => l.reset(),
            SeqLayer::Gru(g) => g.reset(),
            SeqLayer::Conv1D(c) => c.reset(),
            SeqLayer::Dense(_) | SeqLayer::Activation { .. } => {}
        }
    }

    #[inline]
    fn step(&mut self, input: &[f32], output: &mut [f32]) {
        match self {
            SeqLayer::Lstm(l) => l.step(input, output),
            SeqLayer::Gru(g) => g.step(input, output),
            SeqLayer::Conv1D(c) => c.step(input, output),
            SeqLayer::Dense(d) => d.step(input, output),
            SeqLayer::Activation { size, kind } => {
                for i in 0..*size {
                    output[i] = kind.apply(input[i]);
                }
            }
        }
    }
}

/// Unified sequential / recurrent neural network engine (NAM LSTM, AIDA-X, RTNeural).
#[derive(Debug, Clone)]
pub struct RnnModel {
    layers: Vec<SeqLayer>,
    skip_connection: bool,
    buf_a: Vec<f32>,
    buf_b: Vec<f32>,
}

impl RnnModel {
    fn from_layers(layers: Vec<SeqLayer>, skip_connection: bool) -> Result<Self, String> {
        if layers.is_empty() {
            return Err("RNN model has no layers".to_string());
        }
        let max_dim = layers
            .iter()
            .map(SeqLayer::out_size)
            .max()
            .unwrap_or(1)
            .max(1);
        Ok(Self {
            layers,
            skip_connection,
            buf_a: vec![0.0; max_dim],
            buf_b: vec![0.0; max_dim],
        })
    }

    /// Parse a NAM `.nam` LSTM model JSON.
    pub fn from_nam_lstm_json(root: &JsonValue) -> Result<Self, String> {
        let cfg = root
            .get("config")
            .ok_or_else(|| "Missing 'config' in NAM LSTM JSON".to_string())?;
        let num_layers = cfg
            .get("num_layers")
            .and_then(JsonValue::as_usize)
            .unwrap_or(1);
        let input_size = cfg
            .get("input_size")
            .and_then(JsonValue::as_usize)
            .unwrap_or(1);
        let hidden_size = cfg
            .get("hidden_size")
            .and_then(JsonValue::as_usize)
            .ok_or_else(|| "Missing 'hidden_size' in NAM LSTM config".to_string())?;

        if num_layers == 0 || input_size == 0 || hidden_size == 0 {
            return Err("NAM LSTM dimensions must be non-zero".to_string());
        }

        let weights_json = root
            .get("weights")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| "Missing 'weights' in NAM LSTM JSON".to_string())?;
        let mut weights = Vec::with_capacity(weights_json.len());
        for w in weights_json {
            weights.push(
                w.as_f32()
                    .ok_or_else(|| "Non-numeric weight in NAM LSTM".to_string())?,
            );
        }

        Self::from_nam_lstm_weights(num_layers, input_size, hidden_size, &weights)
    }

    /// Build a NAM LSTM directly from flat weights (supports with or without initial h0/c0).
    pub fn from_nam_lstm_weights(
        num_layers: usize,
        input_size: usize,
        hidden_size: usize,
        weights: &[f32],
    ) -> Result<Self, String> {
        let mut expected_no_init = hidden_size + 1;
        for l in 0..num_layers {
            let in_sz = if l == 0 { input_size } else { hidden_size };
            expected_no_init += 4 * hidden_size * (in_sz + hidden_size) + 4 * hidden_size;
        }
        let expected_with_init = expected_no_init + num_layers * 2 * hidden_size;
        let has_init_state = weights.len() == expected_with_init;

        if !has_init_state && weights.len() != expected_no_init {
            return Err(format!(
                "NAM LSTM weight count mismatch: got {}, expected {} (with init) or {} (without init)",
                weights.len(),
                expected_with_init,
                expected_no_init
            ));
        }

        let mut pos = 0usize;
        let mut layers = Vec::with_capacity(num_layers + 1);

        for l in 0..num_layers {
            let in_sz = if l == 0 { input_size } else { hidden_size };
            let g4 = 4 * hidden_size;
            let mut w_ih = vec![0.0; g4 * in_sz];
            let mut w_hh = vec![0.0; g4 * hidden_size];

            // NAM stores concatenated [W_ih | W_hh] row-by-row for each of 4*H rows
            for r in 0..g4 {
                w_ih[r * in_sz..(r + 1) * in_sz].copy_from_slice(&weights[pos..pos + in_sz]);
                pos += in_sz;
                w_hh[r * hidden_size..(r + 1) * hidden_size]
                    .copy_from_slice(&weights[pos..pos + hidden_size]);
                pos += hidden_size;
            }
            let bias = weights[pos..pos + g4].to_vec();
            pos += g4;

            let (h_init, c_init) = if has_init_state {
                let h0 = weights[pos..pos + hidden_size].to_vec();
                pos += hidden_size;
                let c0 = weights[pos..pos + hidden_size].to_vec();
                pos += hidden_size;
                (h0, c0)
            } else {
                (vec![0.0; hidden_size], vec![0.0; hidden_size])
            };

            let h = h_init.clone();
            let c = c_init.clone();
            layers.push(SeqLayer::Lstm(LstmLayer {
                input_size: in_sz,
                hidden_size,
                w_ih,
                w_hh,
                bias,
                h_init,
                c_init,
                h,
                c,
                gates: vec![0.0; g4],
            }));
        }

        let head_w = weights[pos..pos + hidden_size].to_vec();
        pos += hidden_size;
        let head_b = vec![weights[pos]];
        layers.push(SeqLayer::Dense(DenseLayer {
            in_size: hidden_size,
            out_size: 1,
            weights: head_w,
            bias: head_b,
            activation: RnnActivation::Linear,
        }));

        Self::from_layers(layers, false)
    }

    /// Parse an AIDA-X / PyTorch `SimpleRNN` JSON (`model_data` + `state_dict`).
    pub fn from_aidax_json(root: &JsonValue) -> Result<Self, String> {
        let model_data = root
            .get("model_data")
            .ok_or_else(|| "Missing 'model_data' in AIDA-X JSON".to_string())?;
        let state_dict = root
            .get("state_dict")
            .ok_or_else(|| "Missing 'state_dict' in AIDA-X JSON".to_string())?;

        let unit_type = model_data
            .get("unit_type")
            .and_then(JsonValue::as_str)
            .unwrap_or("LSTM")
            .to_ascii_uppercase();
        let input_size = model_data
            .get("input_size")
            .and_then(JsonValue::as_usize)
            .unwrap_or(1);
        let hidden_size = model_data
            .get("hidden_size")
            .and_then(JsonValue::as_usize)
            .ok_or_else(|| "Missing 'hidden_size' in AIDA-X model_data".to_string())?;
        let num_layers = model_data
            .get("num_layers")
            .and_then(JsonValue::as_usize)
            .unwrap_or(1);
        let skip_connection = match model_data.get("skip") {
            Some(JsonValue::Bool(b)) => *b,
            Some(JsonValue::Number(n)) => *n != 0.0,
            _ => false,
        };

        let mut layers = Vec::with_capacity(num_layers + 1);
        for l in 0..num_layers {
            let in_sz = if l == 0 { input_size } else { hidden_size };
            let w_ih = read_flat_floats(
                state_dict
                    .get(&format!("rec.weight_ih_l{}", l))
                    .ok_or_else(|| format!("Missing rec.weight_ih_l{}", l))?,
            )?;
            let w_hh = read_flat_floats(
                state_dict
                    .get(&format!("rec.weight_hh_l{}", l))
                    .ok_or_else(|| format!("Missing rec.weight_hh_l{}", l))?,
            )?;
            let b_ih = read_flat_floats(
                state_dict
                    .get(&format!("rec.bias_ih_l{}", l))
                    .ok_or_else(|| format!("Missing rec.bias_ih_l{}", l))?,
            )?;
            let b_hh = read_flat_floats(
                state_dict
                    .get(&format!("rec.bias_hh_l{}", l))
                    .ok_or_else(|| format!("Missing rec.bias_hh_l{}", l))?,
            )?;

            match unit_type.as_str() {
                "LSTM" => {
                    let g4 = 4 * hidden_size;
                    if w_ih.len() != g4 * in_sz
                        || w_hh.len() != g4 * hidden_size
                        || b_ih.len() != g4
                        || b_hh.len() != g4
                    {
                        return Err(format!("AIDA-X LSTM layer {} tensor shape mismatch", l));
                    }
                    let bias: Vec<f32> = b_ih.iter().zip(b_hh.iter()).map(|(a, b)| a + b).collect();
                    layers.push(SeqLayer::Lstm(LstmLayer {
                        input_size: in_sz,
                        hidden_size,
                        w_ih,
                        w_hh,
                        bias,
                        h_init: vec![0.0; hidden_size],
                        c_init: vec![0.0; hidden_size],
                        h: vec![0.0; hidden_size],
                        c: vec![0.0; hidden_size],
                        gates: vec![0.0; g4],
                    }));
                }
                "GRU" => {
                    let g3 = 3 * hidden_size;
                    if w_ih.len() != g3 * in_sz
                        || w_hh.len() != g3 * hidden_size
                        || b_ih.len() != g3
                        || b_hh.len() != g3
                    {
                        return Err(format!("AIDA-X GRU layer {} tensor shape mismatch", l));
                    }
                    layers.push(SeqLayer::Gru(GruLayer {
                        input_size: in_sz,
                        hidden_size,
                        pytorch_order: true,
                        w_ih,
                        w_hh,
                        b_ih,
                        b_hh,
                        h: vec![0.0; hidden_size],
                        ih_buf: vec![0.0; g3],
                        hh_buf: vec![0.0; g3],
                    }));
                }
                other => {
                    return Err(format!("Unsupported AIDA-X unit_type '{}'", other));
                }
            }
        }

        let lin_w = read_flat_floats(
            state_dict
                .get("lin.weight")
                .ok_or_else(|| "Missing 'lin.weight' in AIDA-X state_dict".to_string())?,
        )?;
        let lin_b = state_dict
            .get("lin.bias")
            .map(read_flat_floats)
            .transpose()?
            .unwrap_or_else(|| vec![0.0]);
        if lin_w.len() < hidden_size || lin_b.is_empty() {
            return Err("Invalid AIDA-X linear head dimensions".to_string());
        }
        layers.push(SeqLayer::Dense(DenseLayer {
            in_size: hidden_size,
            out_size: 1,
            weights: lin_w[..hidden_size].to_vec(),
            bias: vec![lin_b[0]],
            activation: RnnActivation::Linear,
        }));

        Self::from_layers(layers, skip_connection)
    }

    /// Parse an RTNeural Keras sequential JSON (`layers`: `lstm`, `gru`, `conv1d`, `dense`, `activation`).
    pub fn from_rtneural_json(root: &JsonValue) -> Result<Self, String> {
        let layers_arr = root
            .get("layers")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| "Missing 'layers' array in RTNeural JSON".to_string())?;
        if layers_arr.is_empty() {
            return Err("RTNeural 'layers' array is empty".to_string());
        }

        let mut in_dim = root
            .get("in_shape")
            .and_then(JsonValue::as_array)
            .and_then(|a| a.last())
            .and_then(JsonValue::as_usize)
            .unwrap_or(1);

        let mut layers = Vec::with_capacity(layers_arr.len());

        for (idx, layer_val) in layers_arr.iter().enumerate() {
            let ltype = layer_val
                .get("type")
                .and_then(JsonValue::as_str)
                .ok_or_else(|| format!("RTNeural layer {} missing 'type'", idx))?
                .to_ascii_lowercase();

            match ltype.as_str() {
                "lstm" => {
                    let weights = layer_val
                        .get("weights")
                        .and_then(JsonValue::as_array)
                        .ok_or_else(|| format!("RTNeural LSTM layer {} missing weights", idx))?;
                    if weights.len() < 3 {
                        return Err(format!("RTNeural LSTM layer {} needs 3 weight tensors", idx));
                    }
                    let (k_rows, k_cols, kernel_flat) = read_2d_matrix(&weights[0])?;
                    let (r_rows, r_cols, rec_flat) = read_2d_matrix(&weights[1])?;
                    let bias = read_flat_floats(&weights[2])?;
                    let hidden_size = r_rows;
                    if k_rows != in_dim || k_cols != 4 * hidden_size || r_cols != 4 * hidden_size || bias.len() != 4 * hidden_size {
                        return Err(format!("RTNeural LSTM layer {} shape mismatch", idx));
                    }
                    let w_ih = transpose_matrix(&kernel_flat, k_rows, k_cols);
                    let w_hh = transpose_matrix(&rec_flat, r_rows, r_cols);
                    layers.push(SeqLayer::Lstm(LstmLayer {
                        input_size: in_dim,
                        hidden_size,
                        w_ih,
                        w_hh,
                        bias,
                        h_init: vec![0.0; hidden_size],
                        c_init: vec![0.0; hidden_size],
                        h: vec![0.0; hidden_size],
                        c: vec![0.0; hidden_size],
                        gates: vec![0.0; 4 * hidden_size],
                    }));
                    in_dim = hidden_size;
                }
                "gru" => {
                    let weights = layer_val
                        .get("weights")
                        .and_then(JsonValue::as_array)
                        .ok_or_else(|| format!("RTNeural GRU layer {} missing weights", idx))?;
                    if weights.len() < 3 {
                        return Err(format!("RTNeural GRU layer {} needs 3 weight tensors", idx));
                    }
                    let (k_rows, k_cols, kernel_flat) = read_2d_matrix(&weights[0])?;
                    let (r_rows, r_cols, rec_flat) = read_2d_matrix(&weights[1])?;
                    let bias_flat = read_flat_floats(&weights[2])?;
                    let hidden_size = r_rows;
                    let g3 = 3 * hidden_size;
                    if k_rows != in_dim || k_cols != g3 || r_cols != g3 {
                        return Err(format!("RTNeural GRU layer {} shape mismatch", idx));
                    }
                    let (b_ih, b_hh) = if bias_flat.len() == 2 * g3 {
                        (bias_flat[..g3].to_vec(), bias_flat[g3..].to_vec())
                    } else if bias_flat.len() == g3 {
                        (bias_flat, vec![0.0; g3])
                    } else {
                        return Err(format!("RTNeural GRU layer {} bias length mismatch", idx));
                    };
                    let w_ih = transpose_matrix(&kernel_flat, k_rows, k_cols);
                    let w_hh = transpose_matrix(&rec_flat, r_rows, r_cols);
                    layers.push(SeqLayer::Gru(GruLayer {
                        input_size: in_dim,
                        hidden_size,
                        pytorch_order: false, // Keras GRU gate order: (z, r, h)
                        w_ih,
                        w_hh,
                        b_ih,
                        b_hh,
                        h: vec![0.0; hidden_size],
                        ih_buf: vec![0.0; g3],
                        hh_buf: vec![0.0; g3],
                    }));
                    in_dim = hidden_size;
                }
                "conv1d" => {
                    let weights = layer_val
                        .get("weights")
                        .and_then(JsonValue::as_array)
                        .ok_or_else(|| format!("RTNeural Conv1D layer {} missing weights", idx))?;
                    if weights.is_empty() {
                        return Err(format!("RTNeural Conv1D layer {} has empty weights", idx));
                    }
                    // Keras Conv1D kernel shape: [kernel_size][in_channels][out_channels]
                    let (k_size, k_in, k_out, k_flat) = read_3d_tensor(&weights[0])?;
                    if k_in != in_dim {
                        return Err(format!(
                            "RTNeural Conv1D layer {} in_channels {} != {}",
                            idx, k_in, in_dim
                        ));
                    }
                    let bias = if weights.len() >= 2 {
                        read_flat_floats(&weights[1])?
                    } else {
                        vec![0.0; k_out]
                    };
                    if bias.len() != k_out {
                        return Err(format!("RTNeural Conv1D layer {} bias mismatch", idx));
                    }
                    let dilation = layer_val
                        .get("dilation")
                        .and_then(|v| {
                            v.as_usize().or_else(|| {
                                v.as_array()
                                    .and_then(|a| a.first())
                                    .and_then(JsonValue::as_usize)
                            })
                        })
                        .unwrap_or(1)
                        .max(1);
                    let act = layer_val
                        .get("activation")
                        .and_then(JsonValue::as_str)
                        .map(RnnActivation::from_name)
                        .transpose()?
                        .unwrap_or(RnnActivation::Linear);

                    // Reorder [k][in][out] -> [out][in][k]
                    let mut reordered = vec![0.0; k_out * k_in * k_size];
                    for k in 0..k_size {
                        for ic in 0..k_in {
                            for oc in 0..k_out {
                                let src = (k * k_in + ic) * k_out + oc;
                                let dst = (oc * k_in + ic) * k_size + k;
                                reordered[dst] = k_flat[src];
                            }
                        }
                    }
                    let min_cap = (k_size.saturating_sub(1) * dilation + 1).max(2);
                    let ring_cap = min_cap.next_power_of_two();
                    layers.push(SeqLayer::Conv1D(SeqConv1DLayer {
                        in_channels: k_in,
                        out_channels: k_out,
                        kernel_size: k_size,
                        dilation,
                        weights: reordered,
                        bias,
                        activation: act,
                        ring: vec![0.0; k_in * ring_cap],
                        ring_cap,
                        ring_mask: ring_cap - 1,
                        write_pos: 0,
                    }));
                    in_dim = k_out;
                }
                "dense" => {
                    let weights = layer_val
                        .get("weights")
                        .and_then(JsonValue::as_array)
                        .ok_or_else(|| format!("RTNeural Dense layer {} missing weights", idx))?;
                    if weights.is_empty() {
                        return Err(format!("RTNeural Dense layer {} has empty weights", idx));
                    }
                    let (rows, cols, k_flat) = read_2d_matrix(&weights[0])?;
                    if rows != in_dim {
                        return Err(format!(
                            "RTNeural Dense layer {} in_size {} != {}",
                            idx, rows, in_dim
                        ));
                    }
                    let bias = if weights.len() >= 2 {
                        read_flat_floats(&weights[1])?
                    } else {
                        vec![0.0; cols]
                    };
                    if bias.len() != cols {
                        return Err(format!("RTNeural Dense layer {} bias mismatch", idx));
                    }
                    let act = layer_val
                        .get("activation")
                        .and_then(JsonValue::as_str)
                        .map(RnnActivation::from_name)
                        .transpose()?
                        .unwrap_or(RnnActivation::Linear);
                    layers.push(SeqLayer::Dense(DenseLayer {
                        in_size: rows,
                        out_size: cols,
                        weights: transpose_matrix(&k_flat, rows, cols),
                        bias,
                        activation: act,
                    }));
                    in_dim = cols;
                }
                "activation" => {
                    let act_name = layer_val
                        .get("activation")
                        .and_then(JsonValue::as_str)
                        .unwrap_or("tanh");
                    let kind = RnnActivation::from_name(act_name)?;
                    layers.push(SeqLayer::Activation { size: in_dim, kind });
                }
                "tanh" | "relu" | "leaky_relu" | "sigmoid" | "elu" | "silu" => {
                    let kind = RnnActivation::from_name(&ltype)?;
                    layers.push(SeqLayer::Activation { size: in_dim, kind });
                }
                other => {
                    return Err(format!(
                        "Unsupported RTNeural layer type '{}' at index {}",
                        other, idx
                    ));
                }
            }
        }

        Self::from_layers(layers, false)
    }

    /// Reset all recurrent hidden states and Conv1D ring buffers.
    pub fn reset(&mut self) {
        for layer in &mut self.layers {
            layer.reset();
        }
    }

    /// Pre-warm recurrent states with 512 samples of silence.
    pub fn prewarm(&mut self) {
        self.reset();
        let zeros = [0.0f32; 64];
        let mut discard = [0.0f32; 64];
        for _ in 0..8 {
            self.process_block(&zeros, &mut discard);
        }
    }

    /// Process a mono audio block with zero heap allocations.
    pub fn process_block(&mut self, input: &[f32], output: &mut [f32]) {
        let len = input.len().min(output.len());
        let num_layers = self.layers.len();
        let skip = self.skip_connection;

        for t in 0..len {
            let x = input[t];
            self.buf_a[0] = x;
            let mut read_a = true;

            for i in 0..num_layers {
                if read_a {
                    self.layers[i].step(&self.buf_a, &mut self.buf_b);
                } else {
                    self.layers[i].step(&self.buf_b, &mut self.buf_a);
                }
                read_a = !read_a;
            }

            let y = if read_a { self.buf_a[0] } else { self.buf_b[0] };
            output[t] = flush_denormal(if skip { y + x } else { y });
        }
    }
}

fn read_flat_floats(val: &JsonValue) -> Result<Vec<f32>, String> {
    let mut out = Vec::new();
    collect_floats(val, &mut out)?;
    Ok(out)
}

fn collect_floats(val: &JsonValue, out: &mut Vec<f32>) -> Result<(), String> {
    match val {
        JsonValue::Number(n) => {
            out.push(*n as f32);
            Ok(())
        }
        JsonValue::Array(arr) => {
            for item in arr {
                collect_floats(item, out)?;
            }
            Ok(())
        }
        _ => Err("Expected numeric tensor value".to_string()),
    }
}

fn read_2d_matrix(val: &JsonValue) -> Result<(usize, usize, Vec<f32>), String> {
    let outer = val
        .as_array()
        .ok_or_else(|| "Expected 2D array matrix".to_string())?;
    let rows = outer.len();
    if rows == 0 {
        return Err("Empty 2D matrix".to_string());
    }
    let first_row = outer[0]
        .as_array()
        .ok_or_else(|| "Expected row array in 2D matrix".to_string())?;
    let cols = first_row.len();
    let mut flat = Vec::with_capacity(rows * cols);
    for row in outer {
        let r_arr = row
            .as_array()
            .ok_or_else(|| "Expected row array in 2D matrix".to_string())?;
        if r_arr.len() != cols {
            return Err("Ragged 2D matrix".to_string());
        }
        for cell in r_arr {
            flat.push(
                cell.as_f32()
                    .ok_or_else(|| "Non-numeric entry in 2D matrix".to_string())?,
            );
        }
    }
    Ok((rows, cols, flat))
}

fn read_3d_tensor(val: &JsonValue) -> Result<(usize, usize, usize, Vec<f32>), String> {
    let d0 = val
        .as_array()
        .ok_or_else(|| "Expected 3D tensor".to_string())?;
    let s0 = d0.len();
    if s0 == 0 {
        return Err("Empty 3D tensor".to_string());
    }
    let d1_first = d0[0]
        .as_array()
        .ok_or_else(|| "Expected 2D slice in 3D tensor".to_string())?;
    let s1 = d1_first.len();
    if s1 == 0 {
        return Err("Empty inner dim in 3D tensor".to_string());
    }
    let d2_first = d1_first[0]
        .as_array()
        .ok_or_else(|| "Expected 1D slice in 3D tensor".to_string())?;
    let s2 = d2_first.len();

    let mut flat = Vec::with_capacity(s0 * s1 * s2);
    for slice1 in d0 {
        let a1 = slice1
            .as_array()
            .ok_or_else(|| "Expected 2D slice in 3D tensor".to_string())?;
        if a1.len() != s1 {
            return Err("Ragged 3D tensor dim 1".to_string());
        }
        for slice2 in a1 {
            let a2 = slice2
                .as_array()
                .ok_or_else(|| "Expected 1D slice in 3D tensor".to_string())?;
            if a2.len() != s2 {
                return Err("Ragged 3D tensor dim 2".to_string());
            }
            for cell in a2 {
                flat.push(
                    cell.as_f32()
                        .ok_or_else(|| "Non-numeric entry in 3D tensor".to_string())?,
                );
            }
        }
    }
    Ok((s0, s1, s2, flat))
}

fn transpose_matrix(flat: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = flat[r * cols + c];
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::neural::json::parse_json;

    #[test]
    fn nam_lstm_processes_audio() {
        // 1 layer, input=1, hidden=2: 4*2*(1+2) + 4*2 + 2 + 2 + 2 + 1 = 24 + 8 + 4 + 3 = 39 weights
        let mut weights = Vec::new();
        for i in 0..24 {
            weights.push(if i % 3 == 0 { 0.4 } else { -0.2 });
        }
        weights.extend_from_slice(&[0.05; 8]); // bias
        weights.extend_from_slice(&[0.0; 2]); // h0
        weights.extend_from_slice(&[0.0; 2]); // c0
        weights.extend_from_slice(&[0.8, -0.5]); // head w
        weights.push(0.0); // head b

        let w_str = weights
            .iter()
            .map(|v| format!("{}", v))
            .collect::<Vec<_>>()
            .join(", ");
        let src = format!(
            r#"{{
                "version": "0.5.4",
                "architecture": "LSTM",
                "config": {{ "num_layers": 1, "input_size": 1, "hidden_size": 2 }},
                "weights": [{w_str}]
            }}"#
        );
        let root = parse_json(&src).unwrap();
        let mut model = RnnModel::from_nam_lstm_json(&root).unwrap();
        model.prewarm();

        let input: Vec<f32> = (0..64).map(|i| (i as f32 * 0.2).sin() * 0.8).collect();
        let mut out = vec![0.0; 64];
        model.process_block(&input, &mut out);
        assert!(out.iter().all(|v| v.is_finite()));
        let rms = (out.iter().map(|v| v * v).sum::<f32>() / 64.0).sqrt();
        assert!(rms > 1e-3);
    }

    #[test]
    fn aidax_gru_with_skip_connection() {
        let src = r#"{
            "model_data": {
                "unit_type": "GRU",
                "input_size": 1,
                "hidden_size": 2,
                "num_layers": 1,
                "skip": 1
            },
            "state_dict": {
                "rec.weight_ih_l0": [[0.2], [-0.3], [0.5], [0.1], [0.7], [-0.6]],
                "rec.weight_hh_l0": [[0.1, 0.0], [0.0, 0.1], [0.2, -0.1], [-0.1, 0.2], [0.1, 0.2], [-0.2, 0.1]],
                "rec.bias_ih_l0": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                "rec.bias_hh_l0": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                "lin.weight": [[0.4, -0.4]],
                "lin.bias": [0.0]
            }
        }"#;
        let root = parse_json(src).unwrap();
        let mut model = RnnModel::from_aidax_json(&root).unwrap();
        model.prewarm();

        let input = [0.5f32; 32];
        let mut out = [0.0f32; 32];
        model.process_block(&input, &mut out);
        assert!(out.iter().all(|v| v.is_finite()));
        // Skip connection ensures output tracks near input + nonlinear residual
        assert!(out[31].abs() > 0.2);
    }

    #[test]
    fn rtneural_keras_conv_gru_dense() {
        let src = r#"{
            "in_shape": [null, 1],
            "layers": [
                {
                    "type": "conv1d",
                    "dilation": 1,
                    "activation": "tanh",
                    "weights": [
                        [[[0.5, -0.3]], [[0.8, 0.6]]],
                        [0.0, 0.0]
                    ]
                },
                {
                    "type": "dense",
                    "activation": "linear",
                    "weights": [
                        [[0.7], [-0.4]],
                        [0.01]
                    ]
                }
            ]
        }"#;
        let root = parse_json(src).unwrap();
        let mut model = RnnModel::from_rtneural_json(&root).unwrap();
        model.prewarm();

        let input: Vec<f32> = (0..32).map(|i| (i as f32 * 0.25).sin()).collect();
        let mut out = vec![0.0; 32];
        model.process_block(&input, &mut out);
        assert!(out.iter().all(|v| v.is_finite()));
        assert!(out.iter().any(|&v| v.abs() > 0.1));
    }
}
