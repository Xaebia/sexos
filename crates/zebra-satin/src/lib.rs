// SPDX-License-Identifier: GPL-3.0-only
//! Zebra's passes on an NVIDIA Ampere GPU: Satin (driver core) runs the Vulkan compute
//! kernels of xirtus/zebra `kernels/vulkan`, compiled here by Bobbin. The [`Platform`]
//! gives the queue and memory: on the x17's RTX 3070 an NVK v3 session of `sexgpu-nv`
//! (`apps/zebra`), in the tests Satin's simulated GA104.
//!
//! Layout. Weights, norms, activations, code and the f16 KV cache live in VRAM; the CPU
//! reaches only two small host regions: the device's own (root tables, QMDs,
//! push words, `x` in and logits out) and a 16 MiB staging area for uploads and KV
//! read-backs, both moved by `copy.comp`. Where the platform's drive can write memory
//! the GPU reaches ([`Platform::direct`]), the matrices never pass the CPU: `sex-elope`
//! brings the file's blocks into VRAM as they lie in the file and the GPU checks them.
//!
//! One token per pass: rms_norm, Q/K/V matvecs (+bias), Q/K norm, RoPE, KV store,
//! attention, output matvec + residual, rms_norm, gate/up matvecs, SiLU*up, down
//! matvec + residual; then the final norm and the output layer when logits are wanted.
//! The matvecs dequantise in f32 (Q4_K, Q6_K), so the CPU's `--exact` mode is the
//! reference. Dense llama/qwen2/qwen3 models with Q4_K/Q6_K matrices or `zebra import`'s MLX layouts (A4_64, Affine); anything else
//! stays on the CPU.
#![forbid(unsafe_code)]

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, OnceLock};

pub mod elope_loader;
pub mod prefill;

use elope_loader::{ElopeChunkSize, ElopeLoadStats, ElopeWeightLoader};
use prefill::{DispatchStats, PrefillConfig, PrefillPlanner};
use sex_elope::{Elope, Source, BLOCK};
use sex_satin::device::{Buffer, Commands, Device, Pipeline, Queue};
use zebra::model::{Accel, Ffn, GreedyBatchOutcome, Model, StepTiming, GREEDY_BATCH};
use zebra::ops::{Mat, RopeKind};
use zebra::quant::GgmlType;
use zebra_cli::{GpuBackend, ModelFile};

const PAGE: u64 = 4096;
/// Most positions a sequence holds. The KV cache is sized once, at load: the longest
/// power of two up to this (and the model's own) that fits next to the weights in
/// the platform's VRAM (`Platform::vram_bytes`), at least `MIN_CTX`.
const MAX_CTX: usize = 8192;
const MIN_CTX: usize = 512;
/// Most tokens one `run` takes (they still go one pass each).
const BATCH: usize = 64;
const MAX_SM_COUNT: u32 = 40;
/// VRAM for the kernels' code.
const CODE_BYTES: u64 = 256 << 10;
/// Maximum queued `copy.comp` dispatches per staging flush (keeps device transient heap bounded).
const MAX_PENDING_COPIES: usize = 64;
/// Staging conversion chunk size in u32 words (16 KiB, stays L1-cache resident).
const STAGE_SCRATCH_WORDS: usize = 4096;

macro_rules! spv {
    ($n:literal) => {
        include_bytes!(concat!("../../../crates/sex-satin/tests/zebra/", $n, ".spv"))
    };
}

/// GPU memory: `va..va + bytes`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Region {
    pub va: u64,
    pub bytes: u64,
}

/// What a GPU gives the back end: one queue (CPU reads and writes reach its host
/// memory) plus memory, all at fixed GPU addresses.
pub trait Platform: Queue + Send + 'static {
    /// `pages` of zeroed host memory the GPU reads and writes (and `Queue` reaches).
    fn sysmem(&mut self, pages: u64) -> Result<Region, String>;
    /// `pages` of device memory (only the GPU reaches it).
    fn vram(&mut self, pages: u64) -> Result<Region, String>;
    /// Pages of host memory for the device's own use (root tables, push words,
    /// `x` in, logits out) and for staging uploads.
    fn sizes(&self) -> (u64, u64) {
        (2 * 4096, 4096)
    }
    /// The model file `path` as the drive hands it to the GPU, where it can. `None`: the
    /// weights go through the CPU and the staging area.
    fn direct(&mut self, _path: &str) -> Result<Option<Direct>, String> {
        Ok(None)
    }
    /// A line for the log (the x17 records it).
    fn log(&self, line: &str) {
        eprintln!("{line}");
    }
    /// Milliseconds, for the load time.
    fn now_ms(&self) -> u64 {
        0
    }
    /// Nanoseconds, for per-step decode timings (`StepTiming`).
    fn now_ns(&self) -> u64 {
        self.now_ms().saturating_mul(1_000_000)
    }
    /// Memory pieces held (pins, VRAM allocations), for the log.
    fn pieces(&self) -> usize {
        0
    }
    /// Device memory this program may take in all (weights, activations, KV cache).
    fn vram_bytes(&self) -> u64 {
        2 << 30
    }
    /// Whether this platform supports `sex-elope` direct drive-to-GPU transfers.
    fn supports_elope(&self) -> bool {
        false
    }
}

/// A file that the drive reads into `slots`: equal pieces of host memory (`sysmem`), whole
/// blocks each. After the load the first one is the staging area.
pub struct Direct {
    pub slots: Vec<Region>,
    pub source: Box<dyn Source>,
}

/// A part of the model file that goes to VRAM as it is: whole blocks from `offset`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Span {
    offset: u64,
    bytes: u64,
}

/// Unwanted bytes between two matrices that are cheaper to load than to leave out.
const SPAN_GAP: u64 = 1 << 20;

/// The parts of `file` that hold `mats`, and where each matrix starts in the file. `None`
/// if a matrix is not a slice of the file at an address a shader can bind.
fn spans(mats: &[&Mat<'_>], file: &ModelFile<'_>) -> Option<(Vec<Span>, Vec<u64>)> {
    let len = file.bytes.len() as u64;
    let starts = mats
        .iter()
        .map(|m| file.offset(m.data).filter(|at| at % 16 == 0).map(|at| at as u64))
        .collect::<Option<Vec<u64>>>()?;
    let mut parts: Vec<(u64, u64)> = mats
        .iter()
        .zip(&starts)
        .map(|(m, &at)| {
            let start = (at / BLOCK) * BLOCK;
            let raw_end = at.checked_add(m.data.len() as u64)?;
            let aligned_end = raw_end
                .checked_next_multiple_of(BLOCK)
                .unwrap_or(len)
                .min(len);
            if aligned_end < start {
                return None;
            }
            Some((start, aligned_end))
        })
        .collect::<Option<Vec<(u64, u64)>>>()?;
    parts.sort_unstable();
    let mut out: Vec<Span> = Vec::with_capacity(parts.len());
    for (start, end) in parts {
        match out.last_mut() {
            Some(s) if start <= s.offset.saturating_add(s.bytes).saturating_add(SPAN_GAP) => {
                s.bytes = s.bytes.max(end.saturating_sub(s.offset));
            }
            _ => out.push(Span {
                offset: start,
                bytes: end - start,
            }),
        }
    }
    Some((out, starts))
}

fn round_checked(bytes: u64) -> Result<u64, String> {
    bytes
        .checked_add(255)
        .map(|v| v & !255)
        .ok_or_else(|| "VRAM size rounding overflow".to_string())
}

// --- Process-wide compiled Bobbin shader cache ---

#[derive(Clone, Copy)]
enum ShaderId {
    RmsNorm = 0,
    MatvecQ4k = 1,
    MatvecQ6k = 2,
    MatvecA4 = 3,
    MatvecAffine = 4,
    Rope = 5,
    KvStore = 6,
    Attention = 7,
    SiluMul = 8,
    Add = 9,
    Copy = 10,
    Argmax = 11,
    EmbedRow = 12,
}

const SHADER_COUNT: usize = 13;

impl ShaderId {
    fn spec(self) -> (&'static str, &'static [u8]) {
        match self {
            Self::RmsNorm => ("rms_norm", spv!("rms_norm")),
            Self::MatvecQ4k => ("matvec_q4k", spv!("matvec_q4k")),
            Self::MatvecQ6k => ("matvec_q6k", spv!("matvec_q6k")),
            Self::MatvecA4 => ("matvec_a4", spv!("matvec_a4")),
            Self::MatvecAffine => ("matvec_affine", spv!("matvec_affine")),
            Self::Rope => ("rope", spv!("rope")),
            Self::KvStore => ("kv_store", spv!("kv_store")),
            Self::Attention => ("attention", spv!("attention")),
            Self::SiluMul => ("silu_mul", spv!("silu_mul")),
            Self::Add => ("add", spv!("add")),
            Self::Copy => ("copy", spv!("copy")),
            Self::Argmax => ("argmax", spv!("argmax")),
            Self::EmbedRow => ("embed_row", spv!("embed_row")),
        }
    }
}

struct CachedKernel {
    bytes: Vec<u8>,
    regs: u32,
    local_size: [u32; 3],
    bindings: Vec<u32>,
    sets: Vec<(u32, u32, u32)>,
    images: Vec<sex_bobbin::ImageSlot>,
    pairs: Vec<sex_bobbin::ImagePair>,
    push_bytes: u32,
    shared_bytes: u32,
    barriers: u32,
    stage: sex_bobbin::Stage,
    io: sex_bobbin::graphics::Io,
    header: [u32; sex_bobbin::graphics::HEADER_WORDS],
    local_bytes: u32,
}

impl CachedKernel {
    fn from_kernel(k: sex_bobbin::Kernel) -> Self {
        Self {
            bytes: k.bytes,
            regs: k.regs,
            local_size: k.local_size,
            bindings: k.bindings,
            sets: k.sets,
            images: k.images,
            pairs: k.pairs,
            push_bytes: k.push_bytes,
            shared_bytes: k.shared_bytes,
            barriers: k.barriers,
            stage: k.stage,
            io: k.io,
            header: k.header,
            local_bytes: k.local_bytes,
        }
    }

    fn to_kernel(&self) -> sex_bobbin::Kernel {
        sex_bobbin::Kernel {
            code: Vec::new(),
            bytes: self.bytes.clone(),
            regs: self.regs,
            local_size: self.local_size,
            bindings: self.bindings.clone(),
            sets: self.sets.clone(),
            images: self.images.clone(),
            pairs: self.pairs.clone(),
            push_bytes: self.push_bytes,
            shared_bytes: self.shared_bytes,
            barriers: self.barriers,
            stage: self.stage,
            io: self.io.clone(),
            header: self.header,
            local_bytes: self.local_bytes,
        }
    }
}

fn cached_pipeline<P: Platform>(dev: &mut Device<P>, id: ShaderId) -> Result<Pipeline, String> {
    static CACHE: [OnceLock<Result<CachedKernel, String>>; SHADER_COUNT] = [
        OnceLock::new(),
        OnceLock::new(),
        OnceLock::new(),
        OnceLock::new(),
        OnceLock::new(),
        OnceLock::new(),
        OnceLock::new(),
        OnceLock::new(),
        OnceLock::new(),
        OnceLock::new(),
        OnceLock::new(),
        OnceLock::new(),
        OnceLock::new(),
    ];
    let (name, bytes) = id.spec();
    let entry = CACHE[id as usize].get_or_init(|| {
        let words =
            sex_bobbin::spirv::words_from_bytes(bytes).ok_or_else(|| format!("{name}: SPIR-V"))?;
        let opts = sex_bobbin::Options {
            ray_cores: true,
            ..Default::default()
        };
        let kernel =
            sex_bobbin::compile_with(&words, &opts).map_err(|x| format!("{name}: {x:?}"))?;
        Ok(CachedKernel::from_kernel(kernel))
    });
    let kernel = match entry {
        Ok(cached) => cached.to_kernel(),
        Err(msg) => return Err(msg.clone()),
    };
    dev.pipeline_from(kernel)
        .map_err(|x| format!("{name}: {x:?}"))
}

struct Pipes {
    rms_norm: Pipeline,
    q4k: Option<Pipeline>,
    q6k: Option<Pipeline>,
    a4: Option<Pipeline>,
    affine: Option<Pipeline>,
    rope: Pipeline,
    kv_store: Pipeline,
    attention: Pipeline,
    silu_mul: Pipeline,
    add: Pipeline,
    copy: Pipeline,
    argmax: Option<Pipeline>,
    embed_row: Option<Pipeline>,
}

#[derive(Clone, Copy)]
struct EmbedSpec {
    buf: Buffer,
    kind: u32,
    bits: u32,
    group: u32,
    head: u32,
    scale_bits: u32,
}

#[derive(Clone, Copy)]
struct Wt {
    buf: Buffer,
    ty: GgmlType,
    cols: u32,
    rows: u32,
    groups: [u32; 3],
}

struct LayerW {
    attn_norm: Buffer,
    wq: Wt,
    wk: Wt,
    wv: Wt,
    wo: Wt,
    bq: Option<Buffer>,
    bk: Option<Buffer>,
    bv: Option<Buffer>,
    q_norm: Option<Buffer>,
    k_norm: Option<Buffer>,
    ffn_norm: Buffer,
    gate: Wt,
    up: Wt,
    down: Wt,
}

struct Acts {
    x: Buffer,
    xb: Buffer,
    xb2: Buffer,
    q: Buffer,
    k: Buffer,
    v: Buffer,
    att: Buffer,
    hb: Buffer,
    hb2: Buffer,
    sc: Buffer,
    logits: Buffer,
    kc: Buffer,
    vc: Buffer,
    /// Host side: batched token embeddings in (`x_in_cap` slots), logits out (`logits_cap` slots).
    x_in: Buffer,
    x_in_stride: usize,
    x_in_cap: usize,
    logits_out: Buffer,
    logits_stride: usize,
    logits_cap: usize,
    /// Host side: current token id for `embed_row` / `argmax`, and batched greedy ids out.
    tok_cur: Buffer,
    tok_out: Buffer,
}

struct Shape {
    dim: usize,
    layers: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    q_dim: usize,
    kvd: usize,
    kv_group: u32,
    ff: usize,
    vocab: usize,
    rope_dim: usize,
    rope_mode: u32,
    eps_bits: u32,
    scale_bits: u32,
    q_rope_groups: [u32; 3],
    k_rope_groups: [u32; 3],
    kv_store_groups: [u32; 3],
    silu_groups: [u32; 3],
    dim_add_groups: [u32; 3],
    q_add_groups: [u32; 3],
    k_add_groups: [u32; 3],
    embed_groups: [u32; 3],
}

impl Shape {
    fn kvd(&self) -> usize {
        self.kvd
    }
}

/// Everything but the device, so a recording can borrow both.
struct St {
    pipes: Pipes,
    staging: Region,
    layers: Vec<LayerW>,
    out_norm: Buffer,
    output: Wt,
    embed: Option<EmbedSpec>,
    freqs: Buffer,
    acts: Acts,
    shape: Shape,
    prefill_heap_budget: u64,
    dispatches_per_tok: usize,
}

struct Inner<P: Platform> {
    dev: Device<P>,
    st: St,
    /// A sequence holds the KV cache.
    busy: bool,
    /// Positions run and milliseconds spent since the last rate line.
    rate: (usize, u64),
    /// Opt-in per-step timing breakdown for the active sequence.
    timing_on: bool,
    timing: StepTiming,
    /// Reusable host staging vectors (zero per-token / per-chunk / per-KV-save heap allocs).
    x_scratch: Vec<u32>,
    logits_scratch: Vec<u32>,
    kv_scratch: Vec<u32>,
    dispatch_stats: DispatchStats,
    elope_stats: ElopeLoadStats,
}

/// Positions between `[zebra.gpu] rate` lines.
const RATE_EVERY: usize = 16;

impl<P: Platform> Inner<P> {
    fn count(&mut self, positions: usize, ms: u64) {
        self.rate.0 = self.rate.0.saturating_add(positions);
        self.rate.1 = self.rate.1.saturating_add(ms);
        if self.rate.0 >= RATE_EVERY {
            self.flush_rate();
        }
    }
    fn flush_rate(&mut self) {
        let (n, ms) = core::mem::take(&mut self.rate);
        if n > 0 {
            let per_s = (n as u64).saturating_mul(1000) / ms.max(1);
            self.dev
                .queue
                .log(&format!("[zebra.gpu] rate positions={n} ms={ms} per_s={per_s}"));
        }
    }
}

/// A bump allocator over one VRAM region.
struct Vram {
    region: Region,
    used: u64,
}

impl Vram {
    fn take(&mut self, bytes: usize) -> Result<Buffer, String> {
        let bytes = (bytes as u64)
            .max(4)
            .checked_next_multiple_of(4)
            .ok_or_else(|| "VRAM allocation size overflow".to_string())?;
        let at = self
            .used
            .checked_add(255)
            .map(|v| v & !255)
            .ok_or_else(|| "VRAM offset overflow".to_string())?;
        let end = at
            .checked_add(bytes)
            .ok_or_else(|| "VRAM allocation end overflow".to_string())?;
        if end > self.region.bytes {
            return Err(format!("VRAM plan short: {} of {} bytes", end, self.region.bytes));
        }
        let va = self
            .region
            .va
            .checked_add(at)
            .ok_or_else(|| "VRAM VA overflow".to_string())?;
        self.used = end;
        Ok(Buffer { va, bytes })
    }
}

fn e<T: core::fmt::Debug>(what: &str) -> impl FnOnce(T) -> String + '_ {
    move |x| format!("{what}: {x:?}")
}

#[inline]
fn groups(n: usize, per: usize) -> [u32; 3] {
    [n.div_ceil(per) as u32, 1, 1]
}

#[inline]
fn finite_f32_to_bits(v: f32) -> u32 {
    if v.is_finite() {
        v.to_bits()
    } else {
        0
    }
}

#[inline]
fn finite_bits_to_f32(w: u32) -> f32 {
    let v = f32::from_bits(w);
    if v.is_finite() {
        v
    } else {
        0.0
    }
}

impl St {
    fn copy<P: Platform>(
        &self,
        c: &mut Commands,
        dev: &mut Device<P>,
        dst: Buffer,
        src: Buffer,
        words: usize,
    ) -> Result<(), String> {
        let w = u32::try_from(words).map_err(|_| "copy word count u32 overflow".to_string())?;
        c.dispatch(dev, &self.pipes.copy, &[&dst, &src], &[w], groups(words, 256))
            .map_err(e("copy"))
    }

    fn matvec<P: Platform>(
        &self,
        c: &mut Commands,
        dev: &mut Device<P>,
        w: &Wt,
        x: &Buffer,
        y: &Buffer,
    ) -> Result<(), String> {
        let p = match w.ty {
            GgmlType::Q4_K => self
                .pipes
                .q4k
                .as_ref()
                .ok_or_else(|| "matvec_q4k pipeline missing".to_string())?,
            GgmlType::Q6_K => self
                .pipes
                .q6k
                .as_ref()
                .ok_or_else(|| "matvec_q6k pipeline missing".to_string())?,
            GgmlType::A4_64 => self
                .pipes
                .a4
                .as_ref()
                .ok_or_else(|| "matvec_a4 pipeline missing".to_string())?,
            GgmlType::Affine(a) => {
                let p = self
                    .pipes
                    .affine
                    .as_ref()
                    .ok_or_else(|| "matvec_affine pipeline missing".to_string())?;
                let push = [w.cols, w.rows, a.bits as u32, a.group as u32, a.head as u32];
                return c
                    .dispatch(dev, p, &[&w.buf, x, y], &push, w.groups)
                    .map_err(e("matvec"));
            }
            t => return Err(format!("matvec {t:?}")),
        };
        c.dispatch(dev, p, &[&w.buf, x, y], &[w.cols, w.rows], w.groups)
            .map_err(e("matvec"))
    }

    fn norm<P: Platform>(
        &self,
        c: &mut Commands,
        dev: &mut Device<P>,
        x: &Buffer,
        w: &Buffer,
        y: &Buffer,
        n: usize,
        vectors: usize,
    ) -> Result<(), String> {
        let push = [n as u32, self.shape.eps_bits];
        c.dispatch(dev, &self.pipes.rms_norm, &[x, w, y], &push, [vectors as u32, 1, 1])
            .map_err(e("rms_norm"))
    }

    fn add<P: Platform>(
        &self,
        c: &mut Commands,
        dev: &mut Device<P>,
        y: &Buffer,
        x: &Buffer,
        n: usize,
        g: [u32; 3],
    ) -> Result<(), String> {
        c.dispatch(dev, &self.pipes.add, &[y, x], &[n as u32], g)
            .map_err(e("add"))
    }

    /// Records the transformer layers (from `a.x` onward) at `pos`; with `logits` runs
    /// the final norm and output projection into `a.logits` (without copying out).
    fn record_body<P: Platform>(
        &self,
        c: &mut Commands,
        dev: &mut Device<P>,
        pos: usize,
        ctx: usize,
        logits: bool,
    ) -> Result<(), String> {
        if pos >= ctx {
            return Err(format!("position {pos} out of bounds for context {ctx}"));
        }
        let s = &self.shape;
        let a = &self.acts;
        let (hd, kvd) = (s.head_dim, s.kvd);
        let layer_kv_stride = ctx
            .checked_mul(kvd)
            .and_then(|v| u32::try_from(v).ok())
            .ok_or_else(|| "KV layer stride u32 overflow".to_string())?;
        let pos_kvd = pos
            .checked_mul(kvd)
            .and_then(|v| u32::try_from(v).ok())
            .ok_or_else(|| "KV position offset u32 overflow".to_string())?;
        let pos_u32 = pos as u32;
        let attend_len = (pos + 1) as u32;
        let ctx_u32 = ctx as u32;
        let rope_q_push = [s.heads as u32, hd as u32, s.rope_dim as u32, pos_u32, s.rope_mode];
        let rope_k_push = [s.kv_heads as u32, hd as u32, s.rope_dim as u32, pos_u32, s.rope_mode];

        for (li, l) in self.layers.iter().enumerate() {
            self.norm(c, dev, &a.x, &l.attn_norm, &a.xb, s.dim, 1)?;
            self.matvec(c, dev, &l.wq, &a.xb, &a.q)?;
            self.matvec(c, dev, &l.wk, &a.xb, &a.k)?;
            self.matvec(c, dev, &l.wv, &a.xb, &a.v)?;
            if let Some(b) = &l.bq {
                self.add(c, dev, &a.q, b, s.q_dim, s.q_add_groups)?;
            }
            if let Some(b) = &l.bk {
                self.add(c, dev, &a.k, b, kvd, s.k_add_groups)?;
            }
            if let Some(b) = &l.bv {
                self.add(c, dev, &a.v, b, kvd, s.k_add_groups)?;
            }
            if let Some(w) = &l.q_norm {
                self.norm(c, dev, &a.q, w, &a.q, hd, s.heads)?;
            }
            if let Some(w) = &l.k_norm {
                self.norm(c, dev, &a.k, w, &a.k, hd, s.kv_heads)?;
            }
            c.dispatch(dev, &self.pipes.rope, &[&a.q, &self.freqs], &rope_q_push, s.q_rope_groups)
                .map_err(e("rope"))?;
            c.dispatch(dev, &self.pipes.rope, &[&a.k, &self.freqs], &rope_k_push, s.k_rope_groups)
                .map_err(e("rope"))?;
            let base = (li as u32)
                .checked_mul(layer_kv_stride)
                .ok_or_else(|| "KV layer base u32 overflow".to_string())?;
            let kv_slot = base
                .checked_add(pos_kvd)
                .ok_or_else(|| "KV write offset u32 overflow".to_string())?;
            c.dispatch(
                dev,
                &self.pipes.kv_store,
                &[&a.k, &a.v, &a.kc, &a.vc],
                &[kvd as u32, kv_slot],
                s.kv_store_groups,
            )
            .map_err(e("kv_store"))?;
            let attn_push = [
                hd as u32,
                s.kv_group,
                kvd as u32,
                attend_len,
                ctx_u32,
                s.scale_bits,
                base,
            ];
            c.dispatch(
                dev,
                &self.pipes.attention,
                &[&a.q, &a.kc, &a.vc, &a.sc, &a.att],
                &attn_push,
                [s.heads as u32, 1, 1],
            )
            .map_err(e("attention"))?;
            self.matvec(c, dev, &l.wo, &a.att, &a.xb2)?;
            self.add(c, dev, &a.x, &a.xb2, s.dim, s.dim_add_groups)?;
            self.norm(c, dev, &a.x, &l.ffn_norm, &a.xb, s.dim, 1)?;
            self.matvec(c, dev, &l.gate, &a.xb, &a.hb)?;
            self.matvec(c, dev, &l.up, &a.xb, &a.hb2)?;
            c.dispatch(
                dev,
                &self.pipes.silu_mul,
                &[&a.hb, &a.hb2],
                &[s.ff as u32],
                s.silu_groups,
            )
            .map_err(e("silu_mul"))?;
            self.matvec(c, dev, &l.down, &a.hb, &a.xb2)?;
            self.add(c, dev, &a.x, &a.xb2, s.dim, s.dim_add_groups)?;
        }
        if logits {
            self.norm(c, dev, &a.x, &self.out_norm, &a.xb, s.dim, 1)?;
            self.matvec(c, dev, &self.output, &a.xb, &a.logits)?;
        }
        Ok(())
    }

    /// Records one token's pass at `pos` into `c`, reading from `x_in` slot `x_slot`
    /// and optionally writing logits to `logits_out` slot `logits_slot`.
    fn record_token_into<P: Platform>(
        &self,
        c: &mut Commands,
        dev: &mut Device<P>,
        pos: usize,
        ctx: usize,
        x_slot: usize,
        logits_slot: Option<usize>,
    ) -> Result<(), String> {
        let s = &self.shape;
        let a = &self.acts;
        if x_slot >= a.x_in_cap {
            return Err(format!("x_in slot {x_slot} out of bounds (cap {})", a.x_in_cap));
        }
        let x_src = Buffer {
            va: a.x_in.va + (x_slot * a.x_in_stride) as u64,
            bytes: (s.dim * 4) as u64,
        };
        self.copy(c, dev, a.x, x_src, s.dim)?;
        self.record_body(c, dev, pos, ctx, logits_slot.is_some())?;
        if let Some(l_slot) = logits_slot {
            if l_slot >= a.logits_cap {
                return Err(format!("logits_out slot {l_slot} out of bounds (cap {})", a.logits_cap));
            }
            let l_dst = Buffer {
                va: a.logits_out.va + (l_slot * a.logits_stride) as u64,
                bytes: (s.vocab * 4) as u64,
            };
            self.copy(c, dev, l_dst, a.logits, s.vocab)?;
        }
        Ok(())
    }

    /// Records one token's pass at `pos` (embedding already in `x_in`); with `logits`
    /// the output layer too, its result copied to `logits_out`.
    fn record<P: Platform>(
        &self,
        dev: &mut Device<P>,
        pos: usize,
        ctx: usize,
        logits: bool,
    ) -> Result<Commands, String> {
        let mut c = dev.commands();
        self.record_token_into(&mut c, dev, pos, ctx, 0, if logits { Some(0) } else { None })?;
        Ok(c)
    }

    /// Records `steps` chained greedy decode steps starting at `pos` into one command
    /// buffer: `embed_row(tok_cur[0])` -> layers -> `argmax` -> `tok_cur[0], tok_out[step]`.
    fn record_greedy_batch<P: Platform>(
        &self,
        dev: &mut Device<P>,
        emb: EmbedSpec,
        pos: usize,
        ctx: usize,
        steps: usize,
    ) -> Result<Commands, String> {
        let embed_row = self
            .pipes
            .embed_row
            .as_ref()
            .ok_or_else(|| "embed_row pipeline missing".to_string())?;
        let argmax = self
            .pipes
            .argmax
            .as_ref()
            .ok_or_else(|| "argmax pipeline missing".to_string())?;
        let s = &self.shape;
        let a = &self.acts;
        let mut c = dev.commands();
        let embed_push = [
            s.dim as u32,
            emb.kind,
            emb.bits,
            emb.group,
            emb.head,
            emb.scale_bits,
        ];
        for step in 0..steps {
            c.dispatch(
                dev,
                embed_row,
                &[&emb.buf, &a.tok_cur, &a.x],
                &embed_push,
                s.embed_groups,
            )
            .map_err(e("embed_row"))?;
            self.record_body(&mut c, dev, pos + step, ctx, true)?;
            let argmax_push = [s.vocab as u32, step as u32];
            c.dispatch(
                dev,
                argmax,
                &[&a.logits, &a.tok_cur, &a.tok_out],
                &argmax_push,
                [1, 1, 1],
            )
            .map_err(e("argmax"))?;
        }
        Ok(c)
    }
}

impl<P: Platform> Inner<P> {
    fn pass(
        &mut self,
        pos: usize,
        ctx: usize,
        x: &[f32],
        out: Option<&mut [f32]>,
    ) -> Result<(), String> {
        let Inner {
            dev,
            st,
            timing_on,
            timing,
            x_scratch,
            logits_scratch,
            dispatch_stats,
            ..
        } = self;
        let dim = st.shape.dim;
        if x.len() < dim {
            return Err(format!("input embedding short: got {}, need {dim}", x.len()));
        }
        x_scratch.clear();
        x_scratch.extend(x[..dim].iter().map(|&v| finite_f32_to_bits(v)));

        let t0 = if *timing_on { dev.queue.now_ns() } else { 0 };
        dev.write(&st.acts.x_in, 0, x_scratch).map_err(e("x_in"))?;
        let c = st.record(dev, pos, ctx, out.is_some())?;
        let flight = dev.start(c).map_err(e("submit"))?;
        let t1 = if *timing_on { dev.queue.now_ns() } else { 0 };
        dev.finish(flight).map_err(e("wait"))?;
        let t2 = if *timing_on { dev.queue.now_ns() } else { 0 };
        if let Some(out) = out {
            let vocab = st.shape.vocab;
            logits_scratch.resize(vocab, 0u32);
            dev.read(&st.acts.logits_out, 0, &mut logits_scratch[..vocab])
                .map_err(e("logits"))?;
            for (o, &w) in out.iter_mut().zip(&logits_scratch[..vocab]) {
                *o = finite_bits_to_f32(w);
            }
        }
        if *timing_on {
            let t3 = dev.queue.now_ns();
            timing.add(StepTiming {
                submit_ns: t1.saturating_sub(t0),
                kernel_ns: 0,
                wait_ns: t2.saturating_sub(t1),
                sample_ns: t3.saturating_sub(t2),
                tokens: 1,
                batches: 1,
            });
        }
        dispatch_stats.record(1, 1, true);
        Ok(())
    }

    fn pass_batched(
        &mut self,
        pos: usize,
        ctx: usize,
        x: &[f32],
        mut all: Option<&mut [f32]>,
        mut last: Option<&mut [f32]>,
    ) -> Result<(), String> {
        let Inner {
            dev,
            st,
            x_scratch,
            logits_scratch,
            dispatch_stats,
            ..
        } = self;
        let (dim, vocab) = (st.shape.dim, st.shape.vocab);
        let n = x.len() / dim;
        if let Some(a) = all.as_deref() {
            let need = n
                .checked_mul(vocab)
                .ok_or_else(|| "batched logits length overflow".to_string())?;
            if a.len() < need {
                return Err(format!("all logits buffer short: got {}, need {need}", a.len()));
            }
        }
        if let Some(l) = last.as_deref() {
            if l.len() < vocab {
                return Err(format!("last logits buffer short: got {}, need {vocab}", l.len()));
            }
        }
        let x_stride_words = st.acts.x_in_stride / 4;
        let l_stride_words = st.acts.logits_stride / 4;
        const HEAP_BYTES_PER_DISPATCH: u64 = 2048; // 768 root + 256 QMD + 992 push words (+ align slack)
        const MAX_WORDS_PER_DISPATCH: u64 = 256;
        const GPFIFO_MAX_SEGMENT_WORDS: u64 = (1 << 21) - 1;
        let dispatches = (st.dispatches_per_tok as u64).max(1);
        let max_by_segment =
            ((GPFIFO_MAX_SEGMENT_WORDS - 64) / (dispatches * MAX_WORDS_PER_DISPATCH)).max(1)
                as usize;
        let batch_cap = if all.is_some() {
            st.acts.x_in_cap.min(st.acts.logits_cap)
        } else {
            st.acts.x_in_cap
        }
        .min(max_by_segment);
        let bytes_per_tok = dispatches
            .saturating_mul(HEAP_BYTES_PER_DISPATCH)
            .max(HEAP_BYTES_PER_DISPATCH);
        let cfg = PrefillConfig {
            max_batch_tokens: batch_cap.max(1) as u32,
            tile_align: if batch_cap >= 16 { 16 } else { 1 },
            kv_page_tokens: 16,
            vram_budget: st.prefill_heap_budget.max(bytes_per_tok),
            scratch_bytes_per_token: bytes_per_tok,
            min_tile_bytes: bytes_per_tok,
            max_ctx: ctx as u64,
            align_kv_pages: true,
        };
        let plan = PrefillPlanner::plan(&cfg, pos as u64, n as u64)
            .map_err(|err| format!("prefill plan: {err}"))?;

        let total_chunks = plan.chunks.len();
        for (chunk_idx, chunk) in plan.chunks.iter().enumerate() {
            let cnt = chunk.token_count as usize;
            let off = chunk.token_offset;
            let write_words = (cnt - 1) * x_stride_words + dim;
            if x_stride_words == dim {
                // Contiguous fast path: avoid zero-fill before overwriting every word.
                x_scratch.clear();
                x_scratch.extend(
                    x[off * dim..(off + cnt) * dim]
                        .iter()
                        .map(|&v| finite_f32_to_bits(v)),
                );
            } else {
                x_scratch.resize(write_words, 0u32);
                for t in 0..cnt {
                    let src = &x[(off + t) * dim..(off + t + 1) * dim];
                    let dst = &mut x_scratch[t * x_stride_words..t * x_stride_words + dim];
                    for (d, &v) in dst.iter_mut().zip(src) {
                        *d = finite_f32_to_bits(v);
                    }
                }
            }
            dev.write(&st.acts.x_in, 0, &x_scratch[..write_words])
                .map_err(e("x_in batch"))?;

            let mut c = dev.commands();
            for t in 0..cnt {
                let is_last_overall = off + t + 1 == n;
                let l_slot = if all.is_some() {
                    Some(t)
                } else if is_last_overall && last.is_some() {
                    Some(0)
                } else {
                    None
                };
                st.record_token_into(&mut c, dev, (chunk.start_pos as usize) + t, ctx, t, l_slot)?;
            }
            dev.submit(c).map_err(e("batch submit"))?;

            if let Some(a) = all.as_deref_mut() {
                let read_words = (cnt - 1) * l_stride_words + vocab;
                logits_scratch.resize(read_words, 0u32);
                dev.read(&st.acts.logits_out, 0, &mut logits_scratch[..read_words])
                    .map_err(e("logits batch"))?;
                if l_stride_words == vocab {
                    let dst = &mut a[off * vocab..(off + cnt) * vocab];
                    for (o, &w) in dst.iter_mut().zip(&logits_scratch[..read_words]) {
                        *o = finite_bits_to_f32(w);
                    }
                } else {
                    for t in 0..cnt {
                        let src = &logits_scratch[t * l_stride_words..t * l_stride_words + vocab];
                        let dst = &mut a[(off + t) * vocab..(off + t + 1) * vocab];
                        for (o, &w) in dst.iter_mut().zip(src) {
                            *o = finite_bits_to_f32(w);
                        }
                    }
                }
            } else if chunk_idx + 1 == total_chunks {
                if let Some(l) = last.as_deref_mut() {
                    logits_scratch.resize(vocab, 0u32);
                    dev.read(&st.acts.logits_out, 0, &mut logits_scratch[..vocab])
                        .map_err(e("logits last"))?;
                    for (o, &w) in l[..vocab].iter_mut().zip(&logits_scratch[..vocab]) {
                        *o = finite_bits_to_f32(w);
                    }
                }
            }
        }
        if let (Some(a), Some(l)) = (all, last) {
            l[..vocab].copy_from_slice(&a[(n - 1) * vocab..n * vocab]);
        }
        dispatch_stats.record(n as u64, plan.batched_submits(), false);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn greedy_batch_run(
        &mut self,
        emb: EmbedSpec,
        pos: usize,
        ctx: usize,
        first: u32,
        steps: usize,
        stop_ids: &[u32],
        out: &mut Vec<u32>,
    ) -> Result<GreedyBatchOutcome, String> {
        let Inner {
            dev,
            st,
            timing_on,
            timing,
            ..
        } = self;
        let t0 = if *timing_on { dev.queue.now_ns() } else { 0 };
        dev.write(&st.acts.tok_cur, 0, &[first])
            .map_err(e("tok_cur"))?;
        let c = st.record_greedy_batch(dev, emb, pos, ctx, steps)?;
        let flight = dev.start(c).map_err(e("batch submit"))?;
        let t1 = if *timing_on { dev.queue.now_ns() } else { 0 };
        dev.finish(flight).map_err(e("batch wait"))?;
        let t2 = if *timing_on { dev.queue.now_ns() } else { 0 };
        let mut ids = [0u32; GREEDY_BATCH];
        dev.read(&st.acts.tok_out, 0, &mut ids[..steps])
            .map_err(e("tok_out"))?;
        let mut outcome = GreedyBatchOutcome {
            ran: steps,
            stopped: false,
        };
        for (k, &tok) in ids[..steps].iter().enumerate() {
            if stop_ids.contains(&tok) {
                outcome = GreedyBatchOutcome {
                    ran: k + 1,
                    stopped: true,
                };
                break;
            }
            out.push(tok);
        }
        if *timing_on {
            let t3 = dev.queue.now_ns();
            timing.add(StepTiming {
                submit_ns: t1.saturating_sub(t0),
                kernel_ns: 0,
                wait_ns: t2.saturating_sub(t1),
                sample_ns: t3.saturating_sub(t2),
                tokens: outcome.ran,
                batches: 1,
            });
        }
        Ok(outcome)
    }

    fn copy_one(&mut self, dst: Buffer, src: Buffer, words: usize) -> Result<(), String> {
        let Inner { dev, st, .. } = self;
        let mut c = dev.commands();
        st.copy(&mut c, dev, dst, src, words)?;
        dev.submit(c).map_err(e("copy submit"))
    }

    /// Halves `[first, first + n)` of a cache (`kc` or `vc`) into `out`, through staging.
    fn read_halves(
        &mut self,
        cache: Buffer,
        first: usize,
        n: usize,
        out: &mut Vec<u16>,
    ) -> Result<(), String> {
        if n == 0 {
            return Ok(());
        }
        let end_bytes = first
            .checked_add(n)
            .and_then(|t| t.checked_mul(2))
            .ok_or_else(|| "KV cache read range overflow".to_string())? as u64;
        if end_bytes > cache.bytes {
            return Err(format!(
                "KV cache read out of bounds: end {end_bytes} > {}",
                cache.bytes
            ));
        }
        let staging = self.st.staging;
        let max_halves = ((staging.bytes as usize) / 2) & !7;
        if max_halves == 0 {
            return Err("staging buffer too small for KV read".to_string());
        }
        out.reserve(n);
        let mut done = 0;
        while done < n {
            // Whole words: `first` and the cache rows are even (kv_dim is).
            let take = (n - done).min(max_halves);
            let words = take.div_ceil(2);
            let byte_len = (words * 4) as u64;
            let src = Buffer {
                va: cache.va + ((first + done) * 2) as u64,
                bytes: byte_len,
            };
            let dst = Buffer {
                va: staging.va,
                bytes: byte_len,
            };
            self.copy_one(dst, src, words)?;
            self.kv_scratch.resize(words, 0u32);
            self.dev.queue.read(staging.va, &mut self.kv_scratch[..words]);
            unpack_halves(&self.kv_scratch[..words], take, out);
            done += take;
        }
        Ok(())
    }

    fn write_halves(&mut self, cache: Buffer, first: usize, h: &[u16]) -> Result<(), String> {
        if h.is_empty() {
            return Ok(());
        }
        let end_bytes = first
            .checked_add(h.len())
            .and_then(|t| t.checked_mul(2))
            .ok_or_else(|| "KV cache write range overflow".to_string())? as u64;
        if end_bytes > cache.bytes {
            return Err(format!(
                "KV cache write out of bounds: end {end_bytes} > {}",
                cache.bytes
            ));
        }
        let staging = self.st.staging;
        let max_halves = ((staging.bytes as usize) / 2) & !7;
        if max_halves == 0 {
            return Err("staging buffer too small for KV write".to_string());
        }
        let mut done = 0;
        while done < h.len() {
            let take = (h.len() - done).min(max_halves);
            let part = &h[done..done + take];
            let words = take.div_ceil(2);
            pack_halves(part, &mut self.kv_scratch);
            self.dev.queue.write(staging.va, &self.kv_scratch[..words]);
            let byte_len = (words * 4) as u64;
            let dst = Buffer {
                va: cache.va + ((first + done) * 2) as u64,
                bytes: byte_len,
            };
            let src = Buffer {
                va: staging.va,
                bytes: byte_len,
            };
            self.copy_one(dst, src, words)?;
            done += take;
        }
        Ok(())
    }

    /// Saves KV cache layers `layer_start..layer_end` for `n` tokens, batching K+V (and
    /// multiple layers when they fit in staging) into minimal GPU submits.
    fn kv_save_range(
        &mut self,
        ctx: usize,
        layer_start: usize,
        layer_end: usize,
        n: usize,
        k: &mut Vec<u16>,
        v: &mut Vec<u16>,
    ) -> Result<(), String> {
        let layers = self.st.shape.layers;
        if layer_end > layers || layer_start > layer_end {
            return Err(format!(
                "KV save layer range {layer_start}..{layer_end} out of bounds (layers={layers})"
            ));
        }
        if n > ctx {
            return Err(format!("KV save n={n} exceeds ctx={ctx}"));
        }
        let kvd = self.st.shape.kvd;
        let per_layer = n
            .checked_mul(kvd)
            .ok_or_else(|| "KV save size overflow".to_string())?;
        if per_layer == 0 || layer_start == layer_end {
            return Ok(());
        }
        let count = layer_end - layer_start;
        let total = count
            .checked_mul(per_layer)
            .ok_or_else(|| "KV save total overflow".to_string())?;
        k.reserve(total);
        v.reserve(total);

        let words = per_layer.div_ceil(2);
        let raw_bytes = (words * 4) as u64;
        let slot_bytes = round_checked(raw_bytes)?;
        let pair_bytes = slot_bytes
            .checked_mul(2)
            .ok_or_else(|| "KV staging slot overflow".to_string())?;
        let layer_stride = ctx
            .checked_mul(kvd)
            .ok_or_else(|| "KV layer stride overflow".to_string())?;
        let staging = self.st.staging;
        let (kc, vc) = (self.st.acts.kc, self.st.acts.vc);

        // Fast batched path: pack K and V (and as many layers as fit) into one submit per staging fill.
        if pair_bytes <= staging.bytes
            && (layer_stride * 2) % 16 == 0
            && staging.va % 16 == 0
            && kc.va % 16 == 0
            && vc.va % 16 == 0
        {
            let max_per_submit =
                ((staging.bytes / pair_bytes) as usize).clamp(1, MAX_PENDING_COPIES / 2);
            let mut l = layer_start;
            while l < layer_end {
                let batch_n = (layer_end - l).min(max_per_submit);
                {
                    let Inner { dev, st, .. } = self;
                    let mut c = dev.commands();
                    for i in 0..batch_n {
                        let first = (l + i) * layer_stride;
                        let off_k = (i as u64) * pair_bytes;
                        let off_v = off_k + slot_bytes;
                        let src_k = Buffer {
                            va: kc.va + (first * 2) as u64,
                            bytes: raw_bytes,
                        };
                        let dst_k = Buffer {
                            va: staging.va + off_k,
                            bytes: raw_bytes,
                        };
                        st.copy(&mut c, dev, dst_k, src_k, words)?;
                        let src_v = Buffer {
                            va: vc.va + (first * 2) as u64,
                            bytes: raw_bytes,
                        };
                        let dst_v = Buffer {
                            va: staging.va + off_v,
                            bytes: raw_bytes,
                        };
                        st.copy(&mut c, dev, dst_v, src_v, words)?;
                    }
                    dev.submit(c).map_err(e("kv_save batch submit"))?;
                }
                self.kv_scratch.resize(words, 0u32);
                for i in 0..batch_n {
                    let off_k = (i as u64) * pair_bytes;
                    let off_v = off_k + slot_bytes;
                    self.dev
                        .queue
                        .read(staging.va + off_k, &mut self.kv_scratch[..words]);
                    unpack_halves(&self.kv_scratch[..words], per_layer, k);
                    self.dev
                        .queue
                        .read(staging.va + off_v, &mut self.kv_scratch[..words]);
                    unpack_halves(&self.kv_scratch[..words], per_layer, v);
                }
                l += batch_n;
            }
            return Ok(());
        }

        for l in layer_start..layer_end {
            let first = l * layer_stride;
            self.read_halves(kc, first, per_layer, k)?;
            self.read_halves(vc, first, per_layer, v)?;
        }
        Ok(())
    }

    /// Restores KV cache layers `layer_start..layer_end` for `n` tokens from strided slices,
    /// batching K+V (and multiple layers when they fit in staging) into minimal GPU submits.
    #[allow(clippy::too_many_arguments)]
    fn kv_restore_range(
        &mut self,
        ctx: usize,
        layer_start: usize,
        layer_end: usize,
        saved_n: usize,
        n: usize,
        k: &[u16],
        v: &[u16],
    ) -> Result<(), String> {
        let layers = self.st.shape.layers;
        if layer_end > layers || layer_start > layer_end {
            return Err(format!(
                "KV restore layer range {layer_start}..{layer_end} out of bounds (layers={layers})"
            ));
        }
        if n > ctx || n > saved_n {
            return Err(format!(
                "KV restore n={n} out of bounds (saved_n={saved_n}, ctx={ctx})"
            ));
        }
        let kvd = self.st.shape.kvd;
        let per_layer = n
            .checked_mul(kvd)
            .ok_or_else(|| "KV restore size overflow".to_string())?;
        if per_layer == 0 || layer_start == layer_end {
            return Ok(());
        }
        let saved_stride = saved_n
            .checked_mul(kvd)
            .ok_or_else(|| "KV restore saved_stride overflow".to_string())?;
        let count = layer_end - layer_start;
        let need_end = (count - 1)
            .checked_mul(saved_stride)
            .and_then(|o| o.checked_add(per_layer))
            .ok_or_else(|| "KV restore slice range overflow".to_string())?;
        if k.len() < need_end || v.len() < need_end {
            return Err(format!(
                "KV restore input slice too small: need {need_end}, got k={} v={}",
                k.len(),
                v.len()
            ));
        }

        let words = per_layer.div_ceil(2);
        let raw_bytes = (words * 4) as u64;
        let slot_bytes = round_checked(raw_bytes)?;
        let pair_bytes = slot_bytes
            .checked_mul(2)
            .ok_or_else(|| "KV staging slot overflow".to_string())?;
        let layer_stride = ctx
            .checked_mul(kvd)
            .ok_or_else(|| "KV layer stride overflow".to_string())?;
        let staging = self.st.staging;
        let (kc, vc) = (self.st.acts.kc, self.st.acts.vc);

        if pair_bytes <= staging.bytes
            && (layer_stride * 2) % 16 == 0
            && staging.va % 16 == 0
            && kc.va % 16 == 0
            && vc.va % 16 == 0
        {
            let max_per_submit =
                ((staging.bytes / pair_bytes) as usize).clamp(1, MAX_PENDING_COPIES / 2);
            let mut idx = 0usize;
            while idx < count {
                let batch_n = (count - idx).min(max_per_submit);
                for i in 0..batch_n {
                    let at = (idx + i) * saved_stride;
                    let off_k = (i as u64) * pair_bytes;
                    let off_v = off_k + slot_bytes;
                    pack_halves(&k[at..at + per_layer], &mut self.kv_scratch);
                    self.dev
                        .queue
                        .write(staging.va + off_k, &self.kv_scratch[..words]);
                    pack_halves(&v[at..at + per_layer], &mut self.kv_scratch);
                    self.dev
                        .queue
                        .write(staging.va + off_v, &self.kv_scratch[..words]);
                }
                {
                    let Inner { dev, st, .. } = self;
                    let mut c = dev.commands();
                    for i in 0..batch_n {
                        let first = (layer_start + idx + i) * layer_stride;
                        let off_k = (i as u64) * pair_bytes;
                        let off_v = off_k + slot_bytes;
                        let dst_k = Buffer {
                            va: kc.va + (first * 2) as u64,
                            bytes: raw_bytes,
                        };
                        let src_k = Buffer {
                            va: staging.va + off_k,
                            bytes: raw_bytes,
                        };
                        st.copy(&mut c, dev, dst_k, src_k, words)?;
                        let dst_v = Buffer {
                            va: vc.va + (first * 2) as u64,
                            bytes: raw_bytes,
                        };
                        let src_v = Buffer {
                            va: staging.va + off_v,
                            bytes: raw_bytes,
                        };
                        st.copy(&mut c, dev, dst_v, src_v, words)?;
                    }
                    dev.submit(c).map_err(e("kv_restore batch submit"))?;
                }
                idx += batch_n;
            }
            return Ok(());
        }

        for i in 0..count {
            let l = layer_start + i;
            let first = l * layer_stride;
            let at = i * saved_stride;
            self.write_halves(kc, first, &k[at..at + per_layer])?;
            self.write_halves(vc, first, &v[at..at + per_layer])?;
        }
        Ok(())
    }
}

fn unpack_halves(words: &[u32], take: usize, out: &mut Vec<u16>) {
    let pairs = take / 2;
    for &w in &words[..pairs] {
        out.push(w as u16);
        out.push((w >> 16) as u16);
    }
    if take & 1 != 0 {
        out.push(words[pairs] as u16);
    }
}

fn pack_halves(halves: &[u16], out: &mut Vec<u32>) {
    out.clear();
    let mut chunks = halves.chunks_exact(2);
    for c in &mut chunks {
        out.push(c[0] as u32 | ((c[1] as u32) << 16));
    }
    if let Some(&last) = chunks.remainder().first() {
        out.push(last as u32);
    }
}

struct StagedCopy<'p> {
    pipes: &'p Pipes,
    staging: Region,
    pending: Vec<(Buffer, Buffer, usize)>,
    scratch: Vec<u32>,
    staged: u64,
    /// Milliseconds spent putting bytes into staging and waiting for the GPU's copies.
    staging_ms: u64,
    gpu_ms: u64,
}

impl StagedCopy<'_> {
    fn flush<P: Platform>(&mut self, dev: &mut Device<P>) -> Result<(), String> {
        if self.pending.is_empty() {
            return Ok(());
        }
        let t = dev.queue.now_ms();
        let mut c = dev.commands();
        for &(d, s, n) in &self.pending {
            c.dispatch(dev, &self.pipes.copy, &[&d, &s], &[n as u32], groups(n, 256))
                .map_err(e("upload"))?;
        }
        dev.submit(c).map_err(e("upload submit"))?;
        self.gpu_ms = self
            .gpu_ms
            .saturating_add(dev.queue.now_ms().saturating_sub(t));
        self.pending.clear();
        self.staged = 0;
        Ok(())
    }

    fn upload<P: Platform>(
        &mut self,
        dev: &mut Device<P>,
        dst: Buffer,
        bytes: &[u8],
    ) -> Result<(), String> {
        let mut done = 0usize;
        while done < bytes.len() {
            let room = self.staging.bytes.saturating_sub(self.staged) as usize;
            if room < 4096 || self.pending.len() >= MAX_PENDING_COPIES {
                self.flush(dev)?;
                if self.staging.bytes < 4096 {
                    return Err("staging region smaller than 4096 bytes".to_string());
                }
                continue;
            }
            // Keep multi-chunk `done` 16-byte aligned for `Root::set_buffer`.
            let take = (bytes.len() - done).min(room & !15);
            let words = take.div_ceil(4);
            let t = dev.queue.now_ms();
            let at = self.staging.va + self.staged;
            let piece = &bytes[done..done + take];
            let chunk_bytes = STAGE_SCRATCH_WORDS * 4;
            let mut off = 0usize;
            while off < piece.len() {
                let n = (piece.len() - off).min(chunk_bytes);
                let chunk = &piece[off..off + n];
                self.scratch.clear();
                let mut exact = chunk.chunks_exact(4);
                for c in &mut exact {
                    self.scratch
                        .push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                }
                let rem = exact.remainder();
                if !rem.is_empty() {
                    let mut b = [0u8; 4];
                    b[..rem.len()].copy_from_slice(rem);
                    self.scratch.push(u32::from_le_bytes(b));
                }
                dev.queue.write(at + off as u64, &self.scratch);
                off += n;
            }
            self.staging_ms = self
                .staging_ms
                .saturating_add(dev.queue.now_ms().saturating_sub(t));
            let s = Buffer {
                va: self.staging.va + self.staged,
                bytes: (words * 4) as u64,
            };
            let d = Buffer {
                va: dst.va + done as u64,
                bytes: (words * 4) as u64,
            };
            self.pending.push((d, s, words));
            self.staged = (self.staged + (words * 4) as u64 + 255) & !255;
            done += take;
        }
        Ok(())
    }

    fn upload_f32<P: Platform>(
        &mut self,
        dev: &mut Device<P>,
        dst: Buffer,
        floats: &[f32],
    ) -> Result<(), String> {
        let mut done = 0usize;
        while done < floats.len() {
            let room = self.staging.bytes.saturating_sub(self.staged) as usize;
            if room < 4096 || self.pending.len() >= MAX_PENDING_COPIES {
                self.flush(dev)?;
                if self.staging.bytes < 4096 {
                    return Err("staging region smaller than 4096 bytes".to_string());
                }
                continue;
            }
            // Keep multi-chunk byte offset (`done * 4`) 16-byte aligned (multiple of 4 floats).
            let max_floats = (room & !15) / 4;
            let take = (floats.len() - done).min(max_floats);
            let t = dev.queue.now_ms();
            let at = self.staging.va + self.staged;
            let piece = &floats[done..done + take];
            let mut off = 0usize;
            while off < piece.len() {
                let n = (piece.len() - off).min(STAGE_SCRATCH_WORDS);
                self.scratch.clear();
                self.scratch
                    .extend(piece[off..off + n].iter().map(|v| v.to_bits()));
                dev.queue.write(at + (off * 4) as u64, &self.scratch);
                off += n;
            }
            self.staging_ms = self
                .staging_ms
                .saturating_add(dev.queue.now_ms().saturating_sub(t));
            let byte_len = (take * 4) as u64;
            let s = Buffer {
                va: self.staging.va + self.staged,
                bytes: byte_len,
            };
            let d = Buffer {
                va: dst.va + (done * 4) as u64,
                bytes: byte_len,
            };
            self.pending.push((d, s, take));
            self.staged = (self.staged + byte_len + 255) & !255;
            done += take;
        }
        Ok(())
    }
}

/// Uploads through `ElopeWeightLoader` (16/32 MiB direct chunks when available,
/// falling back cleanly to `copy.comp` staging on unaligned/unsupported/corrupt chunks).
struct Loader<'p, 's, S: Source> {
    copy: StagedCopy<'p>,
    elope: ElopeWeightLoader,
    source: Option<&'s mut S>,
    gguf_range: Option<(usize, usize)>,
    vram: Vram,
    placed: HashMap<(usize, usize), Buffer>,
    weight_bytes: usize,
}

impl<S: Source> Loader<'_, '_, S> {
    /// The matrices from the drive straight into VRAM, each block checked there. On an
    /// error nothing is placed.
    fn direct<P: Platform>(
        &mut self,
        dev: &mut Device<P>,
        from: &mut Direct,
        mats: &[&Mat<'_>],
        plan: &(Vec<Span>, Vec<u64>),
    ) -> Result<(), String> {
        let t = dev.queue.now_ms();
        let slots: Vec<Buffer> = from
            .slots
            .iter()
            .map(|r| Buffer {
                va: r.va,
                bytes: r.bytes,
            })
            .collect();
        let mut elope = Elope::new(dev, &slots).map_err(e("loader"))?;
        let mut placed: Vec<(Span, Buffer)> = Vec::with_capacity(plan.0.len());
        let (mut sealed, mut pieces, mut again) = (0, 0, 0);
        let mut done = Ok(());
        for s in &plan.0 {
            let span_len = usize::try_from(s.bytes)
                .map_err(|_| "drive span size exceeds usize".to_string())?;
            let r = self.vram.take(span_len).and_then(|to| {
                let r = elope
                    .load(dev, &mut from.source, s.offset, s.bytes, to)
                    .map_err(e("load"))?;
                Ok((to, r))
            });
            match r {
                Ok((to, r)) => {
                    placed.push((*s, to));
                    sealed += r.sealed;
                    pieces += r.pieces;
                    again += r.again;
                }
                Err(x) => {
                    done = Err(x);
                    break;
                }
            }
        }
        let closed = elope.close(dev).map_err(e("loader close"));
        done.and(closed)?;
        for (m, &at) in mats.iter().zip(&plan.1) {
            let key = (m.data.as_ptr() as usize, m.data.len());
            if self.placed.contains_key(&key) {
                continue;
            }
            let (s, to) = placed
                .iter()
                .rfind(|(s, _)| s.offset <= at)
                .ok_or("a matrix outside the plan")?;
            let buf_va = to
                .va
                .checked_add(at - s.offset)
                .ok_or_else(|| "direct matrix VA overflow".to_string())?;
            self.placed.insert(
                key,
                Buffer {
                    va: buf_va,
                    bytes: m.data.len() as u64,
                },
            );
            self.weight_bytes = self.weight_bytes.saturating_add(m.data.len());
        }
        let bytes: u64 = plan.0.iter().map(|s| s.bytes).sum();
        let ms = dev.queue.now_ms().saturating_sub(t);
        dev.queue.log(&format!(
            "[zebra.gpu] drive spans={} mib={} ms={ms} pieces={pieces} gpu_checked_mib={} again={again}",
            plan.0.len(),
            bytes >> 20,
            sealed >> 20
        ));
        Ok(())
    }

    fn file_offset(&self, data: &[u8]) -> Option<u64> {
        let (base, len) = self.gguf_range?;
        let ptr = data.as_ptr() as usize;
        let end = ptr.checked_add(data.len())?;
        if ptr >= base && end <= base.saturating_add(len) {
            Some((ptr - base) as u64)
        } else {
            None
        }
    }

    fn flush<P: Platform>(&mut self, dev: &mut Device<P>) -> Result<(), String> {
        self.copy.flush(dev)
    }

    fn wt<P: Platform>(&mut self, dev: &mut Device<P>, w: &Mat<'_>) -> Result<Wt, String> {
        let cols = u32::try_from(w.cols)
            .map_err(|_| format!("matrix cols {} exceeds u32::MAX", w.cols))?;
        let rows = u32::try_from(w.rows)
            .map_err(|_| format!("matrix rows {} exceeds u32::MAX", w.rows))?;
        let key = (w.data.as_ptr() as usize, w.data.len());
        let buf = match self.placed.get(&key) {
            Some(&b) => b,
            None => {
                let b = self.vram.take(w.data.len())?;
                let f_off = self.file_offset(w.data);
                let Loader {
                    copy,
                    elope,
                    source,
                    ..
                } = self;
                elope.stream_tensor(
                    dev,
                    source.as_deref_mut(),
                    f_off,
                    b,
                    w.data,
                    |d, seg_dst, seg_bytes| copy.upload(d, seg_dst, seg_bytes),
                )?;
                self.placed.insert(key, b);
                self.weight_bytes = self.weight_bytes.saturating_add(w.data.len());
                b
            }
        };
        Ok(Wt {
            buf,
            ty: w.ty,
            cols,
            rows,
            groups: groups(w.rows, 4),
        })
    }

    fn vec<P: Platform>(&mut self, dev: &mut Device<P>, v: &[f32]) -> Result<Buffer, String> {
        let byte_len = v
            .len()
            .checked_mul(4)
            .ok_or_else(|| "vector byte size overflow".to_string())?;
        let b = self.vram.take(byte_len)?;
        self.copy.upload_f32(dev, b, v)?;
        Ok(b)
    }

    fn opt<P: Platform>(
        &mut self,
        dev: &mut Device<P>,
        v: &Option<Vec<f32>>,
    ) -> Result<Option<Buffer>, String> {
        v.as_deref().map(|v| self.vec(dev, v)).transpose()
    }
}

/// Optional `sex-elope` direct weight-loading inputs for [`SatinModel::build_with_elope`].
pub struct ElopeOptions<'a, S: Source> {
    pub source: &'a mut S,
    pub slots: &'a [Buffer],
    pub gguf_bytes: &'a [u8],
    pub chunk_size: ElopeChunkSize,
}

/// Dummy [`Source`] used when `Elope` is not supplied (`SatinModel::new`).
struct NoSource;
impl Source for NoSource {
    fn read(
        &mut self,
        _offset: u64,
        _slot: usize,
        _bytes: u64,
        _raw: bool,
        _sums: &mut [u8],
    ) -> Result<sex_elope::Got, u64> {
        Err(0)
    }
}

/// The model on the RTX.
pub struct SatinModel<P: Platform> {
    inner: Arc<Mutex<Inner<P>>>,
    weight_bytes: usize,
    ctx: usize,
}

fn kind(m: &Mat<'_>) -> Result<(), String> {
    if m.rows == 0 || m.cols == 0 {
        return Err(format!("zero-dimension matrix {}x{} is invalid", m.rows, m.cols));
    }
    if m.data.len() > u32::MAX as usize {
        return Err(format!(
            "matrix {}x{} byte length {} exceeds 32-bit storage buffer limit",
            m.rows,
            m.cols,
            m.data.len()
        ));
    }
    match m.ty {
        GgmlType::Q4_K | GgmlType::Q6_K if m.cols % 256 == 0 => Ok(()),
        GgmlType::A4_64 if m.cols % 64 == 0 => Ok(()),
        GgmlType::Affine(a) if a.group > 0 && m.cols % a.group as usize == 0 => Ok(()),
        t => Err(format!(
            "{t:?} {}x{} matrices are not on the GPU yet",
            m.rows, m.cols
        )),
    }
}

fn validate_finite_vec(name: &str, v: &[f32], expected_len: Option<usize>) -> Result<(), String> {
    if let Some(exp) = expected_len {
        if v.len() != exp {
            return Err(format!("{name}: length {} does not match expected {exp}", v.len()));
        }
    }
    if !v.iter().all(|x| x.is_finite()) {
        return Err(format!("{name}: contains non-finite (NaN/Inf) weight"));
    }
    Ok(())
}

/// Maps `token_embd.weight` to `embed_row.comp` push constants `(kind, bits, group, head)`.
/// Returns `None` if the layout is not supported or exceeds 32-bit byte addressing.
fn embed_kind(m: &Mat<'_>) -> Option<(u32, u32, u32, u32)> {
    if m.rows == 0 || m.cols == 0 || m.data.len() >= (1usize << 32) {
        return None;
    }
    match m.ty {
        GgmlType::Q4_K if m.cols % 256 == 0 => Some((0, 0, 0, 0)),
        GgmlType::Q6_K if m.cols % 256 == 0 => Some((1, 0, 0, 0)),
        GgmlType::A4_64 if m.cols % 64 == 0 => Some((2, 0, 0, 0)),
        GgmlType::Affine(a) if a.group > 0 && m.cols % a.group as usize == 0 => {
            Some((3, a.bits as u32, a.group as u32, a.head as u32))
        }
        GgmlType::F16 => Some((4, 0, 0, 0)),
        GgmlType::F32 => Some((5, 0, 0, 0)),
        _ => None,
    }
}

impl<P: Platform> SatinModel<P> {
    /// Puts `m` on the GPU `platform` reaches: compiles the kernels, uploads the
    /// weights, and sizes the KV cache for the longest context that fits (see `MAX_CTX`).
    pub fn new(m: &Model<'_>, platform: P) -> Result<Arc<dyn GpuBackend>, String> {
        Self::build(m, platform).map(|model| model as Arc<dyn GpuBackend>)
    }

    /// Concrete constructor returning [`Arc<SatinModel<P>>`] so callers can inspect
    /// [`SatinModel::dispatch_stats`] and [`SatinModel::elope_stats`].
    pub fn build(m: &Model<'_>, platform: P) -> Result<Arc<SatinModel<P>>, String> {
        Self::build_with_elope::<NoSource>(m, platform, None)
    }

    /// As `new`; the matrices come straight from `file` where the platform can do that,
    /// so they need not be in memory (`Model::absent`). If that fails they are brought in
    /// and go the usual way.
    pub fn from_file(
        m: &Model<'_>,
        file: &ModelFile<'_>,
        platform: P,
    ) -> Result<Arc<dyn GpuBackend>, String> {
        Self::build_inner::<NoSource>(m, Some(file), platform, None)
            .map(|model| model as Arc<dyn GpuBackend>)
    }

    /// Like [`SatinModel::build`], streaming GGUF tensor byte ranges through `sex-elope`
    /// when `opts` is provided and `platform.supports_elope()` is true, with clean
    /// `copy.comp` staging fallback on unaligned/unsupported/corrupt chunks.
    pub fn build_with_elope<S: Source>(
        m: &Model<'_>,
        platform: P,
        opts: Option<ElopeOptions<'_, S>>,
    ) -> Result<Arc<SatinModel<P>>, String> {
        Self::build_inner(m, None, platform, opts)
    }

    fn build_inner<S: Source>(
        m: &Model<'_>,
        file: Option<&ModelFile<'_>>,
        mut platform: P,
        opts: Option<ElopeOptions<'_, S>>,
    ) -> Result<Arc<SatinModel<P>>, String> {
        let c = &m.cfg;
        if c.residual_scale != 1.0 || c.logit_scale != 1.0 {
            return Err("scaled residuals or logits are not on the GPU yet".into());
        }
        if !c.eps.is_finite() || c.eps < 0.0 {
            return Err(format!("invalid RMSNorm epsilon: {}", c.eps));
        }
        if !c.attn_scale.is_finite() || !c.embed_scale.is_finite() {
            return Err("non-finite attention or embedding scale".into());
        }
        if c.dim == 0
            || c.layers == 0
            || c.heads == 0
            || c.kv_heads == 0
            || c.head_dim == 0
            || c.ff == 0
            || c.vocab == 0
        {
            return Err("model has zero dimension in config".into());
        }
        if c.layers != m.layers.len() {
            return Err(format!(
                "config layers ({}) != model layers ({})",
                c.layers,
                m.layers.len()
            ));
        }
        if c.heads % c.kv_heads != 0 {
            return Err(format!(
                "heads ({}) is not a multiple of kv_heads ({})",
                c.heads, c.kv_heads
            ));
        }
        if c.rope_dim == 0 || c.rope_dim % 2 != 0 || c.rope_dim > c.head_dim {
            return Err(format!(
                "invalid rope_dim={} for head_dim={}",
                c.rope_dim, c.head_dim
            ));
        }
        let q_dim = c
            .heads
            .checked_mul(c.head_dim)
            .ok_or_else(|| "q_dim overflow".to_string())?;
        let kvd = c
            .kv_heads
            .checked_mul(c.head_dim)
            .ok_or_else(|| "kvd overflow".to_string())?;
        let q_rope_pairs = c
            .heads
            .checked_mul(c.rope_dim / 2)
            .ok_or_else(|| "q_rope_pairs overflow".to_string())?;
        let k_rope_pairs = c
            .kv_heads
            .checked_mul(c.rope_dim / 2)
            .ok_or_else(|| "k_rope_pairs overflow".to_string())?;
        u32::try_from(c.dim).map_err(|_| "dim exceeds u32".to_string())?;
        u32::try_from(c.ff).map_err(|_| "ff exceeds u32".to_string())?;
        u32::try_from(c.vocab).map_err(|_| "vocab exceeds u32".to_string())?;
        u32::try_from(q_dim).map_err(|_| "q_dim exceeds u32".to_string())?;
        u32::try_from(kvd).map_err(|_| "kvd exceeds u32".to_string())?;

        validate_finite_vec("out_norm", &m.out_norm, Some(c.dim))?;
        if m.freqs.len() < c.rope_dim / 2 {
            return Err(format!(
                "freqs too short: got {}, need at least {}",
                m.freqs.len(),
                c.rope_dim / 2
            ));
        }
        validate_finite_vec("freqs", &m.freqs, None)?;

        let mut mats = Vec::with_capacity(1 + m.layers.len() * 7);
        mats.push(&m.output);
        for (li, l) in m.layers.iter().enumerate() {
            validate_finite_vec("attn_norm", &l.attn_norm, Some(c.dim))
                .map_err(|e| format!("layer {li} {e}"))?;
            validate_finite_vec("ffn_norm", &l.ffn_norm, Some(c.dim))
                .map_err(|e| format!("layer {li} {e}"))?;
            if let Some(b) = &l.bq {
                validate_finite_vec("bq", b, Some(q_dim))
                    .map_err(|e| format!("layer {li} {e}"))?;
            }
            if let Some(b) = &l.bk {
                validate_finite_vec("bk", b, Some(kvd))
                    .map_err(|e| format!("layer {li} {e}"))?;
            }
            if let Some(b) = &l.bv {
                validate_finite_vec("bv", b, Some(kvd))
                    .map_err(|e| format!("layer {li} {e}"))?;
            }
            if let Some(w) = &l.q_norm {
                validate_finite_vec("q_norm", w, Some(c.head_dim))
                    .map_err(|e| format!("layer {li} {e}"))?;
            }
            if let Some(w) = &l.k_norm {
                validate_finite_vec("k_norm", w, Some(c.head_dim))
                    .map_err(|e| format!("layer {li} {e}"))?;
            }
            match &l.ffn {
                Ffn::Dense { gate, up, down } => {
                    mats.extend([&l.wq, &l.wk, &l.wv, &l.wo, gate, up, down]);
                }
                Ffn::Moe { .. } => {
                    return Err("mixture-of-experts layers are not on the GPU yet".into());
                }
            }
        }
        let (mut use_q4k, mut use_q6k, mut use_a4, mut use_affine) = (false, false, false, false);
        for w in &mats {
            kind(w)?;
            match w.ty {
                GgmlType::Q4_K => use_q4k = true,
                GgmlType::Q6_K => use_q6k = true,
                GgmlType::A4_64 => use_a4 = true,
                GgmlType::Affine(_) => use_affine = true,
                _ => {}
            }
        }
        let emb_spec_kind = embed_kind(&m.embed);

        let shape = Shape {
            dim: c.dim,
            layers: c.layers,
            heads: c.heads,
            kv_heads: c.kv_heads,
            head_dim: c.head_dim,
            q_dim,
            kvd,
            kv_group: (c.heads / c.kv_heads) as u32,
            ff: c.ff,
            vocab: c.vocab,
            rope_dim: c.rope_dim,
            rope_mode: if matches!(c.rope, RopeKind::Normal) {
                0
            } else {
                1
            },
            eps_bits: c.eps.to_bits(),
            scale_bits: c.attn_scale.to_bits(),
            q_rope_groups: groups(q_rope_pairs, 64),
            k_rope_groups: groups(k_rope_pairs, 64),
            kv_store_groups: groups(kvd, 64),
            silu_groups: groups(c.ff, 256),
            dim_add_groups: groups(c.dim, 256),
            q_add_groups: groups(q_dim, 256),
            k_add_groups: groups(kvd, 256),
            embed_groups: groups(c.dim, 256),
        };
        let t0 = platform.now_ms();
        let (device_pages, staging_pages) = platform.sizes();
        let device = platform.sysmem(device_pages).map_err(e("device memory"))?;
        let device_usable = device
            .bytes
            .checked_sub(0x10000)
            .filter(|&b| b >= 4096)
            .ok_or_else(|| "device sysmem too small (need > 64 KiB)".to_string())?;
        let plan = file.and_then(|f| spans(&mats, f));
        let mut direct = match (file, &plan) {
            (Some(f), Some(_)) => platform.direct(f.path).unwrap_or_else(|why| {
                platform.log(&format!("[zebra.gpu] drive off why={why}"));
                None
            }),
            _ => None,
        };
        let staging = match direct.as_ref().and_then(|d| d.slots.first()) {
            Some(slot) => *slot,
            None => platform.sysmem(staging_pages).map_err(e("staging"))?,
        };
        // The VRAM plan: weights (deduplicated: a tied output is the embedding), norms,
        // activations, the KV cache.
        let wbytes: u64 = {
            let mut seen: HashSet<(usize, usize)> = HashSet::with_capacity(mats.len() + 1);
            let mut n = 0u64;
            for w in &mats {
                if seen.insert((w.data.as_ptr() as usize, w.data.len())) {
                    let r = round_checked(w.data.len() as u64)?;
                    n = n
                        .checked_add(r)
                        .ok_or_else(|| "weight VRAM total overflow".to_string())?;
                }
            }
            // From the drive they come with what lies between them.
            let direct_bytes = match plan.as_ref().filter(|_| direct.is_some()) {
                Some(p) => {
                    let mut sum = 0u64;
                    for s in &p.0 {
                        let r = round_checked(s.bytes)?;
                        sum = sum
                            .checked_add(r)
                            .ok_or_else(|| "direct span VRAM overflow".to_string())?;
                    }
                    sum
                }
                None => 0,
            };
            let mut total = n.max(direct_bytes);
            let emb_key = (m.embed.data.as_ptr() as usize, m.embed.data.len());
            if emb_spec_kind.is_some() && !seen.contains(&emb_key) {
                let r = round_checked(m.embed.data.len() as u64)?;
                total = total
                    .checked_add(r)
                    .ok_or_else(|| "embed VRAM total overflow".to_string())?;
            }
            total
        };

        let floats = |n: usize| -> Result<u64, String> {
            (n as u64)
                .checked_mul(4)
                .and_then(|b| b.checked_add(255))
                .map(|b| b & !255)
                .ok_or_else(|| "float buffer VRAM size overflow".to_string())
        };
        let freqs_vram = floats(m.freqs.len().max(c.rope_dim / 2 + 1))?;
        let need = |ctx: usize| -> Result<u64, String> {
            let attn_scores = shape
                .heads
                .checked_mul(ctx)
                .ok_or_else(|| "attention score size overflow".to_string())?;
            let per_layer_norms = floats(c.dim)?
                .checked_mul(2)
                .and_then(|v| v.checked_add(floats(kvd).ok()?.checked_mul(2)?))
                .and_then(|v| v.checked_add(floats(q_dim).ok()?))
                .and_then(|v| v.checked_add(floats(c.head_dim).ok()?.checked_mul(2)?))
                .ok_or_else(|| "per-layer norm VRAM overflow".to_string())?;
            let small = floats(c.dim)?
                .checked_mul(4)
                .and_then(|v| v.checked_add(floats(q_dim).ok()?.checked_mul(2)?))
                .and_then(|v| v.checked_add(floats(kvd).ok()?.checked_mul(2)?))
                .and_then(|v| v.checked_add(floats(c.ff).ok()?.checked_mul(2)?))
                .and_then(|v| v.checked_add(floats(attn_scores).ok()?))
                .and_then(|v| v.checked_add(floats(c.vocab).ok()?))
                .and_then(|v| v.checked_add((c.layers as u64).checked_mul(per_layer_norms)?))
                .and_then(|v| v.checked_add(floats(c.dim).ok()?))
                .and_then(|v| v.checked_add(freqs_vram))
                .ok_or_else(|| "activation VRAM plan overflow".to_string())?;
            let kv_elems = (c.layers as u64)
                .checked_mul(ctx as u64)
                .and_then(|v| v.checked_mul(kvd as u64))
                .ok_or_else(|| "KV cache element count overflow".to_string())?;
            let kv = kv_elems
                .checked_mul(2)
                .and_then(|v| v.checked_add(255))
                .and_then(|v| v.checked_mul(2))
                .ok_or_else(|| "KV cache VRAM size overflow".to_string())?;
            wbytes
                .checked_add(small)
                .and_then(|v| v.checked_add(kv))
                .and_then(|v| v.checked_add(1 << 20))
                .and_then(|v| v.checked_add(CODE_BYTES))
                .ok_or_else(|| "total VRAM plan overflow".to_string())
        };
        // The longest power-of-two context that fits (VRAM pieces are 16 MiB: keep one spare).
        let room = platform.vram_bytes().saturating_sub(16 << 20);
        let top = c.ctx_train.clamp(16, MAX_CTX);
        let mut ctx = if top.is_power_of_two() {
            top
        } else {
            top.next_power_of_two() / 2
        };
        while ctx > MIN_CTX.min(top) && need(ctx)? > room {
            ctx /= 2;
        }
        // Ensure KV element indexing (`layers * ctx * kvd`) stays inside u32 push constants.
        let kv_total_elems = (c.layers as u64)
            .checked_mul(ctx as u64)
            .and_then(|v| v.checked_mul(kvd as u64))
            .ok_or_else(|| "KV cache index overflow".to_string())?;
        if kv_total_elems > u32::MAX as u64 {
            return Err(format!(
                "KV cache element count {kv_total_elems} exceeds u32 shader addressing"
            ));
        }
        let total = need(ctx)?;
        let sysmem_ms = platform.now_ms().saturating_sub(t0);
        let t = platform.now_ms();
        let region = platform.vram(total.div_ceil(PAGE)).map_err(e("VRAM"))?;
        let vram_ms = platform.now_ms().saturating_sub(t);
        let usable_vram = region
            .bytes
            .checked_sub(CODE_BYTES)
            .ok_or_else(|| "VRAM allocation smaller than CODE_BYTES".to_string())?;
        let code_va = region
            .va
            .checked_add(usable_vram)
            .ok_or_else(|| "code VA overflow".to_string())?;
        let region = Region {
            bytes: usable_vram,
            ..region
        };
        let vram = Vram { region, used: 0 };
        let setup = sex_satin::push::ComputeSetup {
            local_memory: device.va + device_usable,
            local_memory_bytes: 0x10000,
            local_per_tpc: 0,
            max_sm_count: MAX_SM_COUNT,
        };
        let hw_elope = platform.supports_elope();
        let mut dev = Device::new(platform, device.va, device_usable, setup).map_err(e("device"))?;
        dev.add_local(code_va, CODE_BYTES)
            .map_err(e("code memory"))?;
        let t = dev.queue.now_ms();
        let pipes = Pipes {
            rms_norm: cached_pipeline(&mut dev, ShaderId::RmsNorm)?,
            q4k: if use_q4k {
                Some(cached_pipeline(&mut dev, ShaderId::MatvecQ4k)?)
            } else {
                None
            },
            q6k: if use_q6k {
                Some(cached_pipeline(&mut dev, ShaderId::MatvecQ6k)?)
            } else {
                None
            },
            a4: if use_a4 {
                Some(cached_pipeline(&mut dev, ShaderId::MatvecA4)?)
            } else {
                None
            },
            affine: if use_affine {
                Some(cached_pipeline(&mut dev, ShaderId::MatvecAffine)?)
            } else {
                None
            },
            rope: cached_pipeline(&mut dev, ShaderId::Rope)?,
            kv_store: cached_pipeline(&mut dev, ShaderId::KvStore)?,
            attention: cached_pipeline(&mut dev, ShaderId::Attention)?,
            silu_mul: cached_pipeline(&mut dev, ShaderId::SiluMul)?,
            add: cached_pipeline(&mut dev, ShaderId::Add)?,
            copy: cached_pipeline(&mut dev, ShaderId::Copy)?,
            argmax: if emb_spec_kind.is_some() {
                Some(cached_pipeline(&mut dev, ShaderId::Argmax)?)
            } else {
                None
            },
            embed_row: if emb_spec_kind.is_some() {
                Some(cached_pipeline(&mut dev, ShaderId::EmbedRow)?)
            } else {
                None
            },
        };
        let compile_ms = dev.queue.now_ms().saturating_sub(t);
        let x_in_stride = c
            .dim
            .checked_mul(4)
            .and_then(|b| b.checked_next_multiple_of(256))
            .ok_or_else(|| "x_in_stride overflow".to_string())?;
        let logits_stride = c
            .vocab
            .checked_mul(4)
            .and_then(|b| b.checked_next_multiple_of(256))
            .ok_or_else(|| "logits_stride overflow".to_string())?;
        let io_budget = (device_usable / 4).max((x_in_stride as u64).saturating_add(logits_stride as u64));
        let x_in_cap = ((io_budget / 2) / x_in_stride as u64).clamp(1, BATCH as u64) as usize;
        let logits_cap = ((io_budget / 2) / logits_stride as u64).clamp(1, BATCH as u64) as usize;
        let x_in = dev
            .create_buffer((x_in_cap * x_in_stride) as u64)
            .map_err(e("x_in"))?;
        let logits_out = dev
            .create_buffer((logits_cap * logits_stride) as u64)
            .map_err(e("logits_out"))?;
        let tok_cur = dev.create_buffer(4).map_err(e("tok_cur"))?;
        let tok_out = dev
            .create_buffer((GREEDY_BATCH * 4) as u64)
            .map_err(e("tok_out"))?;

        let (elope_inst, source, gguf_range, chunk_size) = match opts {
            Some(o) if hw_elope => {
                let elope = Elope::new(&mut dev, o.slots).ok();
                (
                    elope,
                    Some(o.source),
                    Some((o.gguf_bytes.as_ptr() as usize, o.gguf_bytes.len())),
                    o.chunk_size,
                )
            }
            Some(o) => (None, Some(o.source), None, o.chunk_size),
            None => (None, None, None, ElopeChunkSize::MiB16),
        };

        let mut ld = Loader {
            copy: StagedCopy {
                pipes: &pipes,
                staging,
                pending: Vec::with_capacity(MAX_PENDING_COPIES),
                scratch: Vec::with_capacity(STAGE_SCRATCH_WORDS),
                staged: 0,
                staging_ms: 0,
                gpu_ms: 0,
            },
            elope: ElopeWeightLoader::new(elope_inst, chunk_size, staging.bytes),
            source,
            gguf_range,
            vram,
            placed: HashMap::with_capacity(mats.len() + 1),
            weight_bytes: 0,
        };
        if let (Some(d), Some(plan)) = (direct.as_mut(), &plan) {
            if let Err(why) = ld.direct(&mut dev, d, &mats, plan) {
                dev.queue.log(&format!("[zebra.gpu] drive off why={why}"));
                ld.vram.used = 0;
            }
        }
        // The staging area is the first slot: the drive is done with it.
        drop(direct);
        if file.is_some() && ld.placed.is_empty() {
            m.present();
        }
        let mut layers = Vec::with_capacity(m.layers.len());
        for l in &m.layers {
            let Ffn::Dense { gate, up, down } = &l.ffn else {
                unreachable!()
            };
            layers.push(LayerW {
                attn_norm: ld.vec(&mut dev, &l.attn_norm)?,
                wq: ld.wt(&mut dev, &l.wq)?,
                wk: ld.wt(&mut dev, &l.wk)?,
                wv: ld.wt(&mut dev, &l.wv)?,
                wo: ld.wt(&mut dev, &l.wo)?,
                bq: ld.opt(&mut dev, &l.bq)?,
                bk: ld.opt(&mut dev, &l.bk)?,
                bv: ld.opt(&mut dev, &l.bv)?,
                q_norm: ld.opt(&mut dev, &l.q_norm)?,
                k_norm: ld.opt(&mut dev, &l.k_norm)?,
                ffn_norm: ld.vec(&mut dev, &l.ffn_norm)?,
                gate: ld.wt(&mut dev, gate)?,
                up: ld.wt(&mut dev, up)?,
                down: ld.wt(&mut dev, down)?,
            });
        }
        let out_norm = ld.vec(&mut dev, &m.out_norm)?;
        let output = ld.wt(&mut dev, &m.output)?;
        let embed = match emb_spec_kind {
            Some((kind, bits, group, head)) => {
                let buf = ld.wt(&mut dev, &m.embed)?.buf;
                Some(EmbedSpec {
                    buf,
                    kind,
                    bits,
                    group,
                    head,
                    scale_bits: c.embed_scale.to_bits(),
                })
            }
            None => None,
        };
        let freqs = ld.vec(&mut dev, &m.freqs)?;
        ld.flush(&mut dev)?;
        let v = &mut ld.vram;
        let acts = Acts {
            x: v.take(c.dim * 4)?,
            xb: v.take(c.dim * 4)?,
            xb2: v.take(c.dim * 4)?,
            q: v.take(q_dim * 4)?,
            k: v.take(kvd * 4)?,
            v: v.take(kvd * 4)?,
            att: v.take(q_dim * 4)?,
            hb: v.take(c.ff * 4)?,
            hb2: v.take(c.ff * 4)?,
            sc: v.take(shape.heads * ctx * 4)?,
            logits: v.take(c.vocab * 4)?,
            kc: v.take(c.layers * ctx * kvd * 2)?,
            vc: v.take(c.layers * ctx * kvd * 2)?,
            x_in,
            x_in_stride,
            x_in_cap,
            logits_out,
            logits_stride,
            logits_cap,
            tok_cur,
            tok_out,
        };
        let (weight_bytes, vram_used) = (ld.weight_bytes, ld.vram.used);
        dev.queue.log(&format!(
            "[zebra.gpu] load parts_ms: sysmem={} vram={} compile={} staging={} gpu_copy={}",
            sysmem_ms, vram_ms, compile_ms, ld.copy.staging_ms, ld.copy.gpu_ms
        ));
        let elope_stats = ld.elope.stats();
        let elope_inst = ld.elope;
        drop(ld.placed);
        drop(ld.copy);
        elope_inst.close(&mut dev)?;

        let dispatches_per_tok = 4
            + m.layers
                .iter()
                .map(|l| {
                    16 + usize::from(l.bq.is_some())
                        + usize::from(l.bk.is_some())
                        + usize::from(l.bv.is_some())
                        + usize::from(l.q_norm.is_some())
                        + usize::from(l.k_norm.is_some())
                })
                .sum::<usize>();
        // Reserve 1/4 heap headroom plus segment header/tail slack; segment word ceiling is enforced in `pass_batched`.
        let prefill_heap_budget =
            device_usable.saturating_sub(dev.used()).saturating_sub(4096) * 3 / 4;
        let line = format!(
            "[zebra.gpu] loaded layers={} weights_mib={} vram_mib={} pieces={} ctx={} elope_chunks={} elope_mib={} fallback_mib={} ms={}",
            c.layers,
            weight_bytes >> 20,
            vram_used >> 20,
            dev.queue.pieces(),
            ctx,
            elope_stats.elope_chunks,
            elope_stats.elope_bytes >> 20,
            elope_stats.fallback_bytes >> 20,
            dev.queue.now_ms().saturating_sub(t0)
        );
        dev.queue.log(&line);
        let st = St {
            pipes,
            staging,
            layers,
            out_norm,
            output,
            embed,
            freqs,
            acts,
            shape,
            prefill_heap_budget,
            dispatches_per_tok,
        };
        let inner = Inner {
            dev,
            st,
            busy: false,
            rate: (0, 0),
            timing_on: false,
            timing: StepTiming::default(),
            x_scratch: Vec::with_capacity(c.dim),
            logits_scratch: Vec::with_capacity(c.vocab),
            kv_scratch: Vec::new(),
            dispatch_stats: DispatchStats::default(),
            elope_stats,
        };
        Ok(Arc::new(SatinModel {
            weight_bytes,
            inner: Arc::new(Mutex::new(inner)),
            ctx,
        }))
    }

    /// Cumulative sequential vs batched GPU submit statistics across runs on this model.
    pub fn dispatch_stats(&self) -> DispatchStats {
        self.inner.lock().map(|g| g.dispatch_stats).unwrap_or_default()
    }

    /// Exact `sex-elope` direct load vs `copy.comp` fallback statistics for this model.
    pub fn elope_stats(&self) -> ElopeLoadStats {
        self.inner.lock().map(|g| g.elope_stats).unwrap_or_default()
    }
}

impl<P: Platform> GpuBackend for SatinModel<P> {
    fn device(&self) -> String {
        "RTX 3070 (Satin, Bobbin)".into()
    }
    fn weight_bytes(&self) -> usize {
        self.weight_bytes
    }
    fn max_ctx(&self) -> usize {
        self.ctx
    }
    fn seq(&self, ctx: usize) -> Result<Box<dyn Accel>, String> {
        if ctx > self.ctx {
            return Err(format!("context {ctx} is past the GPU cache's {}", self.ctx));
        }
        let mut g = self
            .inner
            .lock()
            .map_err(|_| "GPU lock poisoned".to_string())?;
        if g.busy {
            return Err("the GPU's one sequence is in use".into());
        }
        g.busy = true;
        Ok(Box::new(SatinSeq::<P> {
            inner: self.inner.clone(),
            ctx: self.ctx,
        }))
    }
}

/// A sequence on the RTX: the one KV cache (sized for the load's context).
pub struct SatinSeq<P: Platform> {
    inner: Arc<Mutex<Inner<P>>>,
    /// Positions per layer in the cache (its row pitch).
    ctx: usize,
}

impl<P: Platform> Drop for SatinSeq<P> {
    fn drop(&mut self) {
        if let Ok(mut g) = self.inner.lock() {
            g.flush_rate();
            g.busy = false;
        }
    }
}

fn fatal<P: Platform>(g: &Inner<P>, what: &str, why: String) -> ! {
    g.dev
        .queue
        .log(&format!("[zebra.gpu] fail step={what} why={why}"));
    std::process::exit(3)
}

impl<P: Platform> Accel for SatinSeq<P> {
    fn run(
        &mut self,
        pos: usize,
        x: &[f32],
        mut all: Option<&mut [f32]>,
        mut last: Option<&mut [f32]>,
    ) {
        let mut g = self.inner.lock().unwrap();
        let began = g.dev.queue.now_ms();
        let (dim, vocab) = (g.st.shape.dim, g.st.shape.vocab);
        let n = x.len() / dim;
        if n == 0 {
            return;
        }
        // Keep the single-token decode path 100% intact, with zero per-token heap allocation.
        if n == 1 {
            let r = match (all.as_deref_mut(), last.as_deref_mut()) {
                (Some(a), Some(l)) => {
                    if a.len() < vocab || l.len() < vocab {
                        Err(format!("output slice too small for vocab {vocab}"))
                    } else {
                        let r = g.pass(pos, self.ctx, &x[..dim], Some(&mut a[..vocab]));
                        if r.is_ok() {
                            l[..vocab].copy_from_slice(&a[..vocab]);
                        }
                        r
                    }
                }
                (Some(a), None) => {
                    if a.len() < vocab {
                        Err(format!("all output slice too small for vocab {vocab}"))
                    } else {
                        g.pass(pos, self.ctx, &x[..dim], Some(&mut a[..vocab]))
                    }
                }
                (None, Some(l)) => {
                    if l.len() < vocab {
                        Err(format!("last output slice too small for vocab {vocab}"))
                    } else {
                        g.pass(pos, self.ctx, &x[..dim], Some(&mut l[..vocab]))
                    }
                }
                (None, None) => g.pass(pos, self.ctx, &x[..dim], None),
            };
            if let Err(why) = r {
                fatal(&g, "pass", why);
            }
        } else if let Err(why) = g.pass_batched(pos, self.ctx, x, all, last) {
            fatal(&g, "prefill_batch", why);
        }
        let ms = g.dev.queue.now_ms().saturating_sub(began);
        g.count(n, ms);
    }

    fn batch(&self) -> usize {
        BATCH
    }

    fn greedy_batch(&self) -> usize {
        let g = self.inner.lock().unwrap();
        if g.st.embed.is_some() {
            GREEDY_BATCH
        } else {
            0
        }
    }

    fn run_greedy_batch(
        &mut self,
        pos: usize,
        first: u32,
        steps: usize,
        stop_ids: &[u32],
        out: &mut Vec<u32>,
    ) -> Option<GreedyBatchOutcome> {
        if steps == 0 {
            return Some(GreedyBatchOutcome {
                ran: 0,
                stopped: false,
            });
        }
        let mut g = self.inner.lock().unwrap();
        let emb = g.st.embed?;
        if steps > GREEDY_BATCH || pos.checked_add(steps).map_or(true, |end| end > self.ctx) {
            return None;
        }
        let began = g.dev.queue.now_ms();
        let outcome = match g.greedy_batch_run(emb, pos, self.ctx, first, steps, stop_ids, out) {
            Ok(o) => o,
            Err(why) => fatal(&g, "greedy_batch", why),
        };
        let ms = g.dev.queue.now_ms().saturating_sub(began);
        g.count(outcome.ran, ms);
        Some(outcome)
    }

    fn set_timing(&mut self, on: bool) {
        let mut g = self.inner.lock().unwrap();
        g.timing_on = on;
        if !on {
            g.timing = StepTiming::default();
        }
    }

    fn take_timing(&mut self) -> StepTiming {
        let mut g = self.inner.lock().unwrap();
        core::mem::take(&mut g.timing)
    }

    fn kv_save(&self, n: usize, k: &mut Vec<u16>, v: &mut Vec<u16>) {
        let mut g = self.inner.lock().unwrap();
        let layers = g.st.shape.layers;
        if let Err(why) = g.kv_save_range(self.ctx, 0, layers, n, k, v) {
            fatal(&g, "kv_save", why);
        }
    }

    fn kv_restore(&mut self, saved_n: usize, n: usize, k: &[u16], v: &[u16]) {
        let mut g = self.inner.lock().unwrap();
        let layers = g.st.shape.layers;
        if let Err(why) = g.kv_restore_range(self.ctx, 0, layers, saved_n, n, k, v) {
            fatal(&g, "kv_restore", why);
        }
    }

    fn kv_shape(&self) -> (usize, usize) {
        let g = self.inner.lock().unwrap();
        (g.st.shape.layers, g.st.shape.kvd())
    }

    fn kv_save_layer(&self, l: usize, n: usize, k: &mut Vec<u16>, v: &mut Vec<u16>) {
        let mut g = self.inner.lock().unwrap();
        if let Err(why) = g.kv_save_range(self.ctx, l, l.saturating_add(1), n, k, v) {
            fatal(&g, "kv_save", why);
        }
    }

    fn kv_restore_layer(&mut self, l: usize, n: usize, k: &[u16], v: &[u16]) {
        let mut g = self.inner.lock().unwrap();
        if let Err(why) = g.kv_restore_range(self.ctx, l, l.saturating_add(1), n, n, k, v) {
            fatal(&g, "kv_restore", why);
        }
    }
}
