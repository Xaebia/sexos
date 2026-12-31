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
use std::sync::{Arc, Mutex};

pub mod elope_loader;
pub mod prefill;

use elope_loader::{ElopeChunkSize, ElopeLoadStats, ElopeWeightLoader};
use prefill::{DispatchStats, PrefillConfig, PrefillPlanner};
use sex_satin::device::{Buffer, Commands, Device, Pipeline};
use sex_elope::{Elope, Source, BLOCK};
use sex_satin::device::Queue;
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
    let starts = mats.iter().map(|m| file.offset(m.data).filter(|at| at % 16 == 0).map(|at| at as u64)).collect::<Option<Vec<u64>>>()?;
    let mut parts: Vec<(u64, u64)> = mats
        .iter()
        .zip(&starts)
        .map(|(m, &at)| (at / BLOCK * BLOCK, (at + m.data.len() as u64).next_multiple_of(BLOCK).min(len)))
        .collect();
    parts.sort_unstable();
    let mut out: Vec<Span> = Vec::new();
    for (start, end) in parts {
        match out.last_mut() {
            Some(s) if start <= s.offset + s.bytes + SPAN_GAP => s.bytes = s.bytes.max(end - s.offset),
            _ => out.push(Span { offset: start, bytes: end - start }),
        }
    }
    Some((out, starts))
}

fn round(bytes: u64) -> u64 {
    (bytes + 255) & !255
}

struct Pipes {
    rms_norm: Pipeline,
    q4k: Pipeline,
    q6k: Pipeline,
    a4: Pipeline,
    affine: Pipeline,
    rope: Pipeline,
    kv_store: Pipeline,
    attention: Pipeline,
    silu_mul: Pipeline,
    add: Pipeline,
    copy: Pipeline,
    argmax: Pipeline,
    embed_row: Pipeline,
}

#[derive(Clone, Copy)]
struct EmbedSpec {
    buf: Buffer,
    kind: u32,
    bits: u32,
    group: u32,
    head: u32,
    scale: f32,
}

#[derive(Clone, Copy)]
struct Wt {
    buf: Buffer,
    ty: GgmlType,
    cols: u32,
    rows: u32,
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
    ff: usize,
    vocab: usize,
    rope_dim: usize,
    rope_mode: u32,
    eps: f32,
    scale: f32,
}

impl Shape {
    fn kvd(&self) -> usize {
        self.kv_heads * self.head_dim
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
    /// Reusable host staging vector for reading logits back.
    logits_scratch: Vec<u32>,
    dispatch_stats: DispatchStats,
    elope_stats: ElopeLoadStats,
}

/// Positions between `[zebra.gpu] rate` lines.
const RATE_EVERY: usize = 16;

impl<P: Platform> Inner<P> {
    fn count(&mut self, positions: usize, ms: u64) {
        self.rate.0 += positions;
        self.rate.1 += ms;
        if self.rate.0 >= RATE_EVERY {
            self.flush_rate();
        }
    }
    fn flush_rate(&mut self) {
        let (n, ms) = core::mem::take(&mut self.rate);
        if n > 0 {
            let per_s = n as u64 * 1000 / ms.max(1);
            self.dev.queue.log(&format!("[zebra.gpu] rate positions={n} ms={ms} per_s={per_s}"));
        }
    }
}

// SAFETY: the raw pointers inside (ring and status pages of this program's own GPU
// session) are only used under the backend's mutex.
unsafe impl<P: Platform> Send for Inner<P> {}

/// A bump allocator over one VRAM region.
struct Vram {
    region: Region,
    used: u64,
}

impl Vram {
    fn take(&mut self, bytes: usize) -> Result<Buffer, String> {
        let bytes = (bytes as u64).max(4).next_multiple_of(4);
        let at = (self.used + 255) & !255;
        let end = at + bytes;
        if end > self.region.bytes {
            return Err(format!("VRAM plan short: {} of {} bytes", end, self.region.bytes));
        }
        self.used = end;
        Ok(Buffer { va: self.region.va + at, bytes })
    }
}

fn e<T: core::fmt::Debug>(what: &str) -> impl FnOnce(T) -> String + '_ {
    move |x| format!("{what}: {x:?}")
}

fn groups(n: usize, per: usize) -> [u32; 3] {
    [n.div_ceil(per) as u32, 1, 1]
}



impl St {
    fn copy<P: Platform>(&self, c: &mut Commands, dev: &mut Device<P>, dst: Buffer, src: Buffer, words: usize) -> Result<(), String> {
        c.dispatch(dev, &self.pipes.copy, &[&dst, &src], &[words as u32], groups(words, 256)).map_err(e("copy"))
    }

    fn matvec<P: Platform>(&self, c: &mut Commands, dev: &mut Device<P>, w: &Wt, x: &Buffer, y: &Buffer) -> Result<(), String> {
        let p = match w.ty {
            GgmlType::Q4_K => &self.pipes.q4k,
            GgmlType::Q6_K => &self.pipes.q6k,
            GgmlType::A4_64 => &self.pipes.a4,
            GgmlType::Affine(a) => {
                let push = [w.cols, w.rows, a.bits as u32, a.group as u32, a.head as u32];
                return c.dispatch(dev, &self.pipes.affine, &[&w.buf, x, y], &push, groups(w.rows as usize, 4)).map_err(e("matvec"));
            }
            t => return Err(format!("matvec {t:?}")),
        };
        c.dispatch(dev, p, &[&w.buf, x, y], &[w.cols, w.rows], groups(w.rows as usize, 4)).map_err(e("matvec"))
    }

    fn norm<P: Platform>(&self, c: &mut Commands, dev: &mut Device<P>, x: &Buffer, w: &Buffer, y: &Buffer, n: usize, vectors: usize) -> Result<(), String> {
        let push = [n as u32, self.shape.eps.to_bits()];
        c.dispatch(dev, &self.pipes.rms_norm, &[x, w, y], &push, [vectors as u32, 1, 1]).map_err(e("rms_norm"))
    }

    fn add<P: Platform>(&self, c: &mut Commands, dev: &mut Device<P>, y: &Buffer, x: &Buffer, n: usize) -> Result<(), String> {
        c.dispatch(dev, &self.pipes.add, &[y, x], &[n as u32], groups(n, 256)).map_err(e("add"))
    }

    /// Records the transformer layers (from `a.x` onward) at `pos`; with `logits` runs
    /// the final norm and output projection into `a.logits` (without copying out).
    fn record_body<P: Platform>(&self, c: &mut Commands, dev: &mut Device<P>, pos: usize, ctx: usize, logits: bool) -> Result<(), String> {
        let s = &self.shape;
        let a = &self.acts;
        let (hd, kvd) = (s.head_dim, s.kvd());
        for (li, l) in self.layers.iter().enumerate() {
            self.norm(c, dev, &a.x, &l.attn_norm, &a.xb, s.dim, 1)?;
            self.matvec(c, dev, &l.wq, &a.xb, &a.q)?;
            self.matvec(c, dev, &l.wk, &a.xb, &a.k)?;
            self.matvec(c, dev, &l.wv, &a.xb, &a.v)?;
            if let Some(b) = &l.bq {
                self.add(c, dev, &a.q, b, s.heads * hd)?;
            }
            if let Some(b) = &l.bk {
                self.add(c, dev, &a.k, b, kvd)?;
            }
            if let Some(b) = &l.bv {
                self.add(c, dev, &a.v, b, kvd)?;
            }
            if let Some(w) = &l.q_norm {
                self.norm(c, dev, &a.q, w, &a.q, hd, s.heads)?;
            }
            if let Some(w) = &l.k_norm {
                self.norm(c, dev, &a.k, w, &a.k, hd, s.kv_heads)?;
            }
            for (buf, heads) in [(&a.q, s.heads), (&a.k, s.kv_heads)] {
                let push = [heads as u32, hd as u32, s.rope_dim as u32, pos as u32, s.rope_mode];
                c.dispatch(dev, &self.pipes.rope, &[buf, &self.freqs], &push, groups(heads * s.rope_dim / 2, 64))
                    .map_err(e("rope"))?;
            }
            let base = (li * ctx * kvd) as u32;
            let push = [kvd as u32, base + (pos * kvd) as u32];
            c.dispatch(dev, &self.pipes.kv_store, &[&a.k, &a.v, &a.kc, &a.vc], &push, groups(kvd, 64)).map_err(e("kv_store"))?;
            let push = [hd as u32, (s.heads / s.kv_heads) as u32, kvd as u32, (pos + 1) as u32, ctx as u32, s.scale.to_bits(), base];
            c.dispatch(dev, &self.pipes.attention, &[&a.q, &a.kc, &a.vc, &a.sc, &a.att], &push, [s.heads as u32, 1, 1])
                .map_err(e("attention"))?;
            self.matvec(c, dev, &l.wo, &a.att, &a.xb2)?;
            self.add(c, dev, &a.x, &a.xb2, s.dim)?;
            self.norm(c, dev, &a.x, &l.ffn_norm, &a.xb, s.dim, 1)?;
            self.matvec(c, dev, &l.gate, &a.xb, &a.hb)?;
            self.matvec(c, dev, &l.up, &a.xb, &a.hb2)?;
            c.dispatch(dev, &self.pipes.silu_mul, &[&a.hb, &a.hb2], &[s.ff as u32], groups(s.ff, 256)).map_err(e("silu_mul"))?;
            self.matvec(c, dev, &l.down, &a.hb, &a.xb2)?;
            self.add(c, dev, &a.x, &a.xb2, s.dim)?;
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
        let x_src = Buffer {
            va: a.x_in.va + (x_slot * a.x_in_stride) as u64,
            bytes: (s.dim * 4) as u64,
        };
        self.copy(c, dev, a.x, x_src, s.dim)?;
        self.record_body(c, dev, pos, ctx, logits_slot.is_some())?;
        if let Some(l_slot) = logits_slot {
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
    fn record<P: Platform>(&self, dev: &mut Device<P>, pos: usize, ctx: usize, logits: bool) -> Result<Commands, String> {
        let mut c = dev.commands();
        self.record_token_into(&mut c, dev, pos, ctx, 0, if logits { Some(0) } else { None })?;
        Ok(c)
    }

    /// Records `steps` chained greedy decode steps starting at `pos` into one command
    /// buffer: `embed_row(tok_cur[0])` -> layers -> `argmax` -> `tok_cur[0], tok_out[step]`.
    fn record_greedy_batch<P: Platform>(&self, dev: &mut Device<P>, emb: EmbedSpec, pos: usize, ctx: usize, steps: usize) -> Result<Commands, String> {
        let s = &self.shape;
        let a = &self.acts;
        let mut c = dev.commands();
        for step in 0..steps {
            let push = [s.dim as u32, emb.kind, emb.bits, emb.group, emb.head, emb.scale.to_bits()];
            c.dispatch(dev, &self.pipes.embed_row, &[&emb.buf, &a.tok_cur, &a.x], &push, groups(s.dim, 256))
                .map_err(e("embed_row"))?;
            self.record_body(&mut c, dev, pos + step, ctx, true)?;
            let push = [s.vocab as u32, step as u32];
            c.dispatch(dev, &self.pipes.argmax, &[&a.logits, &a.tok_cur, &a.tok_out], &push, [1, 1, 1])
                .map_err(e("argmax"))?;
        }
        Ok(c)
    }
}

impl<P: Platform> Inner<P> {
    fn pass(&mut self, pos: usize, ctx: usize, x: &[f32], out: Option<&mut [f32]>) -> Result<(), String> {
        let bits: Vec<u32> = x.iter().map(|v| v.to_bits()).collect();
        let Inner { dev, st, timing_on, timing, logits_scratch, dispatch_stats, .. } = self;
        let t0 = if *timing_on { dev.queue.now_ns() } else { 0 };
        dev.write(&st.acts.x_in, 0, &bits).map_err(e("x_in"))?;
        let c = st.record(dev, pos, ctx, out.is_some())?;
        let flight = dev.start(c).map_err(e("submit"))?;
        let t1 = if *timing_on { dev.queue.now_ns() } else { 0 };
        dev.finish(flight).map_err(e("wait"))?;
        let t2 = if *timing_on { dev.queue.now_ns() } else { 0 };
        if let Some(out) = out {
            logits_scratch.resize(st.shape.vocab, 0u32);
            dev.read(&st.acts.logits_out, 0, logits_scratch).map_err(e("logits"))?;
            for (o, &w) in out.iter_mut().zip(logits_scratch.iter()) {
                *o = f32::from_bits(w);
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
        let Inner { dev, st, dispatch_stats, .. } = self;
        let (dim, vocab) = (st.shape.dim, st.shape.vocab);
        let n = x.len() / dim;
        let x_stride_words = st.acts.x_in_stride / 4;
        let l_stride_words = st.acts.logits_stride / 4;
        const HEAP_BYTES_PER_DISPATCH: u64 = 2048; // 768 root + 256 QMD + 992 push words (+ align slack)
        const MAX_WORDS_PER_DISPATCH: u64 = 256;
        const GPFIFO_MAX_SEGMENT_WORDS: u64 = (1 << 21) - 1;
        let dispatches = (st.dispatches_per_tok as u64).max(1);
        let max_by_segment = ((GPFIFO_MAX_SEGMENT_WORDS - 64) / (dispatches * MAX_WORDS_PER_DISPATCH)).max(1) as usize;
        let batch_cap = if all.is_some() {
            st.acts.x_in_cap.min(st.acts.logits_cap)
        } else {
            st.acts.x_in_cap
        }
        .min(max_by_segment);
        let bytes_per_tok = dispatches.saturating_mul(HEAP_BYTES_PER_DISPATCH).max(HEAP_BYTES_PER_DISPATCH);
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
        let plan = PrefillPlanner::plan(&cfg, pos as u64, n as u64).map_err(|err| format!("prefill plan: {err}"))?;

        let total_chunks = plan.chunks.len();
        for (chunk_idx, chunk) in plan.chunks.iter().enumerate() {
            let cnt = chunk.token_count as usize;
            let off = chunk.token_offset;
            let write_words = (cnt - 1) * x_stride_words + dim;
            let mut bits = vec![0u32; write_words];
            for t in 0..cnt {
                let src = &x[(off + t) * dim..(off + t + 1) * dim];
                let dst = &mut bits[t * x_stride_words..t * x_stride_words + dim];
                for (d, v) in dst.iter_mut().zip(src) {
                    *d = v.to_bits();
                }
            }
            dev.write(&st.acts.x_in, 0, &bits).map_err(e("x_in batch"))?;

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
                let mut raw = vec![0u32; read_words];
                dev.read(&st.acts.logits_out, 0, &mut raw).map_err(e("logits batch"))?;
                for t in 0..cnt {
                    let src = &raw[t * l_stride_words..t * l_stride_words + vocab];
                    let dst = &mut a[(off + t) * vocab..(off + t + 1) * vocab];
                    for (o, &w) in dst.iter_mut().zip(src) {
                        *o = f32::from_bits(w);
                    }
                }
            } else if chunk_idx + 1 == total_chunks {
                if let Some(l) = last.as_deref_mut() {
                    let mut raw = vec![0u32; vocab];
                    dev.read(&st.acts.logits_out, 0, &mut raw).map_err(e("logits last"))?;
                    for (o, w) in l.iter_mut().zip(raw) {
                        *o = f32::from_bits(w);
                    }
                }
            }
        }
        if let (Some(a), Some(l)) = (all, last) {
            l.copy_from_slice(&a[(n - 1) * vocab..n * vocab]);
        }
        dispatch_stats.record(n as u64, plan.batched_submits(), false);
        Ok(())
    }

    fn greedy_batch_run(&mut self, emb: EmbedSpec, pos: usize, ctx: usize, first: u32, steps: usize, stop_ids: &[u32], out: &mut Vec<u32>) -> Result<GreedyBatchOutcome, String> {
        let Inner { dev, st, timing_on, timing, .. } = self;
        let t0 = if *timing_on { dev.queue.now_ns() } else { 0 };
        dev.write(&st.acts.tok_cur, 0, &[first]).map_err(e("tok_cur"))?;
        let c = st.record_greedy_batch(dev, emb, pos, ctx, steps)?;
        let flight = dev.start(c).map_err(e("batch submit"))?;
        let t1 = if *timing_on { dev.queue.now_ns() } else { 0 };
        dev.finish(flight).map_err(e("batch wait"))?;
        let t2 = if *timing_on { dev.queue.now_ns() } else { 0 };
        let mut ids = [0u32; GREEDY_BATCH];
        dev.read(&st.acts.tok_out, 0, &mut ids[..steps]).map_err(e("tok_out"))?;
        let mut outcome = GreedyBatchOutcome { ran: steps, stopped: false };
        for (k, &tok) in ids[..steps].iter().enumerate() {
            if stop_ids.contains(&tok) {
                outcome = GreedyBatchOutcome { ran: k + 1, stopped: true };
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
    fn read_halves(&mut self, cache: Buffer, first: usize, n: usize, out: &mut Vec<u16>) -> Result<(), String> {
        let staging = self.st.staging;
        let mut done = 0;
        while done < n {
            // Whole words: `first` and the cache rows are even (kv_dim is).
            let take = (n - done).min(staging.bytes as usize / 2);
            let src = Buffer { va: cache.va + ((first + done) * 2) as u64, bytes: (take * 2) as u64 };
            let dst = Buffer { va: staging.va, bytes: (take * 2) as u64 };
            self.copy_one(dst, src, take.div_ceil(2))?;
            let mut w = vec![0u32; take.div_ceil(2)];
            self.dev.queue.read(staging.va, &mut w);
            out.extend(w.iter().flat_map(|w| [*w as u16, (*w >> 16) as u16]).take(take));
            done += take;
        }
        Ok(())
    }

    fn write_halves(&mut self, cache: Buffer, first: usize, h: &[u16]) -> Result<(), String> {
        let staging = self.st.staging;
        let mut done = 0;
        while done < h.len() {
            let take = (h.len() - done).min(staging.bytes as usize / 2);
            let part = &h[done..done + take];
            let w: Vec<u32> = part.chunks(2).map(|c| c[0] as u32 | (c.get(1).copied().unwrap_or(0) as u32) << 16).collect();
            self.dev.queue.write(staging.va, &w);
            let dst = Buffer { va: cache.va + ((first + done) * 2) as u64, bytes: (take * 2) as u64 };
            let src = Buffer { va: staging.va, bytes: (take * 2) as u64 };
            self.copy_one(dst, src, take.div_ceil(2))?;
            done += take;
        }
        Ok(())
    }
}

struct StagedCopy<'p> {
    pipes: &'p Pipes,
    staging: Region,
    pending: Vec<(Buffer, Buffer, usize)>,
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
            c.dispatch(dev, &self.pipes.copy, &[&d, &s], &[n as u32], groups(n, 256)).map_err(e("upload"))?;
        }
        dev.submit(c).map_err(e("upload submit"))?;
        self.gpu_ms += dev.queue.now_ms().saturating_sub(t);
        self.pending.clear();
        self.staged = 0;
        Ok(())
    }

    fn upload<P: Platform>(&mut self, dev: &mut Device<P>, dst: Buffer, bytes: &[u8]) -> Result<(), String> {
        let mut done = 0usize;
        while done < bytes.len() {
            let room = (self.staging.bytes - self.staged) as usize;
            if room < 4096 {
                self.flush(dev)?;
                continue;
            }
            let take = (bytes.len() - done).min(room & !3);
            let words = take.div_ceil(4);
            let t = dev.queue.now_ms();
            let at = self.staging.va + self.staged;
            let piece = &bytes[done..done + take];
            // SAFETY: any four bytes are a u32. Weights lie aligned in the file and go
            // straight into staging; anything else takes a small detour.
            match unsafe { piece.align_to::<u32>() } {
                ([], words, []) => dev.queue.write(at, words),
                _ => {
                    for (i, part) in piece.chunks(4 << 10).enumerate() {
                        let w: Vec<u32> = part
                            .chunks(4)
                            .map(|c| {
                                let mut b = [0u8; 4];
                                b[..c.len()].copy_from_slice(c);
                                u32::from_le_bytes(b)
                            })
                            .collect();
                        dev.queue.write(at + (i << 12) as u64, &w);
                    }
                }
            }
            self.staging_ms += dev.queue.now_ms().saturating_sub(t);
            let s = Buffer { va: self.staging.va + self.staged, bytes: (words * 4) as u64 };
            let d = Buffer { va: dst.va + done as u64, bytes: (words * 4) as u64 };
            self.pending.push((d, s, words));
            self.staged = (self.staged + (words * 4) as u64 + 255) & !255;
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
    placed: Vec<(*const u8, Buffer)>,
    weight_bytes: usize,
}

impl<S: Source> Loader<'_, '_, S> {
    /// The matrices from the drive straight into VRAM, each block checked there. On an
    /// error nothing is placed.
    fn direct<P: Platform>(&mut self, dev: &mut Device<P>, from: &mut Direct, mats: &[&Mat<'_>], plan: &(Vec<Span>, Vec<u64>)) -> Result<(), String> {
        let t = dev.queue.now_ms();
        let slots: Vec<Buffer> = from.slots.iter().map(|r| Buffer { va: r.va, bytes: r.bytes }).collect();
        let mut elope = Elope::new(dev, &slots).map_err(e("loader"))?;
        let mut placed: Vec<(Span, Buffer)> = Vec::new();
        let (mut sealed, mut pieces, mut again) = (0, 0, 0);
        let mut done = Ok(());
        for s in &plan.0 {
            let r = self.vram.take(s.bytes as usize).and_then(|to| {
                let r = elope.load(dev, &mut from.source, s.offset, s.bytes, to).map_err(e("load"))?;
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
            if self.placed.iter().any(|(p, _)| *p == m.data.as_ptr()) {
                continue;
            }
            let (s, to) = placed.iter().rfind(|(s, _)| s.offset <= at).ok_or("a matrix outside the plan")?;
            self.placed.push((m.data.as_ptr(), Buffer { va: to.va + (at - s.offset), bytes: m.data.len() as u64 }));
            self.weight_bytes += m.data.len();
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
        let buf = match self.placed.iter().find(|(p, _)| *p == w.data.as_ptr()) {
            Some(&(_, b)) => b,
            None => {
                let b = self.vram.take(w.data.len())?;
                let f_off = self.file_offset(w.data);
                let Loader { copy, elope, source, .. } = self;
                elope.stream_tensor(dev, source.as_deref_mut(), f_off, b, w.data, |d, seg_dst, seg_bytes| {
                    copy.upload(d, seg_dst, seg_bytes)
                })?;
                copy.flush(dev)?;
                self.placed.push((w.data.as_ptr(), b));
                self.weight_bytes += w.data.len();
                b
            }
        };
        Ok(Wt { buf, ty: w.ty, cols: w.cols as u32, rows: w.rows as u32 })
    }

    fn vec<P: Platform>(&mut self, dev: &mut Device<P>, v: &[f32]) -> Result<Buffer, String> {
        let b = self.vram.take(v.len() * 4)?;
        let bytes: Vec<u8> = v.iter().flat_map(|f| f.to_le_bytes()).collect();
        self.copy.upload(dev, b, &bytes)?;
        Ok(b)
    }

    fn opt<P: Platform>(&mut self, dev: &mut Device<P>, v: &Option<Vec<f32>>) -> Result<Option<Buffer>, String> {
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
    fn read(&mut self, _offset: u64, _slot: usize, _bytes: u64, _raw: bool, _sums: &mut [u8]) -> Result<sex_elope::Got, u64> {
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
    match m.ty {
        GgmlType::Q4_K | GgmlType::Q6_K if m.cols % 256 == 0 => Ok(()),
        GgmlType::A4_64 if m.cols % 64 == 0 => Ok(()),
        GgmlType::Affine(a) if m.cols % a.group as usize == 0 => Ok(()),
        t => Err(format!("{t:?} {}x{} matrices are not on the GPU yet", m.rows, m.cols)),
    }
}

/// Maps `token_embd.weight` to `embed_row.comp` push constants `(kind, bits, group, head)`.
/// Returns `None` if the layout is not supported or exceeds 32-bit byte addressing.
fn embed_kind(m: &Mat<'_>) -> Option<(u32, u32, u32, u32)> {
    if m.data.len() >= (1usize << 32) {
        return None;
    }
    match m.ty {
        GgmlType::Q4_K if m.cols % 256 == 0 => Some((0, 0, 0, 0)),
        GgmlType::Q6_K if m.cols % 256 == 0 => Some((1, 0, 0, 0)),
        GgmlType::A4_64 if m.cols % 64 == 0 => Some((2, 0, 0, 0)),
        GgmlType::Affine(a) if m.cols % a.group as usize == 0 => Some((3, a.bits as u32, a.group as u32, a.head as u32)),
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
    pub fn from_file(m: &Model<'_>, file: &ModelFile<'_>, platform: P) -> Result<Arc<dyn GpuBackend>, String> {
        Self::build_inner::<NoSource>(m, Some(file), platform, None).map(|model| model as Arc<dyn GpuBackend>)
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
        let mut mats = vec![&m.output];
        for l in &m.layers {
            match &l.ffn {
                Ffn::Dense { gate, up, down } => mats.extend([&l.wq, &l.wk, &l.wv, &l.wo, gate, up, down]),
                Ffn::Moe { .. } => return Err("mixture-of-experts layers are not on the GPU yet".into()),
            }
        }
        for w in &mats {
            kind(w)?;
        }
        let shape = Shape {
            dim: c.dim,
            layers: c.layers,
            heads: c.heads,
            kv_heads: c.kv_heads,
            head_dim: c.head_dim,
            ff: c.ff,
            vocab: c.vocab,
            rope_dim: c.rope_dim,
            rope_mode: if matches!(c.rope, RopeKind::Normal) { 0 } else { 1 },
            eps: c.eps,
            scale: c.attn_scale,
        };
        let t0 = platform.now_ms();
        let (device_pages, staging_pages) = platform.sizes();
        let device = platform.sysmem(device_pages).map_err(e("device memory"))?;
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
            let mut seen: Vec<*const u8> = Vec::new();
            let mut n = 0u64;
            for w in &mats {
                if !seen.contains(&w.data.as_ptr()) {
                    seen.push(w.data.as_ptr());
                    n += round(w.data.len() as u64);
                }
            }
            // From the drive they come with what lies between them.
            let direct = plan.as_ref().filter(|_| direct.is_some()).map_or(0, |p| p.0.iter().map(|s| round(s.bytes)).sum());
            let mut total = n.max(direct);
            if embed_kind(&m.embed).is_some() && !seen.contains(&m.embed.data.as_ptr()) {
                total += round(m.embed.data.len() as u64);
            }
            total
        };
        let kvd = shape.kvd();
        let floats = |n: usize| ((n * 4) as u64 + 255) & !255;
        let need = |ctx: usize| {
            let small = (floats(c.dim) * 4 + floats(shape.heads * c.head_dim) * 2 + floats(kvd) * 2 + floats(c.ff) * 2
                + floats(shape.heads * ctx) + floats(c.vocab))
                + c.layers as u64 * (floats(c.dim) * 2 + floats(kvd) * 2 + floats(shape.heads * c.head_dim) + floats(c.head_dim) * 2)
                + floats(c.dim) + floats(c.rope_dim / 2 + 1);
            let kv = 2 * ((c.layers * ctx * kvd * 2) as u64 + 255);
            wbytes + small + kv + (1 << 20) + CODE_BYTES
        };
        // The longest power-of-two context that fits (VRAM pieces are 16 MiB: keep one spare).
        let room = platform.vram_bytes().saturating_sub(16 << 20);
        let top = c.ctx_train.clamp(16, MAX_CTX);
        let mut ctx = if top.is_power_of_two() { top } else { top.next_power_of_two() / 2 };
        while ctx > MIN_CTX.min(top) && need(ctx) > room {
            ctx /= 2;
        }
        let total = need(ctx);
        let sysmem_ms = platform.now_ms().saturating_sub(t0);
        let t = platform.now_ms();
        let region = platform.vram(total.div_ceil(PAGE)).map_err(e("VRAM"))?;
        let vram_ms = platform.now_ms().saturating_sub(t);
        let (region, code_va) = (Region { bytes: region.bytes - CODE_BYTES, ..region }, region.va + region.bytes - CODE_BYTES);
        let vram = Vram { region, used: 0 };
        let device_usable = device.bytes - 0x10000;
        let setup = sex_satin::push::ComputeSetup {
            local_memory: device.va + device_usable,
            local_memory_bytes: 0x10000,
            local_per_tpc: 0,
            max_sm_count: MAX_SM_COUNT,
        };
        let hw_elope = platform.supports_elope();
        let mut dev = Device::new(platform, device.va, device_usable, setup).map_err(e("device"))?;
        dev.add_local(code_va, CODE_BYTES).map_err(e("code memory"))?;
        let t = dev.queue.now_ms();
        let pipe = |dev: &mut Device<P>, name: &str, b: &[u8]| -> Result<Pipeline, String> {
            let w = sex_bobbin::spirv::words_from_bytes(b).ok_or_else(|| format!("{name}: SPIR-V"))?;
            dev.create_pipeline(&w).map_err(|x| format!("{name}: {x:?}"))
        };
        let pipes = Pipes {
            rms_norm: pipe(&mut dev, "rms_norm", spv!("rms_norm"))?,
            q4k: pipe(&mut dev, "matvec_q4k", spv!("matvec_q4k"))?,
            q6k: pipe(&mut dev, "matvec_q6k", spv!("matvec_q6k"))?,
            a4: pipe(&mut dev, "matvec_a4", spv!("matvec_a4"))?,
            affine: pipe(&mut dev, "matvec_affine", spv!("matvec_affine"))?,
            rope: pipe(&mut dev, "rope", spv!("rope"))?,
            kv_store: pipe(&mut dev, "kv_store", spv!("kv_store"))?,
            attention: pipe(&mut dev, "attention", spv!("attention"))?,
            silu_mul: pipe(&mut dev, "silu_mul", spv!("silu_mul"))?,
            add: pipe(&mut dev, "add", spv!("add"))?,
            copy: pipe(&mut dev, "copy", spv!("copy"))?,
            argmax: pipe(&mut dev, "argmax", spv!("argmax"))?,
            embed_row: pipe(&mut dev, "embed_row", spv!("embed_row"))?,
        };
        let compile_ms = dev.queue.now_ms().saturating_sub(t);
        let x_in_stride = (c.dim * 4).next_multiple_of(256);
        let logits_stride = (c.vocab * 4).next_multiple_of(256);
        let io_budget = (device_usable / 4).max((x_in_stride + logits_stride) as u64);
        let x_in_cap = ((io_budget / 2) / x_in_stride as u64).clamp(1, BATCH as u64) as usize;
        let logits_cap = ((io_budget / 2) / logits_stride as u64).clamp(1, BATCH as u64) as usize;
        let x_in = dev.create_buffer((x_in_cap * x_in_stride) as u64).map_err(e("x_in"))?;
        let logits_out = dev.create_buffer((logits_cap * logits_stride) as u64).map_err(e("logits_out"))?;
        let tok_cur = dev.create_buffer(4).map_err(e("tok_cur"))?;
        let tok_out = dev.create_buffer((GREEDY_BATCH * 4) as u64).map_err(e("tok_out"))?;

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
                pending: Vec::new(),
                staged: 0,
                staging_ms: 0,
                gpu_ms: 0,
            },
            elope: ElopeWeightLoader::new(elope_inst, chunk_size, staging.bytes),
            source,
            gguf_range,
            vram,
            placed: Vec::new(),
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
        let mut layers = Vec::new();
        for l in &m.layers {
            let Ffn::Dense { gate, up, down } = &l.ffn else { unreachable!() };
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
        let embed = match embed_kind(&m.embed) {
            Some((kind, bits, group, head)) => {
                let buf = ld.wt(&mut dev, &m.embed)?.buf;
                Some(EmbedSpec { buf, kind, bits, group, head, scale: c.embed_scale })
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
            q: v.take(shape.heads * c.head_dim * 4)?,
            k: v.take(kvd * 4)?,
            v: v.take(kvd * 4)?,
            att: v.take(shape.heads * c.head_dim * 4)?,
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

        let dispatches_per_tok = 4 + m.layers.iter().map(|l| {
            16 + usize::from(l.bq.is_some()) + usize::from(l.bk.is_some()) + usize::from(l.bv.is_some())
                + usize::from(l.q_norm.is_some()) + usize::from(l.k_norm.is_some())
        }).sum::<usize>();
        // Reserve 1/4 heap headroom plus segment header/tail slack; segment word ceiling is enforced in `pass_batched`.
        let prefill_heap_budget = device_usable.saturating_sub(dev.used()).saturating_sub(4096) * 3 / 4;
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
            logits_scratch: Vec::new(),
            dispatch_stats: DispatchStats::default(),
            elope_stats,
        };
        Ok(Arc::new(SatinModel { weight_bytes, inner: Arc::new(Mutex::new(inner)), ctx }))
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
        let mut g = self.inner.lock().map_err(|_| "GPU lock poisoned".to_string())?;
        if g.busy {
            return Err("the GPU's one sequence is in use".into());
        }
        g.busy = true;
        Ok(Box::new(SatinSeq::<P> { inner: self.inner.clone(), ctx: self.ctx }))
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
    g.dev.queue.log(&format!("[zebra.gpu] fail step={what} why={why}"));
    std::process::exit(3)
}

impl<P: Platform> Accel for SatinSeq<P> {
    fn run(&mut self, pos: usize, x: &[f32], mut all: Option<&mut [f32]>, mut last: Option<&mut [f32]>) {
        let mut g = self.inner.lock().unwrap();
        let began = g.dev.queue.now_ms();
        let (dim, vocab) = (g.st.shape.dim, g.st.shape.vocab);
        let n = x.len() / dim;
        if n == 0 {
            return;
        }
        // Keep the single-token decode path 100% intact.
        if n == 1 {
            let wants = all.is_some() || last.is_some();
            let mut tmp = Vec::new();
            let r = if wants {
                tmp.resize(vocab, 0f32);
                g.pass(pos, self.ctx, &x[..dim], Some(&mut tmp))
            } else {
                g.pass(pos, self.ctx, &x[..dim], None)
            };
            if let Err(why) = r {
                fatal(&g, "pass", why);
            }
            if let Some(a) = all.as_deref_mut() {
                a[..vocab].copy_from_slice(&tmp);
            }
            if let Some(l) = last.as_deref_mut() {
                l[..vocab].copy_from_slice(&tmp);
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
        if g.st.embed.is_some() { GREEDY_BATCH } else { 0 }
    }

    fn run_greedy_batch(&mut self, pos: usize, first: u32, steps: usize, stop_ids: &[u32], out: &mut Vec<u32>) -> Option<GreedyBatchOutcome> {
        if steps == 0 {
            return Some(GreedyBatchOutcome { ran: 0, stopped: false });
        }
        let mut g = self.inner.lock().unwrap();
        let emb = g.st.embed?;
        if steps > GREEDY_BATCH || pos + steps > self.ctx {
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
        let layers = self.inner.lock().unwrap().st.shape.layers;
        for l in 0..layers {
            self.kv_save_layer(l, n, k, v);
        }
    }

    fn kv_restore(&mut self, saved_n: usize, n: usize, k: &[u16], v: &[u16]) {
        let (layers, kvd) = {
            let g = self.inner.lock().unwrap();
            (g.st.shape.layers, g.st.shape.kvd())
        };
        for l in 0..layers {
            let at = l * saved_n * kvd;
            self.kv_restore_layer(l, n, &k[at..at + n * kvd], &v[at..at + n * kvd]);
        }
    }

    fn kv_shape(&self) -> (usize, usize) {
        let g = self.inner.lock().unwrap();
        (g.st.shape.layers, g.st.shape.kvd())
    }

    fn kv_save_layer(&self, l: usize, n: usize, k: &mut Vec<u16>, v: &mut Vec<u16>) {
        let mut g = self.inner.lock().unwrap();
        let kvd = g.st.shape.kvd();
        let (kc, vc) = (g.st.acts.kc, g.st.acts.vc);
        let first = l * self.ctx * kvd;
        if let Err(why) = g.read_halves(kc, first, n * kvd, k).and_then(|_| g.read_halves(vc, first, n * kvd, v)) {
            fatal(&g, "kv_save", why);
        }
    }

    fn kv_restore_layer(&mut self, l: usize, n: usize, k: &[u16], v: &[u16]) {
        let mut g = self.inner.lock().unwrap();
        let kvd = g.st.shape.kvd();
        let (kc, vc) = (g.st.acts.kc, g.st.acts.vc);
        let first = l * self.ctx * kvd;
        if let Err(why) = g.write_halves(kc, first, &k[..n * kvd]).and_then(|_| g.write_halves(vc, first, &v[..n * kvd])) {
            fatal(&g, "kv_restore", why);
        }
    }
}
