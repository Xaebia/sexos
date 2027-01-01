// SPDX-License-Identifier: GPL-3.0-only
//! Local GPU AI dispatcher (`sexgpu-nv` / `sex-cuda` / CPU fallback) routing
//! Whisper STT, CLIP photo embeddings (for `sex-vault` Gaze smart search), and
//! local LLM completions with VRAM budget tracking.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::string::String;
use alloc::vec::Vec;
use core::cmp::Ordering;
use core::mem;

use crate::{cmp_decimal_ascii, format_prefixed_u64, push_bool, push_json_escaped, push_u32, push_u8};
use crate::soma_router::{
    recommend_kv_strategy, AgentRunSpec, DvfsPhase, KvBudgetError, KvMemoryStrategy, Outcome,
    RouteDecision, RouteTier, SomaAgentRouter, DEFAULT_MAX_DEVICE_TEMP_C, MIB,
};

/// Compute backend available on the host.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ComputeBackend {
    SexGpuNv,
    SexCuda,
    CpuFallback,
}

impl ComputeBackend {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SexGpuNv => "sexgpu-nv",
            Self::SexCuda => "sex-cuda",
            Self::CpuFallback => "cpu-fallback",
        }
    }
}

/// Registered compute device and its live VRAM budget.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ComputeDevice {
    pub backend: ComputeBackend,
    pub name: String,
    pub total_vram_mb: u32,
    pub reserved_vram_mb: u32,
    pub used_vram_mb: u32,
    pub healthy: bool,
    pub temperature_c: u8,
}

impl ComputeDevice {
    pub const fn available_vram_mb(&self) -> u32 {
        self.total_vram_mb
            .saturating_sub(self.reserved_vram_mb)
            .saturating_sub(self.used_vram_mb)
    }

    /// Exact available VRAM in bytes (`(available_vram_mb as u64) * 1024 * 1024`).
    #[inline]
    pub const fn available_vram_bytes(&self) -> u64 {
        (self.available_vram_mb() as u64) * MIB
    }

    /// Returns `true` when temperature has reached or exceeded the Soma thermal ceiling (`85°C`).
    #[inline]
    pub const fn is_overheated(&self) -> bool {
        self.temperature_c >= DEFAULT_MAX_DEVICE_TEMP_C
    }

    pub fn can_fit(&self, required_vram_mb: u32) -> bool {
        if !self.healthy {
            return false;
        }
        if self.backend == ComputeBackend::CpuFallback {
            return true;
        }
        self.available_vram_mb() >= required_vram_mb
    }
}

/// Supported local AI workloads.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AiTaskKind {
    WhisperStt {
        model: String,
        audio_ms: u32,
        language: Option<String>,
    },
    ClipEmbedding {
        model: String,
        vault_asset_id: String,
        dimensions: u16,
    },
    LlmCompletion {
        model: String,
        prompt_tokens: u32,
        max_tokens: u32,
    },
}

impl AiTaskKind {
    pub const fn kind_str(&self) -> &'static str {
        match self {
            Self::WhisperStt { .. } => "whisper-stt",
            Self::ClipEmbedding { .. } => "clip-embedding",
            Self::LlmCompletion { .. } => "llm-completion",
        }
    }

    pub fn model_name(&self) -> &str {
        match self {
            Self::WhisperStt { model, .. } => model,
            Self::ClipEmbedding { model, .. } => model,
            Self::LlmCompletion { model, .. } => model,
        }
    }

    /// Default estimated VRAM footprint (MiB) if caller does not override.
    pub fn default_vram_mb(&self) -> u32 {
        match self {
            Self::WhisperStt { .. } => 1_536,
            Self::ClipEmbedding { .. } => 768,
            Self::LlmCompletion { max_tokens, .. } => {
                4_096 + ((*max_tokens / 1024).min(4) * 512)
            }
        }
    }
}

/// Execution status of a local AI job.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AiJobStatus {
    Queued,
    Dispatched,
    Completed,
    Failed,
}

impl AiJobStatus {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Queued => "queued",
            Self::Dispatched => "dispatched",
            Self::Completed => "completed",
            Self::Failed => "failed",
        }
    }
}

/// A tracked local AI job.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AiJob {
    pub id: String,
    pub kind: AiTaskKind,
    pub vram_required_mb: u32,
    pub priority: u8,
    pub allow_cpu_fallback: bool,
    pub assigned_backend: Option<ComputeBackend>,
    pub status: AiJobStatus,
    pub created_ms: u64,
    pub started_ms: Option<u64>,
    pub completed_ms: Option<u64>,
    pub output_summary: Option<String>,
}

/// Dispatcher errors.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AiError {
    JobNotFound,
    NoCapableBackend,
    InvalidState,
}

/// Dispatch decision produced by consulting [`SomaAgentRouter`] against live
/// [`ComputeDevice`] VRAM, health, and temperature.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SomaDispatchDecision {
    /// Selected GPU backend when dispatched locally, or `None` on provider escalation.
    pub backend: Option<ComputeBackend>,
    /// Full [`RouteDecision`] returned by [`SomaAgentRouter`].
    pub route: RouteDecision,
    /// Selected WB-M1 Gate 2 KV memory strategy (`PerLayerTurboKv` `< 16K` or when per-layer
    /// `TQ3` fits live KV budget; `RollingMemorMoba` on `>= 16K` per-layer `TQ3` overflow).
    pub kv_memory_strategy: KvMemoryStrategy,
    /// Advisory `DvfsPhase` hint for prompt prefill (`Prefill` local, `Idle` escalated).
    pub prefill_dvfs_phase: DvfsPhase,
    /// Advisory `DvfsPhase` hint for decode/verification (`Decode`/`Burst` local, `Idle` escalated).
    pub dvfs_phase: DvfsPhase,
    /// Live free VRAM on the evaluated GPU (bytes) before this job's reservation.
    pub device_available_vram_bytes: u64,
    /// Live temperature (°C) on the evaluated GPU, if one was registered.
    pub device_temperature_c: Option<u8>,
}

const NO_NODE: u32 = u32::MAX;
/// Max AVL height for `<= u32::MAX` distinct VRAM keys is 46; 64 gives ample headroom.
const MAX_AVL_DEPTH: usize = 64;

/// Exact dispatch ordering key matching the original `BTreeMap<String, AiJob>`
/// + stable `sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)))`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ReadyKey {
    /// Inverted priority (`u8::MAX - priority`) so smaller key dispatches first.
    rev_priority: u8,
    /// Earlier `created_ms` dispatches first (FIFO).
    created_ms: u64,
    /// Monotonic job sequence number, compared in ASCII decimal order to match
    /// `BTreeMap<String, AiJob>` iteration order for `"ai-job-{seq}"`.
    seq: u64,
}

impl ReadyKey {
    #[inline]
    fn new(priority: u8, created_ms: u64, seq: u64) -> Self {
        Self {
            rev_priority: u8::MAX - priority,
            created_ms,
            seq,
        }
    }
}

impl Ord for ReadyKey {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.rev_priority
            .cmp(&other.rev_priority)
            .then_with(|| self.created_ms.cmp(&other.created_ms))
            .then_with(|| cmp_decimal_ascii(self.seq, other.seq))
    }
}

impl PartialOrd for ReadyKey {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Clone, Copy, Debug)]
struct SubtreeBest {
    key: ReadyKey,
    vram_mb: u32,
}

#[inline]
fn pick_better(a: SubtreeBest, b: SubtreeBest) -> SubtreeBest {
    if a.key <= b.key {
        a
    } else {
        b
    }
}

#[derive(Clone, Debug)]
struct VramNode {
    vram_mb: u32,
    keys: BTreeSet<ReadyKey>,
    best_key: ReadyKey,
    subtree_min: SubtreeBest,
    left: u32,
    right: u32,
    height: u8,
}

/// Non-recursive arena-backed AVL tree keyed by `vram_required_mb`, augmented
/// with each subtree's minimum `ReadyKey`. Provides strict worst-case
/// `O(log N)` insert, remove, and `best_fitting(max_vram_mb)` queries (plus
/// `O(1)` `best_any()`) with zero stale entries and zero `unsafe`.
#[derive(Clone, Debug, Default)]
struct VramPriorityIndex {
    nodes: Vec<VramNode>,
    free: Vec<u32>,
    root: u32,
}

impl VramPriorityIndex {
    fn new() -> Self {
        Self {
            nodes: Vec::new(),
            free: Vec::new(),
            root: NO_NODE,
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.root == NO_NODE
    }

    #[inline]
    fn best_any(&self) -> Option<(u32, ReadyKey)> {
        if self.root == NO_NODE {
            None
        } else {
            let b = self.nodes[self.root as usize].subtree_min;
            Some((b.vram_mb, b.key))
        }
    }

    /// Returns the highest-priority `(vram_mb, ReadyKey)` with `vram_mb <= max_vram_mb`.
    fn best_fitting(&self, max_vram_mb: u32) -> Option<(u32, ReadyKey)> {
        let mut best: Option<SubtreeBest> = None;
        let mut cur = self.root;
        while cur != NO_NODE {
            let node = &self.nodes[cur as usize];
            if node.vram_mb <= max_vram_mb {
                if node.left != NO_NODE {
                    let left_best = self.nodes[node.left as usize].subtree_min;
                    best = Some(match best {
                        Some(b) => pick_better(b, left_best),
                        None => left_best,
                    });
                }
                let here = SubtreeBest {
                    key: node.best_key,
                    vram_mb: node.vram_mb,
                };
                best = Some(match best {
                    Some(b) => pick_better(b, here),
                    None => here,
                });
                cur = node.right;
            } else {
                cur = node.left;
            }
        }
        best.map(|b| (b.vram_mb, b.key))
    }

    fn alloc_node(&mut self, vram_mb: u32, key: ReadyKey) -> u32 {
        let mut keys = BTreeSet::new();
        keys.insert(key);
        let node = VramNode {
            vram_mb,
            keys,
            best_key: key,
            subtree_min: SubtreeBest { key, vram_mb },
            left: NO_NODE,
            right: NO_NODE,
            height: 1,
        };
        if let Some(idx) = self.free.pop() {
            self.nodes[idx as usize] = node;
            idx
        } else {
            let idx = u32::try_from(self.nodes.len())
                .expect("VramPriorityIndex node capacity exceeded");
            assert!(idx != NO_NODE, "VramPriorityIndex node capacity exceeded");
            self.nodes.push(node);
            idx
        }
    }

    fn free_node(&mut self, idx: u32) {
        let n = &mut self.nodes[idx as usize];
        n.keys = BTreeSet::new();
        n.left = NO_NODE;
        n.right = NO_NODE;
        n.height = 0;
        self.free.push(idx);
    }

    #[inline]
    fn node_height(&self, idx: u32) -> i8 {
        if idx == NO_NODE {
            0
        } else {
            self.nodes[idx as usize].height as i8
        }
    }

    #[inline]
    fn update_node(&mut self, idx: u32) {
        let (left, right, best_key, vram_mb) = {
            let n = &self.nodes[idx as usize];
            (n.left, n.right, n.best_key, n.vram_mb)
        };
        let mut best = SubtreeBest {
            key: best_key,
            vram_mb,
        };
        let mut h_left = 0u8;
        if left != NO_NODE {
            let ln = &self.nodes[left as usize];
            best = pick_better(best, ln.subtree_min);
            h_left = ln.height;
        }
        let mut h_right = 0u8;
        if right != NO_NODE {
            let rn = &self.nodes[right as usize];
            best = pick_better(best, rn.subtree_min);
            h_right = rn.height;
        }
        let n = &mut self.nodes[idx as usize];
        n.subtree_min = best;
        n.height = 1 + h_left.max(h_right);
    }

    fn rotate_right(&mut self, y: u32) -> u32 {
        let x = self.nodes[y as usize].left;
        let t2 = self.nodes[x as usize].right;
        self.nodes[x as usize].right = y;
        self.nodes[y as usize].left = t2;
        self.update_node(y);
        self.update_node(x);
        x
    }

    fn rotate_left(&mut self, x: u32) -> u32 {
        let y = self.nodes[x as usize].right;
        let t2 = self.nodes[y as usize].left;
        self.nodes[y as usize].left = x;
        self.nodes[x as usize].right = t2;
        self.update_node(x);
        self.update_node(y);
        y
    }

    fn rebalance_node(&mut self, idx: u32) -> u32 {
        self.update_node(idx);
        let left = self.nodes[idx as usize].left;
        let right = self.nodes[idx as usize].right;
        let balance = self.node_height(left) - self.node_height(right);
        if balance > 1 {
            let ll = self.nodes[left as usize].left;
            let lr = self.nodes[left as usize].right;
            if self.node_height(ll) < self.node_height(lr) {
                self.nodes[idx as usize].left = self.rotate_left(left);
            }
            self.rotate_right(idx)
        } else if balance < -1 {
            let rr = self.nodes[right as usize].right;
            let rl = self.nodes[right as usize].left;
            if self.node_height(rr) < self.node_height(rl) {
                self.nodes[idx as usize].right = self.rotate_right(right);
            }
            self.rotate_left(idx)
        } else {
            idx
        }
    }

    fn rebalance_path(&mut self, path: &[(u32, bool)], mut child_replacement: Option<u32>) {
        for &(idx, went_left) in path.iter().rev() {
            if let Some(new_child) = child_replacement.take() {
                if went_left {
                    self.nodes[idx as usize].left = new_child;
                } else {
                    self.nodes[idx as usize].right = new_child;
                }
            }
            let balanced = self.rebalance_node(idx);
            if balanced != idx {
                child_replacement = Some(balanced);
            }
        }
        if let Some(new_root) = child_replacement {
            self.root = new_root;
        }
    }

    fn insert(&mut self, vram_mb: u32, key: ReadyKey) {
        if self.root == NO_NODE {
            self.root = self.alloc_node(vram_mb, key);
            return;
        }

        let mut path = [(0u32, false); MAX_AVL_DEPTH];
        let mut depth = 0usize;
        let mut cur = self.root;

        while cur != NO_NODE {
            let node_vram = self.nodes[cur as usize].vram_mb;
            match vram_mb.cmp(&node_vram) {
                Ordering::Equal => {
                    let n = &mut self.nodes[cur as usize];
                    n.keys.insert(key);
                    if key < n.best_key {
                        n.best_key = key;
                        self.update_node(cur);
                        for &(anc, _) in path[..depth].iter().rev() {
                            let prev = self.nodes[anc as usize].subtree_min;
                            self.update_node(anc);
                            let next = self.nodes[anc as usize].subtree_min;
                            if prev.key == next.key && prev.vram_mb == next.vram_mb {
                                break;
                            }
                        }
                    }
                    return;
                }
                Ordering::Less => {
                    path[depth] = (cur, true);
                    depth += 1;
                    cur = self.nodes[cur as usize].left;
                }
                Ordering::Greater => {
                    path[depth] = (cur, false);
                    depth += 1;
                    cur = self.nodes[cur as usize].right;
                }
            }
        }

        let new_idx = self.alloc_node(vram_mb, key);
        self.rebalance_path(&path[..depth], Some(new_idx));
    }

    fn remove(&mut self, vram_mb: u32, key: ReadyKey) -> bool {
        let mut path = [(0u32, false); MAX_AVL_DEPTH];
        let mut depth = 0usize;
        let mut cur = self.root;

        while cur != NO_NODE {
            let node_vram = self.nodes[cur as usize].vram_mb;
            match vram_mb.cmp(&node_vram) {
                Ordering::Equal => break,
                Ordering::Less => {
                    path[depth] = (cur, true);
                    depth += 1;
                    cur = self.nodes[cur as usize].left;
                }
                Ordering::Greater => {
                    path[depth] = (cur, false);
                    depth += 1;
                    cur = self.nodes[cur as usize].right;
                }
            }
        }

        if cur == NO_NODE {
            return false;
        }
        if !self.nodes[cur as usize].keys.remove(&key) {
            return false;
        }

        if !self.nodes[cur as usize].keys.is_empty() {
            if key == self.nodes[cur as usize].best_key {
                let new_best = *self.nodes[cur as usize].keys.first().unwrap();
                self.nodes[cur as usize].best_key = new_best;
                self.update_node(cur);
                for &(anc, _) in path[..depth].iter().rev() {
                    self.update_node(anc);
                }
            }
            return true;
        }

        // Node is now empty: delete it from the AVL tree and recycle its slot.
        let left = self.nodes[cur as usize].left;
        let right = self.nodes[cur as usize].right;

        if left == NO_NODE || right == NO_NODE {
            let replacement = if left != NO_NODE { left } else { right };
            self.free_node(cur);
            if depth == 0 {
                self.root = replacement;
            } else {
                self.rebalance_path(&path[..depth], Some(replacement));
            }
        } else {
            // Find in-order successor (leftmost node in right subtree).
            path[depth] = (cur, false);
            depth += 1;
            let mut succ = right;
            while self.nodes[succ as usize].left != NO_NODE {
                path[depth] = (succ, true);
                depth += 1;
                succ = self.nodes[succ as usize].left;
            }
            let succ_right = self.nodes[succ as usize].right;
            let succ_vram = self.nodes[succ as usize].vram_mb;
            let succ_best = self.nodes[succ as usize].best_key;
            let succ_keys = mem::take(&mut self.nodes[succ as usize].keys);
            let cur_node = &mut self.nodes[cur as usize];
            cur_node.vram_mb = succ_vram;
            cur_node.best_key = succ_best;
            cur_node.keys = succ_keys;
            self.free_node(succ);
            self.rebalance_path(&path[..depth], Some(succ_right));
        }

        if self.root == NO_NODE {
            self.nodes.clear();
            self.free.clear();
        }
        true
    }
}

/// Local GPU AI dispatcher with VRAM budget tracking and fallback routing.
#[derive(Clone, Debug)]
pub struct LocalAiDispatcher {
    devices: BTreeMap<ComputeBackend, ComputeDevice>,
    jobs: BTreeMap<String, AiJob>,
    /// Selected WB-M1 Gate 2 [`KvMemoryStrategy`] recorded per Soma-routed job.
    job_kv_strategies: BTreeMap<String, KvMemoryStrategy>,
    /// Queued jobs with `allow_cpu_fallback == false`.
    ready_gpu_only: VramPriorityIndex,
    /// Queued jobs with `allow_cpu_fallback == true`.
    ready_cpu_fallback: VramPriorityIndex,
    next_seq: u64,
}

impl Default for LocalAiDispatcher {
    fn default() -> Self {
        let mut d = Self {
            devices: BTreeMap::new(),
            jobs: BTreeMap::new(),
            job_kv_strategies: BTreeMap::new(),
            ready_gpu_only: VramPriorityIndex::new(),
            ready_cpu_fallback: VramPriorityIndex::new(),
            next_seq: 0,
        };
        d.register_device(ComputeDevice {
            backend: ComputeBackend::CpuFallback,
            name: String::from("SexOS Host CPU (AVX2/NEON)"),
            total_vram_mb: 0,
            reserved_vram_mb: 0,
            used_vram_mb: 0,
            healthy: true,
            temperature_c: 42,
        });
        d
    }
}

impl LocalAiDispatcher {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register_device(&mut self, device: ComputeDevice) {
        self.devices.insert(device.backend, device);
    }

    pub fn set_device_health(&mut self, backend: ComputeBackend, healthy: bool) {
        if let Some(dev) = self.devices.get_mut(&backend) {
            dev.healthy = healthy;
        }
    }

    pub fn set_device_temperature(&mut self, backend: ComputeBackend, temperature_c: u8) {
        if let Some(dev) = self.devices.get_mut(&backend) {
            dev.temperature_c = temperature_c;
        }
    }

    #[inline]
    fn select_kv_memory_strategy(
        router: &SomaAgentRouter,
        spec: &AgentRunSpec<'_>,
        route: &RouteDecision,
    ) -> KvMemoryStrategy {
        let geom = router.config().kv_geometry;
        let seq_len = match router.estimate_tokens(spec) {
            Ok(tokens) => tokens,
            Err(KvBudgetError::Overflow) => u64::MAX,
            Err(KvBudgetError::InvalidGeometry) => route.estimated_tokens,
        };
        let d_model = geom.num_kv_heads.saturating_mul(geom.head_dim);
        recommend_kv_strategy(seq_len, geom.num_layers, d_model, route.kv_budget_bytes)
    }

    /// Evaluates registered GPU backends (`sexgpu-nv` -> `sex-cuda`) through `router`
    /// using live `available_vram_bytes()`, `healthy`, and `temperature_c`, and computes
    /// the WB-M1 Gate 2 [`KvMemoryStrategy`] via [`recommend_kv_strategy`].
    pub fn route_with_soma_router(
        &self,
        router: &SomaAgentRouter,
        spec: &AgentRunSpec<'_>,
    ) -> SomaDispatchDecision {
        const GPU_ORDER: [ComputeBackend; 2] = [ComputeBackend::SexGpuNv, ComputeBackend::SexCuda];
        let mut fallback: Option<SomaDispatchDecision> = None;

        for backend in GPU_ORDER {
            let Some(dev) = self.devices.get(&backend) else {
                continue;
            };
            let avail_bytes = dev.available_vram_bytes();
            let route = router.route_with_device(spec, avail_bytes, dev.healthy, dev.temperature_c);
            let kv_memory_strategy = Self::select_kv_memory_strategy(router, spec, &route);
            let decision = SomaDispatchDecision {
                backend: if route.tier == RouteTier::EscalateProvider {
                    None
                } else {
                    Some(backend)
                },
                kv_memory_strategy,
                prefill_dvfs_phase: route.tier.prefill_dvfs_phase(),
                dvfs_phase: route.dvfs_phase,
                route,
                device_available_vram_bytes: avail_bytes,
                device_temperature_c: Some(dev.temperature_c),
            };
            if decision.route.tier != RouteTier::EscalateProvider {
                return decision;
            }
            if fallback.is_none() {
                fallback = Some(decision);
            }
        }

        fallback.unwrap_or_else(|| {
            let route = router.route_with_device(spec, 0, false, 0);
            let kv_memory_strategy = Self::select_kv_memory_strategy(router, spec, &route);
            SomaDispatchDecision {
                backend: None,
                kv_memory_strategy,
                prefill_dvfs_phase: route.tier.prefill_dvfs_phase(),
                dvfs_phase: route.dvfs_phase,
                route,
                device_available_vram_bytes: 0,
                device_temperature_c: None,
            }
        })
    }

    /// Dispatches a queued job by consulting `router` against live GPU state.
    ///
    /// - When a GPU fits (`FastLocal` / `VerifiedLocal`), removes the job from the
    ///   ready index, reserves the exact `ceil_mib(model_weights + kv_bytes_required)`
    ///   on that backend, records that reservation in `job.vram_required_mb` so
    ///   [`Self::finish_job`] releases the exact same amount, and returns the
    ///   [`SomaDispatchDecision`] with `Fast-TurboQuant` KV format and `DvfsPhase` hints.
    /// - When escalated (`EscalateProvider`), leaves the job `Queued` with zero GPU
    ///   VRAM reserved and returns `backend: None` with `DvfsPhase::Idle`.
    /// - Preserves `soma_router`'s fail-closed `VERIFY_ALL_KNOWN` (`0x3F`) mask verbatim.
    pub fn dispatch_with_soma_router(
        &mut self,
        job_id: &str,
        router: &SomaAgentRouter,
        spec: &AgentRunSpec<'_>,
        now_ms: u64,
    ) -> Result<SomaDispatchDecision, AiError> {
        let (orig_vram_req, key, allow_cpu_fallback) = {
            let job = self.jobs.get(job_id).ok_or(AiError::JobNotFound)?;
            if job.status != AiJobStatus::Queued {
                return Err(AiError::InvalidState);
            }
            let seq = job_id
                .strip_prefix("ai-job-")
                .and_then(|s| s.parse::<u64>().ok())
                .ok_or(AiError::InvalidState)?;
            (
                job.vram_required_mb,
                ReadyKey::new(job.priority, job.created_ms, seq),
                job.allow_cpu_fallback,
            )
        };

        let decision = self.route_with_soma_router(router, spec);
        let Some(backend) = decision.backend else {
            self.job_kv_strategies
                .insert(String::from(job_id), decision.kv_memory_strategy);
            return Ok(decision);
        };

        let total_bytes = router
            .config()
            .hardware
            .model_weights_bytes
            .checked_add(decision.route.kv_bytes_required)
            .ok_or(AiError::NoCapableBackend)?;
        let reserve_mb = u32::try_from(
            (total_bytes / MIB)
                .checked_add(u64::from(total_bytes % MIB != 0))
                .ok_or(AiError::NoCapableBackend)?,
        )
        .map_err(|_| AiError::NoCapableBackend)?;

        if allow_cpu_fallback {
            self.ready_cpu_fallback.remove(orig_vram_req, key);
        } else {
            self.ready_gpu_only.remove(orig_vram_req, key);
        }

        if let Some(dev) = self.devices.get_mut(&backend) {
            dev.used_vram_mb = dev.used_vram_mb.saturating_add(reserve_mb);
        }
        if let Some(job) = self.jobs.get_mut(job_id) {
            job.vram_required_mb = reserve_mb;
            job.assigned_backend = Some(backend);
            job.status = AiJobStatus::Dispatched;
            job.started_ms = Some(now_ms);
        }
        self.job_kv_strategies
            .insert(String::from(job_id), decision.kv_memory_strategy);
        Ok(decision)
    }

    /// Marks a dispatched job completed (or failed), releases its exact VRAM
    /// reservation, and reports the outcome to `router` so consecutive local
    /// failures trigger automatic provider escalation.
    pub fn finish_job_with_soma_router(
        &mut self,
        job_id: &str,
        router: &mut SomaAgentRouter,
        tier: RouteTier,
        succeeded: bool,
        verified: bool,
        output_summary: impl Into<String>,
        now_ms: u64,
    ) -> Result<(), AiError> {
        self.finish_job(job_id, succeeded, output_summary, now_ms)?;
        let outcome = if succeeded {
            Outcome::Complete
        } else {
            Outcome::Failed
        };
        router.record_outcome(tier, outcome, verified);
        Ok(())
    }

    /// Enqueues a new AI inference job.
    pub fn submit_job(
        &mut self,
        kind: AiTaskKind,
        vram_override_mb: Option<u32>,
        priority: u8,
        allow_cpu_fallback: bool,
        now_ms: u64,
    ) -> String {
        let seq = self
            .next_seq
            .checked_add(1)
            .expect("LocalAiDispatcher job sequence overflow");
        self.next_seq = seq;
        let id = format_prefixed_u64("ai-job-", seq);
        let vram_required_mb = vram_override_mb.unwrap_or_else(|| kind.default_vram_mb());
        let key = ReadyKey::new(priority, now_ms, seq);
        if allow_cpu_fallback {
            self.ready_cpu_fallback.insert(vram_required_mb, key);
        } else {
            self.ready_gpu_only.insert(vram_required_mb, key);
        }
        let job = AiJob {
            id: id.clone(),
            kind,
            vram_required_mb,
            priority,
            allow_cpu_fallback,
            assigned_backend: None,
            status: AiJobStatus::Queued,
            created_ms: now_ms,
            started_ms: None,
            completed_ms: None,
            output_summary: None,
        };
        self.jobs.insert(id.clone(), job);
        id
    }

    fn max_healthy_gpu_available_vram_mb(&self) -> Option<u32> {
        self.devices
            .values()
            .filter(|d| d.healthy && d.backend != ComputeBackend::CpuFallback)
            .map(|d| d.available_vram_mb())
            .max()
    }

    /// Selects the highest-priority queued job that fits into an available backend
    /// (`sexgpu-nv` -> `sex-cuda` -> `cpu-fallback`), reserves VRAM, and marks it `Dispatched`.
    pub fn dispatch_next(&mut self, now_ms: u64) -> Option<(String, ComputeBackend)> {
        if self.ready_gpu_only.is_empty() && self.ready_cpu_fallback.is_empty() {
            return None;
        }

        let max_gpu_avail = self.max_healthy_gpu_available_vram_mb();
        let cpu_available = self
            .devices
            .get(&ComputeBackend::CpuFallback)
            .map_or(false, |d| d.healthy);

        let cpu_candidate = if cpu_available {
            self.ready_cpu_fallback
                .best_any()
                .map(|(vram, key)| (vram, key, true))
        } else if let Some(max_vram) = max_gpu_avail {
            self.ready_cpu_fallback
                .best_fitting(max_vram)
                .map(|(vram, key)| (vram, key, true))
        } else {
            None
        };

        let gpu_candidate = max_gpu_avail.and_then(|max_vram| {
            self.ready_gpu_only
                .best_fitting(max_vram)
                .map(|(vram, key)| (vram, key, false))
        });

        let (vram_req, key, from_cpu_fallback) = match (cpu_candidate, gpu_candidate) {
            (Some(c), Some(g)) => {
                if c.1 <= g.1 {
                    c
                } else {
                    g
                }
            }
            (Some(c), None) => c,
            (None, Some(g)) => g,
            (None, None) => return None,
        };

        let backend = self.select_backend(vram_req, from_cpu_fallback)?;
        if from_cpu_fallback {
            self.ready_cpu_fallback.remove(vram_req, key);
        } else {
            self.ready_gpu_only.remove(vram_req, key);
        }

        if backend != ComputeBackend::CpuFallback {
            if let Some(dev) = self.devices.get_mut(&backend) {
                dev.used_vram_mb = dev.used_vram_mb.saturating_add(vram_req);
            }
        }
        let job_id = format_prefixed_u64("ai-job-", key.seq);
        if let Some(job) = self.jobs.get_mut(&job_id) {
            job.assigned_backend = Some(backend);
            job.status = AiJobStatus::Dispatched;
            job.started_ms = Some(now_ms);
        }
        Some((job_id, backend))
    }

    fn select_backend(&self, vram_req: u32, allow_cpu: bool) -> Option<ComputeBackend> {
        let order = [
            ComputeBackend::SexGpuNv,
            ComputeBackend::SexCuda,
            ComputeBackend::CpuFallback,
        ];
        for backend in order {
            if backend == ComputeBackend::CpuFallback && !allow_cpu {
                continue;
            }
            if let Some(dev) = self.devices.get(&backend) {
                if dev.can_fit(vram_req) {
                    return Some(backend);
                }
            }
        }
        None
    }

    /// Marks a dispatched job completed (or failed), releases its reserved VRAM,
    /// and prunes any recorded [`KvMemoryStrategy`] hint for that job.
    pub fn finish_job(
        &mut self,
        job_id: &str,
        succeeded: bool,
        output_summary: impl Into<String>,
        now_ms: u64,
    ) -> Result<(), AiError> {
        let (backend, vram) = {
            let job = self.jobs.get_mut(job_id).ok_or(AiError::JobNotFound)?;
            if job.status != AiJobStatus::Dispatched {
                return Err(AiError::InvalidState);
            }
            job.status = if succeeded {
                AiJobStatus::Completed
            } else {
                AiJobStatus::Failed
            };
            job.completed_ms = Some(now_ms);
            job.output_summary = Some(output_summary.into());
            (job.assigned_backend, job.vram_required_mb)
        };

        if let Some(b) = backend {
            if b != ComputeBackend::CpuFallback {
                if let Some(dev) = self.devices.get_mut(&b) {
                    dev.used_vram_mb = dev.used_vram_mb.saturating_sub(vram);
                }
            }
        }
        self.job_kv_strategies.remove(job_id);
        Ok(())
    }

    pub fn device(&self, backend: ComputeBackend) -> Option<&ComputeDevice> {
        self.devices.get(&backend)
    }

    pub fn job(&self, job_id: &str) -> Option<&AiJob> {
        self.jobs.get(job_id)
    }

    /// Returns the WB-M1 Gate 2 [`KvMemoryStrategy`] selected for `job_id` during
    /// [`Self::dispatch_with_soma_router`], if evaluated.
    pub fn job_kv_strategy(&self, job_id: &str) -> Option<KvMemoryStrategy> {
        self.job_kv_strategies.get(job_id).copied()
    }

    pub(crate) fn estimated_json_len(&self) -> usize {
        32 + self.devices.len() * 192 + self.jobs.len() * 144
    }

    pub(crate) fn write_json(&self, out: &mut String) {
        out.push_str("{\"devices\":[");
        for (i, d) in self.devices.values().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str("{\"backend\":\"");
            out.push_str(d.backend.as_str());
            out.push_str("\",\"name\":\"");
            push_json_escaped(out, &d.name);
            out.push_str("\",\"total_vram_mb\":");
            push_u32(out, d.total_vram_mb);
            out.push_str(",\"reserved_vram_mb\":");
            push_u32(out, d.reserved_vram_mb);
            out.push_str(",\"used_vram_mb\":");
            push_u32(out, d.used_vram_mb);
            out.push_str(",\"available_vram_mb\":");
            push_u32(out, d.available_vram_mb());
            out.push_str(",\"healthy\":");
            push_bool(out, d.healthy);
            out.push_str(",\"temp_c\":");
            push_u8(out, d.temperature_c);
            out.push('}');
        }
        out.push_str("],\"jobs\":[");
        for (i, j) in self.jobs.values().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let backend = j
                .assigned_backend
                .map(|b| b.as_str())
                .unwrap_or("unassigned");
            out.push_str("{\"id\":\"");
            push_json_escaped(out, &j.id);
            out.push_str("\",\"kind\":\"");
            out.push_str(j.kind.kind_str());
            out.push_str("\",\"model\":\"");
            push_json_escaped(out, j.kind.model_name());
            out.push_str("\",\"vram_mb\":");
            push_u32(out, j.vram_required_mb);
            out.push_str(",\"priority\":");
            push_u8(out, j.priority);
            out.push_str(",\"backend\":\"");
            out.push_str(backend);
            out.push_str("\",\"status\":\"");
            out.push_str(j.status.as_str());
            out.push_str("\"}");
        }
        out.push_str("]}");
    }

    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(self.estimated_json_len());
        self.write_json(&mut out);
        out
    }
}
