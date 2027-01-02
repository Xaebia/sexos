// SPDX-License-Identifier: GPL-3.0-only
//! Weighted Critical-Path DAG Scheduler with `.rmeta` pipelining and
//! `PCore`/`ECore` affinity pinning.
//!
//! Pure-Rust `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`.

use alloc::collections::BinaryHeap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Reverse;
use core::fmt;

/// Compilation stage for a crate inside the SexOS build pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CompileStage {
    /// Type-checking and `.rmeta` emission (`rustc --emit=metadata`).
    /// Completing `Metadata` unblocks downstream `Metadata` jobs immediately
    /// when `.rmeta` pipelining is enabled.
    Metadata,
    /// LLVM or Cranelift object code generation (`--emit=link` / `.o` / `.rlib`).
    Codegen,
    /// Final ELF binary / PIE / kernel linking (`rust-lld` or `wild`).
    Link,
    /// Post-link safety scan (`WRPKRU`/`XRSTOR`), stripping, and staging into `iso_root`.
    Pack,
}

impl CompileStage {
    /// Human-readable lowercase stage label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Metadata => "metadata",
            Self::Codegen => "codegen",
            Self::Link => "link",
            Self::Pack => "pack",
        }
    }

    /// All four stages in execution order.
    pub const ALL: [Self; 4] = [Self::Metadata, Self::Codegen, Self::Link, Self::Pack];
}

impl fmt::Display for CompileStage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Heterogeneous CPU core class for scheduler affinity pinning.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CoreClass {
    /// High-IPC performance core (preferred for long-pole `Codegen`, `Metadata`, `Link`).
    PCore,
    /// Efficiency / I/O core (preferred for `Pack`, hashing, and small crates).
    ECore,
}

impl CoreClass {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PCore => "P-core",
            Self::ECore => "E-core",
        }
    }
}

impl fmt::Display for CoreClass {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A concrete core assignment in the simulated/planned schedule.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CoreSlot {
    pub class: CoreClass,
    pub index: usize,
}

impl fmt::Display for CoreSlot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.class {
            CoreClass::PCore => write!(f, "P{}", self.index),
            CoreClass::ECore => write!(f, "E{}", self.index),
        }
    }
}

/// Scheduling priority policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SchedulePolicy {
    /// Longest remaining weighted path to any terminal sink (`b-level` critical path).
    CriticalPath,
    /// Traditional greedy FIFO queue ordered by readiness & graph insertion order.
    Fifo,
}

/// Configuration for the heterogeneous DAG scheduler.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SchedulerConfig {
    /// Number of high-IPC performance cores.
    pub p_cores: usize,
    /// Number of efficiency / I/O cores.
    pub e_cores: usize,
    /// Enable `.rmeta` pipelining (downstream `Metadata` starts as soon as
    /// upstream `Metadata` finishes while upstream `Codegen` runs in parallel).
    pub rmeta_pipelining: bool,
    /// Priority policy (`CriticalPath` vs `Fifo`).
    pub policy: SchedulePolicy,
    /// Minimum task duration (ms) to prefer `PCore` when not on the critical path.
    pub p_core_threshold_ms: u64,
    /// Allow tasks to spill onto the other core class when their preferred class
    /// is saturated and the other class is idle.
    pub allow_core_spillover: bool,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            p_cores: 6,
            e_cores: 4,
            rmeta_pipelining: true,
            policy: SchedulePolicy::CriticalPath,
            p_core_threshold_ms: 800,
            allow_core_spillover: true,
        }
    }
}

/// A crate (or build stage) node in the SexOS build graph.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CrateNode {
    pub name: String,
    pub target: String,
    pub profile: String,
    pub deps: Vec<String>,
    /// Historical duration of `Metadata` (`.rmeta`) in milliseconds.
    pub metadata_ms: u64,
    /// Historical duration of `Codegen` (`.rlib`/`.o`) in milliseconds.
    pub codegen_ms: u64,
    /// Historical duration of `Link` (ELF binary/PIE/kernel) in milliseconds.
    pub link_ms: u64,
    /// Historical duration of `Pack` (scan/strip/stage) in milliseconds.
    pub pack_ms: u64,
    /// True if this node produces a final executable/image (runs `Link`/`Pack`).
    pub is_binary: bool,
    /// Optional rustflags associated with this crate.
    pub rustflags: String,
}

impl CrateNode {
    /// Creates a library crate node with `Metadata` + `Codegen` durations.
    pub fn library(
        name: impl Into<String>,
        target: impl Into<String>,
        profile: impl Into<String>,
        metadata_ms: u64,
        codegen_ms: u64,
        deps: &[&str],
    ) -> Self {
        Self {
            name: name.into(),
            target: target.into(),
            profile: profile.into(),
            deps: deps.iter().map(|s| (*s).to_string()).collect(),
            metadata_ms,
            codegen_ms,
            link_ms: 0,
            pack_ms: 0,
            is_binary: false,
            rustflags: String::new(),
        }
    }

    /// Creates a binary/server/app crate node with `Metadata`, `Codegen`, `Link`, and `Pack`.
    #[allow(clippy::too_many_arguments)]
    pub fn binary(
        name: impl Into<String>,
        target: impl Into<String>,
        profile: impl Into<String>,
        metadata_ms: u64,
        codegen_ms: u64,
        link_ms: u64,
        pack_ms: u64,
        deps: &[&str],
    ) -> Self {
        Self {
            name: name.into(),
            target: target.into(),
            profile: profile.into(),
            deps: deps.iter().map(|s| (*s).to_string()).collect(),
            metadata_ms,
            codegen_ms,
            link_ms,
            pack_ms,
            is_binary: true,
            rustflags: String::new(),
        }
    }

    /// Total historical CPU time across all stages of this crate.
    pub fn total_cpu_ms(&self) -> u64 {
        self.metadata_ms
            .saturating_add(self.codegen_ms)
            .saturating_add(self.link_ms)
            .saturating_add(self.pack_ms)
    }

    /// Historical duration for a specific stage.
    pub fn stage_duration_ms(&self, stage: CompileStage) -> u64 {
        match stage {
            CompileStage::Metadata => self.metadata_ms,
            CompileStage::Codegen => self.codegen_ms,
            CompileStage::Link => self.link_ms,
            CompileStage::Pack => self.pack_ms,
        }
    }
}

/// Errors returned during DAG construction, validation, or scheduling.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DagError {
    DuplicateCrate(String),
    MissingDependency {
        crate_name: String,
        dependency: String,
    },
    CycleDetected(Vec<String>),
    NoCoresConfigured,
}

impl fmt::Display for DagError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DuplicateCrate(name) => write!(f, "duplicate crate in build graph: {name}"),
            Self::MissingDependency {
                crate_name,
                dependency,
            } => write!(
                f,
                "crate '{crate_name}' depends on missing crate '{dependency}'"
            ),
            Self::CycleDetected(cycle) => {
                write!(f, "dependency cycle detected: {}", cycle.join(" -> "))
            }
            Self::NoCoresConfigured => write!(f, "scheduler requires at least one P-core or E-core"),
        }
    }
}

/// A scheduled `(crate, stage)` task in the output timeline.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScheduledTask {
    pub crate_name: String,
    pub stage: CompileStage,
    pub start_ms: u64,
    pub end_ms: u64,
    pub duration_ms: u64,
    pub core: CoreSlot,
    pub preferred_class: CoreClass,
    pub critical_path_weight_ms: u64,
    pub wave: usize,
    pub is_critical_path: bool,
}

/// Summary of one topological wave in the build plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WaveSummary {
    pub wave_index: usize,
    pub task_count: usize,
    pub start_ms: u64,
    pub end_ms: u64,
    pub total_cpu_ms: u64,
    pub top_crates: Vec<String>,
}

/// Complete output of scheduling a [`BuildGraph`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SchedulePlan {
    pub tasks: Vec<ScheduledTask>,
    pub waves: Vec<WaveSummary>,
    pub makespan_ms: u64,
    pub total_cpu_ms: u64,
    pub critical_path_ms: u64,
    pub critical_path_chain: Vec<String>,
    pub p_core_busy_ms: u64,
    pub e_core_busy_ms: u64,
    pub p_cores: usize,
    pub e_cores: usize,
    pub rmeta_pipelining: bool,
    pub policy: SchedulePolicy,
}

impl SchedulePlan {
    /// Effective parallelism (`total_cpu_ms / makespan_ms`).
    pub fn parallelism(&self) -> f64 {
        if self.makespan_ms == 0 {
            0.0
        } else {
            self.total_cpu_ms as f64 / self.makespan_ms as f64
        }
    }

    /// P-core utilization percentage (`0.0..=100.0`).
    pub fn p_core_utilization_pct(&self) -> f64 {
        let cap = self.makespan_ms.saturating_mul(self.p_cores as u64);
        if cap == 0 {
            0.0
        } else {
            (self.p_core_busy_ms as f64 * 100.0) / cap as f64
        }
    }

    /// E-core utilization percentage (`0.0..=100.0`).
    pub fn e_core_utilization_pct(&self) -> f64 {
        let cap = self.makespan_ms.saturating_mul(self.e_cores as u64);
        if cap == 0 {
            0.0
        } else {
            (self.e_core_busy_ms as f64 * 100.0) / cap as f64
        }
    }

    /// Speedup factor relative to a baseline schedule (`baseline.makespan_ms / self.makespan_ms`).
    pub fn speedup_vs(&self, baseline: &SchedulePlan) -> f64 {
        if self.makespan_ms == 0 {
            1.0
        } else {
            baseline.makespan_ms as f64 / self.makespan_ms as f64
        }
    }
}

const NAME_TABLE_EMPTY: u32 = u32::MAX;
const NAME_TABLE_INIT_CAP: usize = 32;

#[inline]
fn hash_crate_name(name: &str) -> usize {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in name.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    (h ^ (h >> 32)) as usize
}

/// Directed acyclic build graph of SexOS crates and stages.
#[derive(Clone, Debug, Default)]
pub struct BuildGraph {
    nodes: Vec<CrateNode>,
    /// Open-addressed hash table mapping `nodes[idx].name` -> `idx as u32`
    /// (zero duplicate `String` allocations and O(1) lookup).
    index_table: Vec<u32>,
}

impl BuildGraph {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    fn find_index(&self, name: &str) -> Option<usize> {
        if self.index_table.is_empty() {
            return None;
        }
        let mask = self.index_table.len() - 1;
        let mut pos = hash_crate_name(name) & mask;
        loop {
            let slot = self.index_table[pos];
            if slot == NAME_TABLE_EMPTY {
                return None;
            }
            let idx = slot as usize;
            if self.nodes[idx].name == name {
                return Some(idx);
            }
            pos = (pos + 1) & mask;
        }
    }

    fn grow_index_table(&mut self) {
        let new_cap = if self.index_table.is_empty() {
            NAME_TABLE_INIT_CAP
        } else {
            self.index_table.len().saturating_mul(2)
        };
        let mask = new_cap - 1;
        let mut new_table = vec![NAME_TABLE_EMPTY; new_cap];
        for (idx, node) in self.nodes.iter().enumerate() {
            let mut pos = hash_crate_name(&node.name) & mask;
            while new_table[pos] != NAME_TABLE_EMPTY {
                pos = (pos + 1) & mask;
            }
            new_table[pos] = idx as u32;
        }
        self.index_table = new_table;
    }

    /// Returns all crate nodes in insertion order.
    pub fn nodes(&self) -> &[CrateNode] {
        &self.nodes
    }

    /// Number of crates in the graph.
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Returns true if the graph has no crates.
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Look up a crate node by name.
    pub fn get(&self, name: &str) -> Option<&CrateNode> {
        self.find_index(name).map(|idx| &self.nodes[idx])
    }

    /// Adds a crate node to the graph. Rejects duplicate crate names.
    pub fn add_crate(&mut self, node: CrateNode) -> Result<usize, DagError> {
        if self.find_index(&node.name).is_some() {
            return Err(DagError::DuplicateCrate(node.name));
        }
        let idx = self.nodes.len();
        let name_hash = hash_crate_name(&node.name);
        self.nodes.push(node);
        if self.index_table.is_empty() || self.nodes.len().saturating_mul(2) > self.index_table.len()
        {
            self.grow_index_table();
        } else {
            let mask = self.index_table.len() - 1;
            let mut pos = name_hash & mask;
            while self.index_table[pos] != NAME_TABLE_EMPTY {
                pos = (pos + 1) & mask;
            }
            self.index_table[pos] = idx as u32;
        }
        Ok(idx)
    }

    /// Adds a dependency edge (`crate_name` depends on `dep_name`).
    pub fn add_dependency(&mut self, crate_name: &str, dep_name: &str) -> Result<(), DagError> {
        let idx = self
            .find_index(crate_name)
            .ok_or_else(|| DagError::MissingDependency {
                crate_name: crate_name.to_string(),
                dependency: crate_name.to_string(),
            })?;
        if self.find_index(dep_name).is_none() {
            return Err(DagError::MissingDependency {
                crate_name: crate_name.to_string(),
                dependency: dep_name.to_string(),
            });
        }
        if !self.nodes[idx].deps.iter().any(|d| d == dep_name) {
            self.nodes[idx].deps.push(dep_name.to_string());
        }
        Ok(())
    }
}

/// Compact bitset tracking idle cores for O(1) lowest-index core selection.
struct CoreBitset {
    inline: u64,
    extra: Vec<u64>,
}

impl CoreBitset {
    fn new(count: usize) -> Self {
        if count <= 64 {
            let inline = if count == 64 {
                u64::MAX
            } else {
                (1u64 << count) - 1
            };
            Self {
                inline,
                extra: Vec::new(),
            }
        } else {
            let full_words = count / 64;
            let rem = count % 64;
            let mut extra = vec![u64::MAX; full_words - 1];
            if rem > 0 {
                extra.push((1u64 << rem) - 1);
            }
            Self {
                inline: u64::MAX,
                extra,
            }
        }
    }

    #[inline]
    fn has_idle(&self) -> bool {
        if self.inline != 0 {
            return true;
        }
        self.extra.iter().any(|&w| w != 0)
    }

    #[inline]
    fn take_lowest(&mut self) -> Option<usize> {
        if self.inline != 0 {
            let bit = self.inline.trailing_zeros() as usize;
            self.inline &= self.inline - 1;
            return Some(bit);
        }
        for (wi, word) in self.extra.iter_mut().enumerate() {
            if *word != 0 {
                let bit = word.trailing_zeros() as usize;
                *word &= *word - 1;
                return Some((wi + 1) * 64 + bit);
            }
        }
        None
    }

    #[inline]
    fn release(&mut self, idx: usize) {
        if idx < 64 {
            self.inline |= 1u64 << idx;
        } else {
            let wi = (idx / 64) - 1;
            let bit = idx % 64;
            if let Some(word) = self.extra.get_mut(wi) {
                *word |= 1u64 << bit;
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct ReadyItem {
    primary: u64,
    secondary: u64,
    rev_tid: Reverse<usize>,
}

impl BuildGraph {
    /// Resolves all crate dependency indices into a flat CSR (`offsets`, `edges`)
    /// once and verifies acyclicity via an iterative 3-color DFS (immune to stack
    /// overflow on deep chains).
    fn resolve_and_validate(&self) -> Result<(Vec<usize>, Vec<usize>), DagError> {
        let n = self.nodes.len();
        let total_deps: usize = self.nodes.iter().map(|node| node.deps.len()).sum();
        let mut dep_offsets = Vec::with_capacity(n + 1);
        let mut dep_edges = Vec::with_capacity(total_deps);
        dep_offsets.push(0);

        for node in &self.nodes {
            for dep in &node.deps {
                let idx = self.find_index(dep).ok_or_else(|| {
                    DagError::MissingDependency {
                        crate_name: node.name.clone(),
                        dependency: dep.clone(),
                    }
                })?;
                dep_edges.push(idx);
            }
            dep_offsets.push(dep_edges.len());
        }

        // Iterative 3-color DFS (0 = unvisited, 1 = visiting, 2 = visited).
        let mut color = vec![0u8; n];
        let mut stack: Vec<(usize, usize)> = Vec::new();
        let mut path: Vec<usize> = Vec::new();

        for start in 0..n {
            if color[start] != 0 {
                continue;
            }
            color[start] = 1;
            path.push(start);
            stack.push((start, dep_offsets[start]));

            while let Some((u, edge_pos)) = stack.last_mut() {
                let u_idx = *u;
                if *edge_pos < dep_offsets[u_idx + 1] {
                    let v = dep_edges[*edge_pos];
                    *edge_pos += 1;
                    if color[v] == 1 {
                        let pos = path.iter().position(|&x| x == v).unwrap_or(0);
                        let mut cycle: Vec<String> = path[pos..]
                            .iter()
                            .map(|&idx| self.nodes[idx].name.clone())
                            .collect();
                        cycle.push(self.nodes[v].name.clone());
                        return Err(DagError::CycleDetected(cycle));
                    } else if color[v] == 0 {
                        color[v] = 1;
                        path.push(v);
                        stack.push((v, dep_offsets[v]));
                    }
                } else {
                    color[u_idx] = 2;
                    path.pop();
                    stack.pop();
                }
            }
        }

        Ok((dep_offsets, dep_edges))
    }

    /// Validates that all referenced dependencies exist and that the graph is acyclic.
    pub fn validate(&self) -> Result<(), DagError> {
        self.resolve_and_validate().map(|_| ())
    }

    /// Computes a deterministic topological order (dependencies before dependents).
    pub fn topological_order(&self) -> Result<Vec<usize>, DagError> {
        let (dep_offsets, dep_edges) = self.resolve_and_validate()?;
        let n = self.nodes.len();
        let mut in_deg = vec![0usize; n];
        let mut out_counts = vec![0usize; n];

        for i in 0..n {
            let deps = &dep_edges[dep_offsets[i]..dep_offsets[i + 1]];
            in_deg[i] = deps.len();
            for &d in deps {
                out_counts[d] += 1;
            }
        }

        // Build compressed sparse row (CSR) adjacency for dependents: 1 allocation.
        let mut offsets = vec![0usize; n + 1];
        for i in 0..n {
            offsets[i + 1] = offsets[i] + out_counts[i];
        }
        let mut cursor = offsets[..n].to_vec();
        let mut edges = vec![0usize; dep_edges.len()];
        for i in 0..n {
            for &d in &dep_edges[dep_offsets[i]..dep_offsets[i + 1]] {
                edges[cursor[d]] = i;
                cursor[d] += 1;
            }
        }

        let mut ready: BinaryHeap<Reverse<usize>> = BinaryHeap::new();
        for (i, &deg) in in_deg.iter().enumerate() {
            if deg == 0 {
                ready.push(Reverse(i));
            }
        }
        let mut order = Vec::with_capacity(n);

        while let Some(Reverse(u)) = ready.pop() {
            order.push(u);
            for &v in &edges[offsets[u]..offsets[u + 1]] {
                in_deg[v] -= 1;
                if in_deg[v] == 0 {
                    ready.push(Reverse(v));
                }
            }
        }

        Ok(order)
    }

    /// Schedules the build graph under the provided [`SchedulerConfig`].
    pub fn schedule(&self, config: &SchedulerConfig) -> Result<SchedulePlan, DagError> {
        let (dep_offsets, dep_edges) = self.resolve_and_validate()?;
        if config.p_cores == 0 && config.e_cores == 0 {
            return Err(DagError::NoCoresConfigured);
        }

        let n = self.nodes.len();

        // 1. Expand each crate into concrete stage tasks.
        struct Task {
            crate_idx: usize,
            stage: CompileStage,
            duration_ms: u64,
            in_deg: usize,
            succs: Vec<usize>,
        }

        let mut tasks: Vec<Task> = Vec::with_capacity(n * 3);
        let mut task_map: Vec<[Option<usize>; 4]> = vec![[None; 4]; n];

        for (ci, node) in self.nodes.iter().enumerate() {
            let mut has_any = false;
            for (si, &stage) in CompileStage::ALL.iter().enumerate() {
                let dur = node.stage_duration_ms(stage);
                let include = match stage {
                    CompileStage::Metadata => dur > 0,
                    CompileStage::Codegen => dur > 0,
                    CompileStage::Link => node.is_binary && dur > 0,
                    CompileStage::Pack => dur > 0,
                };
                if include {
                    let tid = tasks.len();
                    tasks.push(Task {
                        crate_idx: ci,
                        stage,
                        duration_ms: dur,
                        in_deg: 0,
                        succs: Vec::new(),
                    });
                    task_map[ci][si] = Some(tid);
                    has_any = true;
                }
            }
            // Ensure zero-duration placeholder stages still produce a 0ms Pack task
            // so dependency chains remain connected.
            if !has_any {
                let tid = tasks.len();
                tasks.push(Task {
                    crate_idx: ci,
                    stage: CompileStage::Pack,
                    duration_ms: 0,
                    in_deg: 0,
                    succs: Vec::new(),
                });
                task_map[ci][3] = Some(tid);
            }
        }

        let num_tasks = tasks.len();
        if num_tasks == 0 {
            return Ok(SchedulePlan {
                tasks: Vec::new(),
                waves: Vec::new(),
                makespan_ms: 0,
                total_cpu_ms: 0,
                critical_path_ms: 0,
                critical_path_chain: Vec::new(),
                p_core_busy_ms: 0,
                e_core_busy_ms: 0,
                p_cores: config.p_cores,
                e_cores: config.e_cores,
                rmeta_pipelining: config.rmeta_pipelining,
                policy: config.policy,
            });
        }

        let first_task_of = |ci: usize, tm: &[[Option<usize>; 4]]| -> Option<usize> {
            tm[ci].iter().copied().flatten().next()
        };
        let last_task_of = |ci: usize, tm: &[[Option<usize>; 4]]| -> Option<usize> {
            tm[ci].iter().rev().copied().flatten().next()
        };

        // O(1) per-target edge deduplication using generation stamps.
        let mut pred_stamp = vec![0u32; num_tasks];
        let mut cur_stamp = 0u32;
        let next_stamp = |stamp: &mut u32, buf: &mut [u32]| -> u32 {
            *stamp = stamp.wrapping_add(1);
            if *stamp == 0 {
                buf.fill(0);
                *stamp = 1;
            }
            *stamp
        };

        // Intra-crate stage edges: Metadata -> Codegen -> Link -> Pack.
        for slot_arr in &task_map {
            let mut prev: Option<usize> = None;
            for &slot in slot_arr {
                if let Some(tid) = slot {
                    if let Some(p) = prev {
                        tasks[p].succs.push(tid);
                        tasks[tid].in_deg += 1;
                    }
                    prev = Some(tid);
                }
            }
        }

        // Compute transitive dependency bitsets once in topological crate order when pipelining.
        let words_per_crate = n.div_ceil(64);
        let mut trans_deps: Vec<u64> = Vec::new();
        let mut has_any_link = false;
        if config.rmeta_pipelining {
            has_any_link = task_map.iter().any(|tm| tm[2].is_some());
            if has_any_link && words_per_crate > 0 {
                // Quick crate topological order for bottom-up bitset OR propagation.
                let mut c_in = vec![0usize; n];
                let mut c_out_cnt = vec![0usize; n];
                for i in 0..n {
                    let deps = &dep_edges[dep_offsets[i]..dep_offsets[i + 1]];
                    c_in[i] = deps.len();
                    for &d in deps {
                        c_out_cnt[d] += 1;
                    }
                }
                let mut c_off = vec![0usize; n + 1];
                for i in 0..n {
                    c_off[i + 1] = c_off[i] + c_out_cnt[i];
                }
                let mut c_cur = c_off[..n].to_vec();
                let mut c_edges = vec![0usize; dep_edges.len()];
                for i in 0..n {
                    for &d in &dep_edges[dep_offsets[i]..dep_offsets[i + 1]] {
                        c_edges[c_cur[d]] = i;
                        c_cur[d] += 1;
                    }
                }
                let mut q: Vec<usize> = Vec::with_capacity(n);
                for (i, &deg) in c_in.iter().enumerate() {
                    if deg == 0 {
                        q.push(i);
                    }
                }
                let mut head = 0usize;
                while head < q.len() {
                    let u = q[head];
                    head += 1;
                    for &v in &c_edges[c_off[u]..c_off[u + 1]] {
                        c_in[v] -= 1;
                        if c_in[v] == 0 {
                            q.push(v);
                        }
                    }
                }

                trans_deps = vec![0u64; n * words_per_crate];
                for &u in &q {
                    let u_base = u * words_per_crate;
                    for &d in &dep_edges[dep_offsets[u]..dep_offsets[u + 1]] {
                        trans_deps[u_base + (d / 64)] |= 1u64 << (d % 64);
                        let d_base = d * words_per_crate;
                        for w in 0..words_per_crate {
                            trans_deps[u_base + w] |= trans_deps[d_base + w];
                        }
                    }
                }
            }
        }

        // Inter-crate dependency edges (with or without .rmeta pipelining).
        for ci in 0..n {
            let ci_deps = &dep_edges[dep_offsets[ci]..dep_offsets[ci + 1]];
            if config.rmeta_pipelining {
                if let Some(c_meta) = task_map[ci][0].or_else(|| first_task_of(ci, &task_map)) {
                    let st = next_stamp(&mut cur_stamp, &mut pred_stamp);
                    pred_stamp[c_meta] = st;
                    for &di in ci_deps {
                        let d_unblock = if self.nodes[di].is_binary {
                            last_task_of(di, &task_map)
                        } else {
                            task_map[di][0].or_else(|| last_task_of(di, &task_map))
                        };
                        if let Some(from) = d_unblock {
                            if pred_stamp[from] != st {
                                pred_stamp[from] = st;
                                tasks[from].succs.push(c_meta);
                                tasks[c_meta].in_deg += 1;
                            }
                        }
                    }
                }

                if let Some(link_tid) = task_map[ci][2] {
                    let st = next_stamp(&mut cur_stamp, &mut pred_stamp);
                    pred_stamp[link_tid] = st;
                    // Mark intra-crate predecessor of link_tid to avoid duplicates.
                    if let Some(prev_intra) = task_map[ci][1].or(task_map[ci][0]) {
                        pred_stamp[prev_intra] = st;
                    }
                    // Direct deps without Codegen fall back to their terminal stage.
                    for &di in ci_deps {
                        if let Some(from) =
                            task_map[di][1].or_else(|| last_task_of(di, &task_map))
                        {
                            if pred_stamp[from] != st {
                                pred_stamp[from] = st;
                                tasks[from].succs.push(link_tid);
                                tasks[link_tid].in_deg += 1;
                            }
                        }
                    }
                    // Transitive Codegen completion before binary Link via bitset scan.
                    if has_any_link && words_per_crate > 0 {
                        let base = ci * words_per_crate;
                        for w in 0..words_per_crate {
                            let mut bits = trans_deps[base + w];
                            while bits != 0 {
                                let b = bits.trailing_zeros() as usize;
                                bits &= bits - 1;
                                let di = w * 64 + b;
                                if let Some(cg_tid) = task_map[di][1] {
                                    if pred_stamp[cg_tid] != st {
                                        pred_stamp[cg_tid] = st;
                                        tasks[cg_tid].succs.push(link_tid);
                                        tasks[link_tid].in_deg += 1;
                                    }
                                }
                            }
                        }
                    }
                }
            } else if let Some(to) = first_task_of(ci, &task_map) {
                let st = next_stamp(&mut cur_stamp, &mut pred_stamp);
                pred_stamp[to] = st;
                for &di in ci_deps {
                    if let Some(from) = last_task_of(di, &task_map) {
                        if pred_stamp[from] != st {
                            pred_stamp[from] = st;
                            tasks[from].succs.push(to);
                            tasks[to].in_deg += 1;
                        }
                    }
                }
            }
        }

        // 2. Topological order on the task DAG for b-level (critical path) & wave depth.
        let mut in_deg: Vec<usize> = tasks.iter().map(|t| t.in_deg).collect();
        let mut topo: Vec<usize> = Vec::with_capacity(num_tasks);
        let mut wave_depth = vec![0usize; num_tasks];
        let mut queue: BinaryHeap<Reverse<usize>> = BinaryHeap::new();
        for (i, &deg) in in_deg.iter().enumerate() {
            if deg == 0 {
                queue.push(Reverse(i));
            }
        }

        while let Some(Reverse(u)) = queue.pop() {
            topo.push(u);
            let next_wave = wave_depth[u] + 1;
            for &v in &tasks[u].succs {
                if next_wave > wave_depth[v] {
                    wave_depth[v] = next_wave;
                }
                in_deg[v] -= 1;
                if in_deg[v] == 0 {
                    queue.push(Reverse(v));
                }
            }
        }

        // Bottom-level (b_level): longest remaining weighted path from task to sink.
        let mut b_level = vec![0u64; num_tasks];
        let mut cp_next: Vec<Option<usize>> = vec![None; num_tasks];
        for &u in topo.iter().rev() {
            let mut best_succ = 0u64;
            let mut best_next = None;
            for &v in &tasks[u].succs {
                if b_level[v] > best_succ {
                    best_succ = b_level[v];
                    best_next = Some(v);
                }
            }
            b_level[u] = tasks[u].duration_ms.saturating_add(best_succ);
            cp_next[u] = best_next;
        }

        // Extract the critical path chain.
        let mut cp_start = 0usize;
        let mut critical_path_ms = 0u64;
        for (i, &w) in b_level.iter().enumerate() {
            if w > critical_path_ms {
                critical_path_ms = w;
                cp_start = i;
            }
        }
        let mut is_cp = vec![false; num_tasks];
        let mut critical_path_chain = Vec::new();
        let mut cur = Some(cp_start);
        while let Some(u) = cur {
            is_cp[u] = true;
            critical_path_chain.push(format!(
                "{}:{}",
                self.nodes[tasks[u].crate_idx].name, tasks[u].stage
            ));
            cur = cp_next[u];
        }

        // 3. Event-driven heterogeneous core simulation with O(1) core bitsets & binary heaps.
        let mut p_idle = CoreBitset::new(config.p_cores);
        let mut e_idle = CoreBitset::new(config.e_cores);
        let mut p_core_busy_ms = 0u64;
        let mut e_core_busy_ms = 0u64;

        let mut remaining_preds: Vec<usize> = tasks.iter().map(|t| t.in_deg).collect();
        let mut earliest_ready = vec![0u64; num_tasks];

        let preferred_class_of = |tid: usize| -> CoreClass {
            let t = &tasks[tid];
            match t.stage {
                CompileStage::Pack => CoreClass::ECore,
                CompileStage::Metadata | CompileStage::Codegen | CompileStage::Link => {
                    if is_cp[tid] || t.duration_ms >= config.p_core_threshold_ms {
                        CoreClass::PCore
                    } else {
                        CoreClass::ECore
                    }
                }
            }
        };

        let make_ready_item = |tid: usize, earliest: u64| -> ReadyItem {
            match config.policy {
                SchedulePolicy::CriticalPath => ReadyItem {
                    primary: b_level[tid],
                    secondary: tasks[tid].duration_ms,
                    rev_tid: Reverse(tid),
                },
                SchedulePolicy::Fifo => ReadyItem {
                    primary: u64::MAX - earliest,
                    secondary: 0,
                    rev_tid: Reverse(tid),
                },
            }
        };

        let mut ready_all: BinaryHeap<ReadyItem> = BinaryHeap::new();
        let mut ready_p: BinaryHeap<ReadyItem> = BinaryHeap::new();
        let mut ready_e: BinaryHeap<ReadyItem> = BinaryHeap::new();

        for (tid, &preds) in remaining_preds.iter().enumerate() {
            if preds == 0 {
                let item = make_ready_item(tid, 0);
                if config.allow_core_spillover {
                    ready_all.push(item);
                } else {
                    match preferred_class_of(tid) {
                        CoreClass::PCore => ready_p.push(item),
                        CoreClass::ECore => ready_e.push(item),
                    }
                }
            }
        }

        // Min-heap of running tasks: (finish_ms, tid, Option<CoreSlot to release>).
        let mut running: BinaryHeap<Reverse<(u64, usize, Option<CoreSlot>)>> = BinaryHeap::new();
        let mut scheduled_tasks: Vec<ScheduledTask> = Vec::with_capacity(num_tasks);
        let mut now_ms = 0u64;

        while scheduled_tasks.len() < num_tasks {
            // Complete all tasks finishing at or before `now_ms`.
            while let Some(&Reverse((fin, _, _))) = running.peek() {
                if fin > now_ms {
                    break;
                }
                let Reverse((fin, tid, release_slot)) = running.pop().unwrap();
                if let Some(slot) = release_slot {
                    match slot.class {
                        CoreClass::PCore => p_idle.release(slot.index),
                        CoreClass::ECore => e_idle.release(slot.index),
                    }
                }
                for &succ in &tasks[tid].succs {
                    if fin > earliest_ready[succ] {
                        earliest_ready[succ] = fin;
                    }
                    remaining_preds[succ] -= 1;
                    if remaining_preds[succ] == 0 {
                        let item = make_ready_item(succ, earliest_ready[succ]);
                        if config.allow_core_spillover {
                            ready_all.push(item);
                        } else {
                            match preferred_class_of(succ) {
                                CoreClass::PCore => ready_p.push(item),
                                CoreClass::ECore => ready_e.push(item),
                            }
                        }
                    }
                }
            }

            // Dispatch ready tasks onto idle cores in exact policy priority order.
            let mut dispatched = false;
            if config.allow_core_spillover {
                while p_idle.has_idle() || e_idle.has_idle() {
                    let Some(item) = ready_all.pop() else {
                        break;
                    };
                    let tid = item.rev_tid.0;
                    let pref = preferred_class_of(tid);
                    let slot = match pref {
                        CoreClass::PCore => {
                            if let Some(p) = p_idle.take_lowest() {
                                CoreSlot {
                                    class: CoreClass::PCore,
                                    index: p,
                                }
                            } else {
                                let e = e_idle.take_lowest().unwrap();
                                CoreSlot {
                                    class: CoreClass::ECore,
                                    index: e,
                                }
                            }
                        }
                        CoreClass::ECore => {
                            if let Some(e) = e_idle.take_lowest() {
                                CoreSlot {
                                    class: CoreClass::ECore,
                                    index: e,
                                }
                            } else {
                                let p = p_idle.take_lowest().unwrap();
                                CoreSlot {
                                    class: CoreClass::PCore,
                                    index: p,
                                }
                            }
                        }
                    };

                    let dur = tasks[tid].duration_ms;
                    let end = now_ms.saturating_add(dur);
                    let release_slot = if dur == 0 {
                        // Zero-duration task does not block the core for same-tick dispatches.
                        match slot.class {
                            CoreClass::PCore => p_idle.release(slot.index),
                            CoreClass::ECore => e_idle.release(slot.index),
                        }
                        None
                    } else {
                        match slot.class {
                            CoreClass::PCore => {
                                p_core_busy_ms = p_core_busy_ms.saturating_add(dur);
                            }
                            CoreClass::ECore => {
                                e_core_busy_ms = e_core_busy_ms.saturating_add(dur);
                            }
                        }
                        Some(slot)
                    };

                    running.push(Reverse((end, tid, release_slot)));
                    scheduled_tasks.push(ScheduledTask {
                        crate_name: self.nodes[tasks[tid].crate_idx].name.clone(),
                        stage: tasks[tid].stage,
                        start_ms: now_ms,
                        end_ms: end,
                        duration_ms: dur,
                        core: slot,
                        preferred_class: pref,
                        critical_path_weight_ms: b_level[tid],
                        wave: wave_depth[tid],
                        is_critical_path: is_cp[tid],
                    });
                    dispatched = true;
                }
            } else {
                loop {
                    let cand_p = if p_idle.has_idle() {
                        ready_p.peek().copied()
                    } else {
                        None
                    };
                    let cand_e = if e_idle.has_idle() {
                        ready_e.peek().copied()
                    } else {
                        None
                    };

                    let (tid, pref, slot) = match (cand_p, cand_e) {
                        (Some(ip), Some(ie)) => {
                            if ip >= ie {
                                ready_p.pop();
                                let p = p_idle.take_lowest().unwrap();
                                (
                                    ip.rev_tid.0,
                                    CoreClass::PCore,
                                    CoreSlot {
                                        class: CoreClass::PCore,
                                        index: p,
                                    },
                                )
                            } else {
                                ready_e.pop();
                                let e = e_idle.take_lowest().unwrap();
                                (
                                    ie.rev_tid.0,
                                    CoreClass::ECore,
                                    CoreSlot {
                                        class: CoreClass::ECore,
                                        index: e,
                                    },
                                )
                            }
                        }
                        (Some(ip), None) => {
                            ready_p.pop();
                            let p = p_idle.take_lowest().unwrap();
                            (
                                ip.rev_tid.0,
                                CoreClass::PCore,
                                CoreSlot {
                                    class: CoreClass::PCore,
                                    index: p,
                                },
                            )
                        }
                        (None, Some(ie)) => {
                            ready_e.pop();
                            let e = e_idle.take_lowest().unwrap();
                            (
                                ie.rev_tid.0,
                                CoreClass::ECore,
                                CoreSlot {
                                    class: CoreClass::ECore,
                                    index: e,
                                },
                            )
                        }
                        (None, None) => break,
                    };

                    let dur = tasks[tid].duration_ms;
                    let end = now_ms.saturating_add(dur);
                    let release_slot = if dur == 0 {
                        match slot.class {
                            CoreClass::PCore => p_idle.release(slot.index),
                            CoreClass::ECore => e_idle.release(slot.index),
                        }
                        None
                    } else {
                        match slot.class {
                            CoreClass::PCore => {
                                p_core_busy_ms = p_core_busy_ms.saturating_add(dur);
                            }
                            CoreClass::ECore => {
                                e_core_busy_ms = e_core_busy_ms.saturating_add(dur);
                            }
                        }
                        Some(slot)
                    };

                    running.push(Reverse((end, tid, release_slot)));
                    scheduled_tasks.push(ScheduledTask {
                        crate_name: self.nodes[tasks[tid].crate_idx].name.clone(),
                        stage: tasks[tid].stage,
                        start_ms: now_ms,
                        end_ms: end,
                        duration_ms: dur,
                        core: slot,
                        preferred_class: pref,
                        critical_path_weight_ms: b_level[tid],
                        wave: wave_depth[tid],
                        is_critical_path: is_cp[tid],
                    });
                    dispatched = true;
                }
            }

            if !dispatched && scheduled_tasks.len() < num_tasks {
                if let Some(&Reverse((next_time, _, _))) = running.peek() {
                    now_ms = next_time.max(now_ms);
                } else {
                    // Fail cleanly instead of spinning forever if spillover is disabled
                    // and a required core class has zero cores configured.
                    return Err(DagError::NoCoresConfigured);
                }
            }
        }

        let mut makespan_ms = 0u64;
        let mut total_cpu_ms = 0u64;
        let mut max_wave = 0usize;
        for t in &scheduled_tasks {
            if t.end_ms > makespan_ms {
                makespan_ms = t.end_ms;
            }
            total_cpu_ms = total_cpu_ms.saturating_add(t.duration_ms);
            if t.wave > max_wave {
                max_wave = t.wave;
            }
        }

        // 4. Single-pass O(T) wave bucketing.
        let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); max_wave + 1];
        for (idx, t) in scheduled_tasks.iter().enumerate() {
            buckets[t.wave].push(idx);
        }

        let mut waves = Vec::with_capacity(max_wave + 1);
        for (w, mut idxs) in buckets.into_iter().enumerate() {
            if idxs.is_empty() {
                continue;
            }
            idxs.sort_by(|&a, &b| {
                scheduled_tasks[b]
                    .critical_path_weight_ms
                    .cmp(&scheduled_tasks[a].critical_path_weight_ms)
                    .then_with(|| {
                        scheduled_tasks[b]
                            .duration_ms
                            .cmp(&scheduled_tasks[a].duration_ms)
                    })
            });
            let mut start_ms = u64::MAX;
            let mut end_ms = 0u64;
            let mut wave_cpu = 0u64;
            for &i in &idxs {
                let t = &scheduled_tasks[i];
                if t.start_ms < start_ms {
                    start_ms = t.start_ms;
                }
                if t.end_ms > end_ms {
                    end_ms = t.end_ms;
                }
                wave_cpu = wave_cpu.saturating_add(t.duration_ms);
            }
            let top_crates = idxs
                .iter()
                .take(4)
                .map(|&i| {
                    let t = &scheduled_tasks[i];
                    format!("{}:{}", t.crate_name, t.stage)
                })
                .collect();
            waves.push(WaveSummary {
                wave_index: w,
                task_count: idxs.len(),
                start_ms,
                end_ms,
                total_cpu_ms: wave_cpu,
                top_crates,
            });
        }

        Ok(SchedulePlan {
            tasks: scheduled_tasks,
            waves,
            makespan_ms,
            total_cpu_ms,
            critical_path_ms,
            critical_path_chain,
            p_core_busy_ms,
            e_core_busy_ms,
            p_cores: config.p_cores,
            e_cores: config.e_cores,
            rmeta_pipelining: config.rmeta_pipelining,
            policy: config.policy,
        })
    }
}

/// Constructs a realistic 80-crate SexOS build graph modeling foundation libraries,
/// core microkernel servers, graphics/3D/web/office/video engines, and flagship apps
/// (`sex-3d`, `polyamour`, `splicy-studio`, `gestalt`, `assuit`, `spreadeagle`, `web`, etc.).
///
/// Used by `sexbuild bench-dag` and integration tests to benchmark critical-path +
/// `.rmeta` pipelining makespan vs. greedy FIFO.
pub fn sexos_80_crate_graph() -> BuildGraph {
    fn add_lib(
        g: &mut BuildGraph,
        name: &str,
        tgt: &str,
        prof: &str,
        meta: u64,
        cg: u64,
        deps: &[&str],
    ) {
        g.add_crate(CrateNode::library(name, tgt, prof, meta, cg, deps))
            .expect("unique crate in 80-crate SexOS graph");
    }

    #[allow(clippy::too_many_arguments)]
    fn add_bin(
        g: &mut BuildGraph,
        name: &str,
        tgt: &str,
        prof: &str,
        meta: u64,
        cg: u64,
        link: u64,
        pack: u64,
        deps: &[&str],
    ) {
        g.add_crate(CrateNode::binary(
            name, tgt, prof, meta, cg, link, pack, deps,
        ))
        .expect("unique crate in 80-crate SexOS graph");
    }

    let mut g = BuildGraph::new();

    // --- Layer 0: Core ABI & bare-metal primitives (10 crates) ---
    add_lib(&mut g, "sex-abi", "x86_64-sex", "release", 280, 520, &[]);
    add_lib(&mut g, "sex-pdx", "x86_64-sex", "release", 620, 1480, &["sex-abi"]);
    add_lib(&mut g, "sex-color", "x86_64-sex", "release", 240, 460, &[]);
    add_lib(&mut g, "sex-font", "x86_64-sex", "release", 480, 1220, &["sex-pdx"]);
    add_lib(
        &mut g,
        "sex-shape",
        "x86_64-sex",
        "release",
        540,
        1460,
        &["sex-font"],
    );
    add_lib(
        &mut g,
        "sex-icons",
        "x86_64-sex",
        "release",
        310,
        790,
        &["sex-color"],
    );
    add_lib(
        &mut g,
        "sex-theme",
        "x86_64-sex",
        "release",
        260,
        440,
        &["sex-color", "sex-icons"],
    );
    add_lib(&mut g, "sex-l10n", "x86_64-sex", "release", 220, 380, &[]);
    add_lib(&mut g, "sex-keymap", "x86_64-sex", "release", 190, 310, &[]);
    add_lib(
        &mut g,
        "sex-hotswap",
        "x86_64-sex",
        "release",
        380,
        720,
        &["sex-pdx"],
    );

    // --- Layer 1: UI, runtime, networking, storage & GPU libraries (18 crates) ---
    add_lib(
        &mut g,
        "weft",
        "x86_64-sex-app",
        "release",
        1150,
        3450,
        &["sex-pdx", "sex-shape", "sex-theme", "sex-l10n"],
    );
    add_lib(
        &mut g,
        "sex-app",
        "x86_64-sex-app",
        "release",
        890,
        2410,
        &["weft", "sex-keymap"],
    );
    add_lib(
        &mut g,
        "sex-egui",
        "x86_64-sex-app",
        "release",
        960,
        2840,
        &["sex-app"],
    );
    add_lib(
        &mut g,
        "sex-gl",
        "x86_64-sex-app",
        "lean-fast",
        1850,
        6450,
        &["sex-pdx", "sex-color"],
    );
    add_lib(
        &mut g,
        "sex-3d",
        "x86_64-sex-app",
        "lean-fast",
        2600,
        9800,
        &["sex-gl", "sex-app"],
    );
    add_lib(
        &mut g,
        "sex-scene-gpu",
        "x86_64-sex",
        "lean-fast",
        1200,
        3800,
        &["sex-gl", "sex-pdx"],
    );
    add_lib(
        &mut g,
        "sex-html",
        "x86_64-sex-app",
        "lean-fast",
        1750,
        6250,
        &["sex-shape", "sex-color"],
    );
    add_lib(
        &mut g,
        "sex-js",
        "x86_64-sex-app",
        "lean-fast",
        2400,
        8900,
        &["sex-pdx"],
    );
    add_lib(
        &mut g,
        "sex-web",
        "x86_64-sex-app",
        "lean-fast",
        1900,
        6800,
        &["sex-html", "sex-js", "sex-app"],
    );
    add_lib(&mut g, "sexfs", "x86_64-sex", "release", 1100, 3200, &["sex-pdx"]);
    add_lib(&mut g, "sex-tls", "x86_64-sex", "release", 920, 2980, &["sex-pdx"]);
    add_lib(
        &mut g,
        "sex-office",
        "x86_64-sex-app",
        "lean",
        2100,
        7900,
        &["sex-shape", "sex-app"],
    );
    add_lib(
        &mut g,
        "sex-splice",
        "x86_64-sex-app",
        "lean-fast",
        2350,
        8650,
        &["sex-gl", "sex-app", "sex-color"],
    );
    add_lib(
        &mut g,
        "cabaret-core",
        "x86_64-sex-app",
        "lean-fast",
        1350,
        4250,
        &["sex-gl", "sex-color", "sex-app"],
    );
    add_lib(
        &mut g,
        "burlesque-core",
        "x86_64-sex-app",
        "lean",
        1180,
        3620,
        &["weft", "sex-office"],
    );
    add_lib(
        &mut g,
        "filigree-core",
        "x86_64-sex-app",
        "release",
        740,
        1960,
        &["sex-font", "sex-shape"],
    );
    add_lib(
        &mut g,
        "tailor-core",
        "x86_64-sex-app",
        "release",
        1250,
        3950,
        &["sex-tls", "sex-app"],
    );
    add_lib(
        &mut g,
        "drag-vmm",
        "x86_64-sex",
        "release",
        1120,
        3380,
        &["sex-pdx", "sex-abi"],
    );

    // --- Layer 2: Hardware drivers & subsystem libraries (12 crates) ---
    add_lib(
        &mut g,
        "sex-gpu-intel",
        "x86_64-sex",
        "release",
        980,
        2920,
        &["sex-pdx", "sex-scene-gpu"],
    );
    add_lib(
        &mut g,
        "sex-gpu-amd",
        "x86_64-sex",
        "release",
        940,
        2760,
        &["sex-pdx", "sex-scene-gpu"],
    );
    add_lib(
        &mut g,
        "sex-gpu-nv",
        "x86_64-sex",
        "release",
        1420,
        4580,
        &["sex-pdx", "sex-scene-gpu"],
    );
    add_lib(
        &mut g,
        "sex-iommu",
        "x86_64-sex",
        "release",
        410,
        890,
        &["sex-abi"],
    );
    add_lib(&mut g, "sex-kms", "x86_64-sex", "release", 520, 1280, &["sex-pdx"]);
    add_lib(
        &mut g,
        "sex-mesh",
        "x86_64-sex",
        "release",
        640,
        1660,
        &["sex-tls"],
    );
    add_lib(
        &mut g,
        "sex-mail",
        "x86_64-sex-app",
        "release",
        580,
        1520,
        &["sex-tls"],
    );
    add_lib(
        &mut g,
        "sex-voice",
        "x86_64-sex-app",
        "release",
        690,
        1910,
        &["sex-app"],
    );
    add_lib(
        &mut g,
        "quil-core",
        "x86_64-sex",
        "release",
        720,
        2180,
        &["sex-pdx", "sex-font"],
    );
    add_lib(
        &mut g,
        "spindle-shell",
        "x86_64-sex",
        "release",
        810,
        2390,
        &["sex-pdx", "sex-theme"],
    );
    add_lib(
        &mut g,
        "tether-proto",
        "x86_64-sex-app",
        "release",
        430,
        970,
        &["sex-tls"],
    );
    add_lib(
        &mut g,
        "polyamour-sdk",
        "x86_64-sex-app",
        "lean-fast",
        1650,
        5850,
        &["sex-3d"],
    );

    // --- Layer 3: Kernel & system servers (16 binaries) ---
    add_bin(
        &mut g,
        "sex-kernel",
        "x86_64-sex",
        "release",
        1800,
        6200,
        1400,
        350,
        &["sex-abi", "sex-iommu", "sex-hotswap"],
    );
    add_bin(
        &mut g,
        "sexdisplay",
        "x86_64-sex",
        "release",
        1350,
        4250,
        950,
        280,
        &["sex-kms", "sex-gpu-intel", "sex-gpu-amd", "sex-shape"],
    );
    add_bin(
        &mut g,
        "sexgpu-nv",
        "x86_64-sex",
        "release",
        1100,
        3400,
        820,
        240,
        &["sex-gpu-nv", "sex-kms"],
    );
    add_bin(
        &mut g,
        "sexfiles",
        "x86_64-sex",
        "release",
        1050,
        3150,
        780,
        220,
        &["sexfs", "sex-hotswap"],
    );
    add_bin(
        &mut g,
        "sexnet",
        "x86_64-sex",
        "release",
        980,
        2920,
        740,
        210,
        &["sex-tls", "sex-mesh", "sex-hotswap"],
    );
    add_bin(
        &mut g,
        "sexstore",
        "x86_64-sex",
        "release",
        620,
        1680,
        480,
        160,
        &["sexfs"],
    );
    add_bin(
        &mut g,
        "silk-shell",
        "x86_64-sex",
        "release",
        890,
        2510,
        640,
        190,
        &["spindle-shell", "weft"],
    );
    add_bin(
        &mut g,
        "silkbar",
        "x86_64-sex",
        "release",
        420,
        980,
        340,
        120,
        &["sex-theme", "sex-shape"],
    );
    add_bin(
        &mut g,
        "sexinput",
        "x86_64-sex",
        "release",
        380,
        820,
        290,
        110,
        &["sex-pdx", "sex-keymap"],
    );
    add_bin(
        &mut g,
        "sexusb",
        "x86_64-sex",
        "release",
        560,
        1440,
        410,
        140,
        &["sex-pdx", "sex-iommu"],
    );
    add_bin(
        &mut g,
        "sexbell",
        "x86_64-sex",
        "release",
        490,
        1210,
        360,
        130,
        &["sex-pdx"],
    );
    add_bin(
        &mut g,
        "sexacpi",
        "x86_64-sex",
        "release",
        450,
        1150,
        350,
        120,
        &["sex-pdx"],
    );
    add_bin(
        &mut g,
        "denim",
        "x86_64-sex",
        "release",
        520,
        1380,
        390,
        130,
        &["sex-pdx", "sex-tls"],
    );
    add_bin(
        &mut g,
        "quil",
        "x86_64-sex",
        "release",
        680,
        1820,
        480,
        160,
        &["quil-core", "sexfs"],
    );
    add_bin(
        &mut g,
        "linen",
        "x86_64-sex",
        "release",
        390,
        860,
        310,
        110,
        &["sex-pdx"],
    );
    add_bin(
        &mut g,
        "patchwork",
        "x86_64-sex",
        "release",
        460,
        1040,
        340,
        120,
        &["sex-hotswap", "sex-pdx"],
    );

    // --- Layer 4: Flagship & standard SexOS apps (24 binaries -> 80 total) ---
    add_bin(
        &mut g,
        "polyamour",
        "x86_64-sex-app",
        "lean-fast",
        2450,
        9250,
        2400,
        520,
        &["polyamour-sdk", "sex-3d", "sex-egui"],
    );
    add_bin(
        &mut g,
        "splicy-studio",
        "x86_64-sex-app",
        "lean-fast",
        2800,
        10600,
        2800,
        600,
        &["sex-splice", "sex-3d", "sex-egui"],
    );
    add_bin(
        &mut g,
        "splicy",
        "x86_64-sex-app",
        "lean-fast",
        1650,
        5450,
        1600,
        380,
        &["sex-splice", "weft"],
    );
    add_bin(
        &mut g,
        "gestalt",
        "x86_64-sex-app",
        "lean",
        2550,
        9650,
        2600,
        540,
        &["sex-gl", "sex-office", "sex-app"],
    );
    add_bin(
        &mut g,
        "assuit",
        "x86_64-sex-app",
        "lean",
        2150,
        8150,
        2100,
        460,
        &["sex-office", "weft"],
    );
    add_bin(
        &mut g,
        "spreadeagle",
        "x86_64-sex-app",
        "lean",
        2050,
        7650,
        1950,
        440,
        &["sex-office", "weft"],
    );
    add_bin(
        &mut g,
        "web",
        "x86_64-sex-app",
        "lean-fast",
        2200,
        8400,
        2300,
        480,
        &["sex-web", "sex-tls"],
    );
    add_bin(
        &mut g,
        "cabaret",
        "x86_64-sex-app",
        "lean-fast",
        1480,
        4920,
        1350,
        320,
        &["cabaret-core", "sex-splice"],
    );
    add_bin(
        &mut g,
        "burlesque",
        "x86_64-sex-app",
        "lean",
        1320,
        4180,
        1180,
        290,
        &["burlesque-core", "sex-app"],
    );
    add_bin(
        &mut g,
        "filigree",
        "x86_64-sex-app",
        "release",
        780,
        2120,
        620,
        180,
        &["filigree-core", "weft"],
    );
    add_bin(
        &mut g,
        "tailor",
        "x86_64-sex-app",
        "release",
        1420,
        4680,
        1250,
        300,
        &["tailor-core", "weft"],
    );
    add_bin(
        &mut g,
        "tether",
        "x86_64-sex-app",
        "release",
        840,
        2360,
        680,
        190,
        &["tether-proto", "sex-app"],
    );
    add_bin(
        &mut g,
        "moan-studio",
        "x86_64-sex-app",
        "lean-fast",
        1620,
        5580,
        1450,
        340,
        &["sex-app", "sex-egui"],
    );
    add_bin(
        &mut g,
        "brootlite",
        "x86_64-sex-app",
        "release",
        1140,
        3560,
        920,
        240,
        &["sex-app", "sex-tls", "sex-web"],
    );
    add_bin(
        &mut g,
        "drag",
        "x86_64-sex-app",
        "release",
        920,
        2780,
        740,
        210,
        &["drag-vmm", "sex-app"],
    );
    add_bin(
        &mut g,
        "spindle",
        "x86_64-sex",
        "release",
        1280,
        3920,
        1050,
        260,
        &["spindle-shell", "sex-shape"],
    );
    add_bin(
        &mut g,
        "term",
        "x86_64-sex-app",
        "release",
        680,
        1820,
        520,
        160,
        &["sex-app", "sex-font"],
    );
    add_bin(
        &mut g,
        "files-app",
        "x86_64-sex-app",
        "release",
        740,
        2060,
        580,
        170,
        &["weft", "sexfs"],
    );
    add_bin(
        &mut g,
        "settings",
        "x86_64-sex-app",
        "release",
        620,
        1680,
        490,
        150,
        &["weft", "sex-theme"],
    );
    add_bin(
        &mut g,
        "talk",
        "x86_64-sex-app",
        "release",
        640,
        1760,
        510,
        150,
        &["sex-mail", "weft"],
    );
    add_bin(
        &mut g,
        "voice",
        "x86_64-sex-app",
        "release",
        590,
        1510,
        460,
        140,
        &["sex-voice", "weft"],
    );
    add_bin(
        &mut g,
        "jot",
        "x86_64-sex-app",
        "release",
        480,
        1120,
        360,
        120,
        &["weft"],
    );
    add_bin(
        &mut g,
        "fortune",
        "x86_64-sex-std",
        "release",
        240,
        560,
        220,
        90,
        &["sex-pdx"],
    );
    add_bin(
        &mut g,
        "hello",
        "x86_64-sex-std",
        "release",
        180,
        380,
        190,
        80,
        &["sex-abi"],
    );

    debug_assert_eq!(g.len(), 80);
    g
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_dependency_cycle_and_missing_dep() {
        let mut g = BuildGraph::new();
        g.add_crate(CrateNode::library("a", "x86_64-sex", "release", 100, 200, &["b"]))
            .unwrap();
        g.add_crate(CrateNode::library("b", "x86_64-sex", "release", 100, 200, &["c"]))
            .unwrap();
        g.add_crate(CrateNode::library("c", "x86_64-sex", "release", 100, 200, &["a"]))
            .unwrap();

        let err = g.validate().unwrap_err();
        match err {
            DagError::CycleDetected(cycle) => {
                assert!(cycle.len() >= 4);
                assert_eq!(cycle.first(), cycle.last());
            }
            other => panic!("expected CycleDetected, got {other:?}"),
        }

        let mut g2 = BuildGraph::new();
        g2.add_crate(CrateNode::library(
            "orphan",
            "x86_64-sex",
            "release",
            100,
            200,
            &["ghost"],
        ))
        .unwrap();
        assert!(matches!(
            g2.validate(),
            Err(DagError::MissingDependency { .. })
        ));
    }

    #[test]
    fn rmeta_pipelining_unblocks_downstream_metadata_before_upstream_codegen() {
        let mut g = BuildGraph::new();
        g.add_crate(CrateNode::library(
            "base",
            "x86_64-sex",
            "release",
            100,
            1000,
            &[],
        ))
        .unwrap();
        g.add_crate(CrateNode::library(
            "mid",
            "x86_64-sex",
            "release",
            100,
            1000,
            &["base"],
        ))
        .unwrap();
        g.add_crate(CrateNode::binary(
            "app",
            "x86_64-sex-app",
            "release",
            100,
            1000,
            200,
            50,
            &["mid"],
        ))
        .unwrap();

        let pipe_cfg = SchedulerConfig {
            p_cores: 4,
            e_cores: 2,
            rmeta_pipelining: true,
            policy: SchedulePolicy::CriticalPath,
            ..Default::default()
        };
        let nopipe_cfg = SchedulerConfig {
            rmeta_pipelining: false,
            ..pipe_cfg.clone()
        };

        let pipe_plan = g.schedule(&pipe_cfg).unwrap();
        let nopipe_plan = g.schedule(&nopipe_cfg).unwrap();

        // With pipelining: mid:metadata starts at t=100 (right after base:metadata),
        // while base:codegen is still running until t=1100!
        let mid_meta = pipe_plan
            .tasks
            .iter()
            .find(|t| t.crate_name == "mid" && t.stage == CompileStage::Metadata)
            .unwrap();
        assert_eq!(mid_meta.start_ms, 100);

        let app_meta = pipe_plan
            .tasks
            .iter()
            .find(|t| t.crate_name == "app" && t.stage == CompileStage::Metadata)
            .unwrap();
        assert_eq!(app_meta.start_ms, 200);

        // Pipelining dramatically cuts makespan compared to serial non-pipelined chain.
        assert!(
            pipe_plan.makespan_ms < nopipe_plan.makespan_ms / 2,
            "pipelined={}ms should be < half of non-pipelined={}ms",
            pipe_plan.makespan_ms,
            nopipe_plan.makespan_ms
        );
    }

    #[test]
    fn critical_path_beats_fifo_on_80_crate_sexos_graph() {
        let g = sexos_80_crate_graph();
        assert_eq!(g.len(), 80);
        g.validate().unwrap();

        let cp_cfg = SchedulerConfig {
            p_cores: 6,
            e_cores: 4,
            rmeta_pipelining: true,
            policy: SchedulePolicy::CriticalPath,
            ..Default::default()
        };
        let fifo_nopipe_cfg = SchedulerConfig {
            p_cores: 6,
            e_cores: 4,
            rmeta_pipelining: false,
            policy: SchedulePolicy::Fifo,
            ..Default::default()
        };

        let cp_plan = g.schedule(&cp_cfg).unwrap();
        let fifo_plan = g.schedule(&fifo_nopipe_cfg).unwrap();

        assert!(cp_plan.makespan_ms < fifo_plan.makespan_ms);
        assert!(cp_plan.speedup_vs(&fifo_plan) > 1.25);
        assert!(cp_plan.p_core_busy_ms > 0);
        assert!(cp_plan.e_core_busy_ms > 0);
        assert!(!cp_plan.critical_path_chain.is_empty());
    }

    #[test]
    fn pack_stage_prefers_e_core_and_long_pole_prefers_p_core() {
        let mut g = BuildGraph::new();
        g.add_crate(CrateNode::binary(
            "sex-3d-app",
            "x86_64-sex-app",
            "lean-fast",
            1000,
            5000,
            1500,
            300,
            &[],
        ))
        .unwrap();

        let cfg = SchedulerConfig {
            p_cores: 2,
            e_cores: 2,
            rmeta_pipelining: true,
            policy: SchedulePolicy::CriticalPath,
            p_core_threshold_ms: 800,
            allow_core_spillover: false,
        };
        let plan = g.schedule(&cfg).unwrap();
        let cg = plan
            .tasks
            .iter()
            .find(|t| t.stage == CompileStage::Codegen)
            .unwrap();
        let pack = plan
            .tasks
            .iter()
            .find(|t| t.stage == CompileStage::Pack)
            .unwrap();
        assert_eq!(cg.core.class, CoreClass::PCore);
        assert_eq!(pack.core.class, CoreClass::ECore);
    }
}
