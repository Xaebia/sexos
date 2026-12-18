// SPDX-License-Identifier: GPL-3.0-only
//! Weighted Critical-Path DAG Scheduler with `.rmeta` pipelining and
//! `PCore`/`ECore` affinity pinning.
//!
//! Pure-Rust `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;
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

/// Directed acyclic build graph of SexOS crates and stages.
#[derive(Clone, Debug, Default)]
pub struct BuildGraph {
    nodes: Vec<CrateNode>,
    index_by_name: BTreeMap<String, usize>,
}

impl BuildGraph {
    pub fn new() -> Self {
        Self::default()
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
        self.index_by_name.get(name).map(|&idx| &self.nodes[idx])
    }

    /// Adds a crate node to the graph. Rejects duplicate crate names.
    pub fn add_crate(&mut self, node: CrateNode) -> Result<usize, DagError> {
        if self.index_by_name.contains_key(&node.name) {
            return Err(DagError::DuplicateCrate(node.name));
        }
        let idx = self.nodes.len();
        self.index_by_name.insert(node.name.clone(), idx);
        self.nodes.push(node);
        Ok(idx)
    }

    /// Adds a dependency edge (`crate_name` depends on `dep_name`).
    pub fn add_dependency(&mut self, crate_name: &str, dep_name: &str) -> Result<(), DagError> {
        let &idx = self
            .index_by_name
            .get(crate_name)
            .ok_or_else(|| DagError::MissingDependency {
                crate_name: crate_name.to_string(),
                dependency: crate_name.to_string(),
            })?;
        if !self.index_by_name.contains_key(dep_name) {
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

    /// Validates that all referenced dependencies exist and that the graph is acyclic.
    pub fn validate(&self) -> Result<(), DagError> {
        // 1. Check all dependency references exist.
        for node in &self.nodes {
            for dep in &node.deps {
                if !self.index_by_name.contains_key(dep) {
                    return Err(DagError::MissingDependency {
                        crate_name: node.name.clone(),
                        dependency: dep.clone(),
                    });
                }
            }
        }

        // 2. Three-color DFS cycle detection (0 = unvisited, 1 = visiting, 2 = visited).
        let n = self.nodes.len();
        let mut color = vec![0u8; n];
        let mut stack: Vec<usize> = Vec::new();

        for start in 0..n {
            if color[start] == 0 {
                self.dfs_cycle(start, &mut color, &mut stack)?;
            }
        }
        Ok(())
    }

    fn dfs_cycle(
        &self,
        u: usize,
        color: &mut [u8],
        stack: &mut Vec<usize>,
    ) -> Result<(), DagError> {
        color[u] = 1;
        stack.push(u);

        for dep_name in &self.nodes[u].deps {
            let v = self.index_by_name[dep_name];
            if color[v] == 1 {
                let pos = stack.iter().position(|&x| x == v).unwrap_or(0);
                let mut cycle: Vec<String> = stack[pos..]
                    .iter()
                    .map(|&idx| self.nodes[idx].name.clone())
                    .collect();
                cycle.push(self.nodes[v].name.clone());
                return Err(DagError::CycleDetected(cycle));
            } else if color[v] == 0 {
                self.dfs_cycle(v, color, stack)?;
            }
        }

        stack.pop();
        color[u] = 2;
        Ok(())
    }

    /// Computes a deterministic topological order (dependencies before dependents).
    pub fn topological_order(&self) -> Result<Vec<usize>, DagError> {
        self.validate()?;
        let n = self.nodes.len();
        let mut in_deg = vec![0usize; n];
        let mut dependents: Vec<Vec<usize>> = vec![Vec::new(); n];

        for (i, node) in self.nodes.iter().enumerate() {
            for dep in &node.deps {
                let d = self.index_by_name[dep];
                dependents[d].push(i);
                in_deg[i] += 1;
            }
        }

        let mut ready: Vec<usize> = (0..n).filter(|&i| in_deg[i] == 0).collect();
        let mut order = Vec::with_capacity(n);

        while !ready.is_empty() {
            // Deterministic lowest-index selection.
            let u = ready.remove(0);
            order.push(u);
            for &v in &dependents[u] {
                in_deg[v] -= 1;
                if in_deg[v] == 0 {
                    // Maintain sorted order for determinism.
                    let pos = ready.binary_search(&v).unwrap_or_else(|e| e);
                    ready.insert(pos, v);
                }
            }
        }

        Ok(order)
    }

    /// Schedules the build graph under the provided [`SchedulerConfig`].
    pub fn schedule(&self, config: &SchedulerConfig) -> Result<SchedulePlan, DagError> {
        self.validate()?;
        if config.p_cores == 0 && config.e_cores == 0 {
            return Err(DagError::NoCoresConfigured);
        }

        // 1. Expand each crate into concrete stage tasks.
        #[derive(Clone)]
        struct Task {
            crate_idx: usize,
            stage: CompileStage,
            duration_ms: u64,
            preds: Vec<usize>,
            succs: Vec<usize>,
        }

        let mut tasks: Vec<Task> = Vec::new();
        let mut task_map: Vec<[Option<usize>; 4]> = vec![[None; 4]; self.nodes.len()];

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
                        preds: Vec::new(),
                        succs: Vec::new(),
                    });
                    task_map[ci][si] = Some(tid);
                    has_any = true;
                }
            }
            // Ensure zero-duration placeholder stages still produce a 1ms Metadata task
            // so dependency chains remain connected.
            if !has_any {
                let tid = tasks.len();
                tasks.push(Task {
                    crate_idx: ci,
                    stage: CompileStage::Pack,
                    duration_ms: 0,
                    preds: Vec::new(),
                    succs: Vec::new(),
                });
                task_map[ci][3] = Some(tid);
            }
        }

        let add_edge = |tasks: &mut [Task], from: usize, to: usize| {
            if from != to && !tasks[from].succs.contains(&to) {
                tasks[from].succs.push(to);
                tasks[to].preds.push(from);
            }
        };

        let first_task_of = |ci: usize, tm: &[[Option<usize>; 4]]| -> Option<usize> {
            tm[ci].iter().copied().flatten().next()
        };
        let last_task_of = |ci: usize, tm: &[[Option<usize>; 4]]| -> Option<usize> {
            tm[ci].iter().rev().copied().flatten().next()
        };

        // Intra-crate stage edges: Metadata -> Codegen -> Link -> Pack.
        for ci in 0..self.nodes.len() {
            let mut prev: Option<usize> = None;
            for slot in task_map[ci] {
                if let Some(tid) = slot {
                    if let Some(p) = prev {
                        add_edge(&mut tasks, p, tid);
                    }
                    prev = Some(tid);
                }
            }
        }

        // Inter-crate dependency edges (with or without .rmeta pipelining).
        for (ci, node) in self.nodes.iter().enumerate() {
            let c_meta = task_map[ci][0].or_else(|| first_task_of(ci, &task_map));
            let c_link = task_map[ci][2];

            for dep_name in &node.deps {
                let di = self.index_by_name[dep_name];
                if config.rmeta_pipelining {
                    // Pipelined: library deps unblock downstream `Metadata` as soon as
                    // `d::Metadata` completes! Binary deps produce final staged ELFs
                    // (e.g. `consumed_inputs` or `boot_image`), so dependents wait for
                    // the binary's terminal stage.
                    let d_unblock = if self.nodes[di].is_binary {
                        last_task_of(di, &task_map)
                    } else {
                        task_map[di][0].or_else(|| last_task_of(di, &task_map))
                    };

                    if let (Some(from), Some(to)) = (d_unblock, c_meta) {
                        add_edge(&mut tasks, from, to);
                    }

                    // Linking a binary requires all direct dependencies' Codegen (or final artifact).
                    if let Some(link_tid) = c_link {
                        let d_cg = task_map[di][1].or_else(|| last_task_of(di, &task_map));
                        if let Some(from) = d_cg {
                            add_edge(&mut tasks, from, link_tid);
                        }
                    }
                } else {
                    // Non-pipelined: downstream waits for upstream's full completion.
                    if let (Some(from), Some(to)) =
                        (last_task_of(di, &task_map), first_task_of(ci, &task_map))
                    {
                        add_edge(&mut tasks, from, to);
                    }
                }
            }
        }

        // Also enforce transitive Codegen completion before binary Link when pipelining:
        // if binary B depends on lib A which depends on lib L, B::Link needs L::Codegen.
        if config.rmeta_pipelining {
            let n = self.nodes.len();
            for ci in 0..n {
                if let Some(link_tid) = task_map[ci][2] {
                    let mut visited = vec![false; n];
                    let mut q: Vec<usize> = self.nodes[ci]
                        .deps
                        .iter()
                        .map(|d| self.index_by_name[d])
                        .collect();
                    while let Some(di) = q.pop() {
                        if visited[di] {
                            continue;
                        }
                        visited[di] = true;
                        if let Some(cg_tid) = task_map[di][1] {
                            add_edge(&mut tasks, cg_tid, link_tid);
                        }
                        for sub in &self.nodes[di].deps {
                            q.push(self.index_by_name[sub]);
                        }
                    }
                }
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

        // 2. Topological order on the task DAG for b-level (critical path) & wave depth.
        let mut in_deg: Vec<usize> = tasks.iter().map(|t| t.preds.len()).collect();
        let mut topo: Vec<usize> = Vec::with_capacity(num_tasks);
        let mut wave_depth = vec![0usize; num_tasks];
        let mut queue: Vec<usize> = (0..num_tasks).filter(|&i| in_deg[i] == 0).collect();

        while !queue.is_empty() {
            let u = queue.remove(0);
            topo.push(u);
            let next_wave = wave_depth[u] + 1;
            for &v in &tasks[u].succs {
                if next_wave > wave_depth[v] {
                    wave_depth[v] = next_wave;
                }
                in_deg[v] -= 1;
                if in_deg[v] == 0 {
                    let pos = queue.binary_search(&v).unwrap_or_else(|e| e);
                    queue.insert(pos, v);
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

        // 3. Event-driven heterogeneous core simulation.
        let mut p_free_at = vec![0u64; config.p_cores];
        let mut e_free_at = vec![0u64; config.e_cores];
        let mut p_core_busy_ms = 0u64;
        let mut e_core_busy_ms = 0u64;

        let mut remaining_preds: Vec<usize> = tasks.iter().map(|t| t.preds.len()).collect();
        let mut earliest_ready = vec![0u64; num_tasks];
        let mut scheduled = vec![false; num_tasks];
        let mut ready_pool: Vec<usize> = (0..num_tasks)
            .filter(|&i| remaining_preds[i] == 0)
            .collect();

        // Track running tasks as (finish_ms, task_id).
        let mut running: Vec<(u64, usize)> = Vec::new();
        let mut scheduled_tasks: Vec<ScheduledTask> = Vec::with_capacity(num_tasks);
        let mut now_ms = 0u64;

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

        while scheduled_tasks.len() < num_tasks {
            // Complete all tasks finishing at or before `now_ms`.
            let mut completed_any = true;
            while completed_any {
                completed_any = false;
                let mut i = 0;
                while i < running.len() {
                    if running[i].0 <= now_ms {
                        let (fin, tid) = running.swap_remove(i);
                        completed_any = true;
                        for &succ in &tasks[tid].succs {
                            if fin > earliest_ready[succ] {
                                earliest_ready[succ] = fin;
                            }
                            remaining_preds[succ] -= 1;
                            if remaining_preds[succ] == 0 && !scheduled[succ] {
                                ready_pool.push(succ);
                            }
                        }
                    } else {
                        i += 1;
                    }
                }
            }

            // Sort ready pool according to scheduling policy.
            match config.policy {
                SchedulePolicy::CriticalPath => {
                    ready_pool.sort_by(|&a, &b| {
                        b_level[b]
                            .cmp(&b_level[a])
                            .then_with(|| tasks[b].duration_ms.cmp(&tasks[a].duration_ms))
                            .then_with(|| a.cmp(&b))
                    });
                }
                SchedulePolicy::Fifo => {
                    ready_pool.sort_by(|&a, &b| {
                        earliest_ready[a]
                            .cmp(&earliest_ready[b])
                            .then_with(|| a.cmp(&b))
                    });
                }
            }

            // Dispatch ready tasks onto idle cores.
            let mut dispatched = false;
            let mut idx = 0;
            while idx < ready_pool.len() {
                let tid = ready_pool[idx];
                if earliest_ready[tid] > now_ms {
                    idx += 1;
                    continue;
                }

                let pref = preferred_class_of(tid);
                let idle_p = p_free_at.iter().position(|&t| t <= now_ms);
                let idle_e = e_free_at.iter().position(|&t| t <= now_ms);

                let chosen_slot = match pref {
                    CoreClass::PCore => {
                        if let Some(p) = idle_p {
                            Some(CoreSlot {
                                class: CoreClass::PCore,
                                index: p,
                            })
                        } else if config.allow_core_spillover {
                            idle_e.map(|e| CoreSlot {
                                class: CoreClass::ECore,
                                index: e,
                            })
                        } else {
                            None
                        }
                    }
                    CoreClass::ECore => {
                        if let Some(e) = idle_e {
                            Some(CoreSlot {
                                class: CoreClass::ECore,
                                index: e,
                            })
                        } else if config.allow_core_spillover {
                            idle_p.map(|p| CoreSlot {
                                class: CoreClass::PCore,
                                index: p,
                            })
                        } else {
                            None
                        }
                    }
                };

                if let Some(slot) = chosen_slot {
                    ready_pool.remove(idx);
                    scheduled[tid] = true;
                    let dur = tasks[tid].duration_ms;
                    let end = now_ms.saturating_add(dur);

                    match slot.class {
                        CoreClass::PCore => {
                            p_free_at[slot.index] = end;
                            p_core_busy_ms = p_core_busy_ms.saturating_add(dur);
                        }
                        CoreClass::ECore => {
                            e_free_at[slot.index] = end;
                            e_core_busy_ms = e_core_busy_ms.saturating_add(dur);
                        }
                    }

                    running.push((end, tid));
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
                } else {
                    idx += 1;
                }
            }

            if !dispatched && scheduled_tasks.len() < num_tasks {
                // Advance clock to the earliest running task completion.
                if let Some(next_time) = running.iter().map(|&(fin, _)| fin).min() {
                    now_ms = next_time.max(now_ms);
                } else {
                    // Fallback: advance to earliest ready task.
                    if let Some(next_ready) =
                        ready_pool.iter().map(|&tid| earliest_ready[tid]).min()
                    {
                        now_ms = next_ready;
                    } else {
                        break;
                    }
                }
            }
        }

        let makespan_ms = scheduled_tasks.iter().map(|t| t.end_ms).max().unwrap_or(0);
        let total_cpu_ms = scheduled_tasks
            .iter()
            .fold(0u64, |acc, t| acc.saturating_add(t.duration_ms));

        // 4. Aggregate wave summaries.
        let max_wave = scheduled_tasks.iter().map(|t| t.wave).max().unwrap_or(0);
        let mut waves = Vec::with_capacity(max_wave + 1);
        for w in 0..=max_wave {
            let mut wt: Vec<&ScheduledTask> =
                scheduled_tasks.iter().filter(|t| t.wave == w).collect();
            if wt.is_empty() {
                continue;
            }
            wt.sort_by(|a, b| {
                b.critical_path_weight_ms
                    .cmp(&a.critical_path_weight_ms)
                    .then_with(|| b.duration_ms.cmp(&a.duration_ms))
            });
            let start_ms = wt.iter().map(|t| t.start_ms).min().unwrap_or(0);
            let end_ms = wt.iter().map(|t| t.end_ms).max().unwrap_or(0);
            let wave_cpu = wt
                .iter()
                .fold(0u64, |acc, t| acc.saturating_add(t.duration_ms));
            let top_crates = wt
                .iter()
                .take(4)
                .map(|t| format!("{}:{}", t.crate_name, t.stage))
                .collect();
            waves.push(WaveSummary {
                wave_index: w,
                task_count: wt.len(),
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
