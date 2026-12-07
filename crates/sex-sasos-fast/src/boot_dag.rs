//! Topological parallel boot DAG planner for SexOS.
//!
//! Splits boot services into two phases:
//! - [`BootPhase::CriticalPathToPixels`]: minimal dependency graph required to
//!   reach the first interactive desktop frame (e.g., `sexdrive -> sexfiles ->
//!   sexdisplay -> silk-shell + sexinput`), parallelized across `N` CPU cores.
//! - [`BootPhase::DeferredPostDesktop`]: background services (`wifi`,
//!   `bluetooth`, `audio`, `patchwork`) launched [`DEFERRED_POST_DESKTOP_DELAY_MS`]
//!   (200 ms) after the first desktop frame is presented.

/// Delay after the first desktop frame before launching deferred services.
pub const DEFERRED_POST_DESKTOP_DELAY_MS: u32 = 200;

/// Maximum number of services supported in a boot DAG.
pub const MAX_BOOT_SERVICES: usize = 64;

/// Maximum direct dependencies per service.
pub const MAX_DEPS_PER_SERVICE: usize = 8;

/// Maximum CPU cores modeled by the scheduler.
pub const MAX_CORES: usize = 64;

/// Boot phase classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BootPhase {
    /// Must finish before the first desktop frame is presented.
    CriticalPathToPixels,
    /// Deferred until `DEFERRED_POST_DESKTOP_DELAY_MS` after the first desktop frame.
    DeferredPostDesktop,
}

/// Errors returned while constructing or planning a boot DAG.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BootDagError {
    /// Service table capacity exceeded.
    TooManyServices,
    /// Service declared more than `MAX_DEPS_PER_SERVICE` dependencies.
    TooManyDependencies,
    /// A service with the same ID was already added.
    DuplicateServiceId,
    /// A dependency references an unknown service ID.
    UnknownDependency,
    /// A `CriticalPathToPixels` service cannot depend on a `DeferredPostDesktop` service.
    CriticalDependsOnDeferred,
    /// Dependency graph contains a cycle.
    CycleDetected,
    /// `num_cores` must be in `1..=MAX_CORES`.
    InvalidCoreCount,
}

/// Input specification for a boot service node.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BootService {
    pub id: u16,
    pub name: &'static str,
    pub duration_ms: u32,
    pub phase: BootPhase,
    pub deps: [u16; MAX_DEPS_PER_SERVICE],
    pub dep_count: usize,
}

impl BootService {
    const EMPTY: Self = Self {
        id: 0,
        name: "",
        duration_ms: 0,
        phase: BootPhase::CriticalPathToPixels,
        deps: [0; MAX_DEPS_PER_SERVICE],
        dep_count: 0,
    };

    /// Returns the slice of dependency service IDs.
    pub fn dep_slice(&self) -> &[u16] {
        &self.deps[..self.dep_count]
    }
}

/// Scheduled execution slot for a single service.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScheduledService {
    pub id: u16,
    pub name: &'static str,
    pub phase: BootPhase,
    pub wave: u16,
    pub core: u16,
    pub start_ms: u32,
    pub finish_ms: u32,
}

impl ScheduledService {
    const EMPTY: Self = Self {
        id: 0,
        name: "",
        phase: BootPhase::CriticalPathToPixels,
        wave: 0,
        core: 0,
        start_ms: 0,
        finish_ms: 0,
    };
}

/// Complete parallel boot schedule and timing summary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BootSchedule {
    entries: [ScheduledService; MAX_BOOT_SERVICES],
    count: usize,
    pub num_cores: usize,
    /// Total time if every service ran sequentially on 1 core.
    pub sequential_boot_ms: u32,
    /// Sum of `CriticalPathToPixels` durations on 1 core.
    pub critical_sequential_ms: u32,
    /// Infinite-core critical path length of `CriticalPathToPixels`.
    pub theoretical_critical_path_ms: u32,
    /// Wall-clock ms to first desktop frame on `num_cores`.
    pub first_desktop_frame_ms: u32,
    /// Wall-clock ms when `DeferredPostDesktop` services begin launching.
    pub deferred_launch_ms: u32,
    /// Wall-clock ms when all services (including deferred) complete.
    pub total_boot_complete_ms: u32,
    /// Fixed-point speedup `sequential_boot_ms * 100 / first_desktop_frame_ms` (e.g. `412` = 4.12x).
    pub speedup_x100: u32,
}

impl BootSchedule {
    /// Returns all scheduled services.
    pub fn services(&self) -> &[ScheduledService] {
        &self.entries[..self.count]
    }

    /// Looks up a scheduled service by ID.
    pub fn find(&self, id: u16) -> Option<ScheduledService> {
        let mut i = 0;
        while i < self.count {
            if self.entries[i].id == id {
                return Some(self.entries[i]);
            }
            i += 1;
        }
        None
    }
}

/// Topological parallel boot DAG planner.
pub struct ParallelBootDagPlanner {
    services: [BootService; MAX_BOOT_SERVICES],
    count: usize,
}

impl Default for ParallelBootDagPlanner {
    fn default() -> Self {
        Self::new()
    }
}

impl ParallelBootDagPlanner {
    /// Creates an empty boot DAG planner.
    pub const fn new() -> Self {
        Self {
            services: [BootService::EMPTY; MAX_BOOT_SERVICES],
            count: 0,
        }
    }

    /// Adds a service node to the boot DAG.
    pub fn add_service(
        &mut self,
        id: u16,
        name: &'static str,
        duration_ms: u32,
        phase: BootPhase,
        deps: &[u16],
    ) -> Result<(), BootDagError> {
        if self.count >= MAX_BOOT_SERVICES {
            return Err(BootDagError::TooManyServices);
        }
        if deps.len() > MAX_DEPS_PER_SERVICE {
            return Err(BootDagError::TooManyDependencies);
        }

        let mut i = 0;
        while i < self.count {
            if self.services[i].id == id {
                return Err(BootDagError::DuplicateServiceId);
            }
            i += 1;
        }

        let mut dep_arr = [0u16; MAX_DEPS_PER_SERVICE];
        let mut d = 0;
        while d < deps.len() {
            if deps[d] == id {
                return Err(BootDagError::CycleDetected);
            }
            dep_arr[d] = deps[d];
            d += 1;
        }

        self.services[self.count] = BootService {
            id,
            name,
            duration_ms,
            phase,
            deps: dep_arr,
            dep_count: deps.len(),
        };
        self.count += 1;
        Ok(())
    }

    /// Returns the default SexOS desktop boot profile:
    /// - Sequential boot time: `5,200 ms`
    /// - `CriticalPathToPixels`: `acpi_bus`, `pcie_enum`, `sexdrive -> sexfiles
    ///   -> sexdisplay -> silk-shell + sexinput`, `sexgpu-init`, `font-cache`
    ///   (`2,100 ms` work, `1,260 ms` critical path `< 1,500 ms` on 4+ cores)
    /// - `DeferredPostDesktop`: `wifi`, `bluetooth`, `audio`, `patchwork`
    ///   (`3,100 ms` work, launched `200 ms` after first desktop frame).
    pub fn sexos_default_profile() -> Self {
        let mut planner = Self::new();
        // CriticalPathToPixels (total = 2,100 ms; critical chain = 1,260 ms)
        let _ = planner.add_service(1, "acpi-bus", 120, BootPhase::CriticalPathToPixels, &[]);
        let _ = planner.add_service(2, "pcie-enum", 150, BootPhase::CriticalPathToPixels, &[]);
        let _ = planner.add_service(3, "sexdrive", 320, BootPhase::CriticalPathToPixels, &[2]);
        let _ = planner.add_service(4, "sexgpu-init", 380, BootPhase::CriticalPathToPixels, &[2]);
        let _ = planner.add_service(5, "sexfiles", 240, BootPhase::CriticalPathToPixels, &[3]);
        let _ = planner.add_service(6, "font-cache", 180, BootPhase::CriticalPathToPixels, &[5]);
        let _ = planner.add_service(
            7,
            "sexdisplay",
            260,
            BootPhase::CriticalPathToPixels,
            &[5, 4],
        );
        let _ = planner.add_service(8, "sexinput", 160, BootPhase::CriticalPathToPixels, &[1, 7]);
        let _ = planner.add_service(
            9,
            "silk-shell",
            290,
            BootPhase::CriticalPathToPixels,
            &[7, 6],
        );

        // DeferredPostDesktop (total = 3,100 ms; launched 200 ms after first frame)
        let _ = planner.add_service(10, "wifi", 850, BootPhase::DeferredPostDesktop, &[2]);
        let _ = planner.add_service(11, "bluetooth", 650, BootPhase::DeferredPostDesktop, &[1]);
        let _ = planner.add_service(12, "audio", 700, BootPhase::DeferredPostDesktop, &[2]);
        let _ = planner.add_service(13, "patchwork", 900, BootPhase::DeferredPostDesktop, &[5]);

        planner
    }

    /// Validates the DAG (checking unknown deps, phase inversions, and cycles)
    /// and produces a multi-core parallel boot schedule.
    pub fn plan(&self, num_cores: usize) -> Result<BootSchedule, BootDagError> {
        if num_cores == 0 || num_cores > MAX_CORES {
            return Err(BootDagError::InvalidCoreCount);
        }

        let n = self.count;
        // Resolve dependency indices and validate phase rules.
        let mut dep_indices = [[0usize; MAX_DEPS_PER_SERVICE]; MAX_BOOT_SERVICES];
        let mut in_degree = [0usize; MAX_BOOT_SERVICES];

        let mut i = 0;
        while i < n {
            let svc = &self.services[i];
            let mut d = 0;
            while d < svc.dep_count {
                let dep_id = svc.deps[d];
                let dep_idx = self
                    .find_index(dep_id)
                    .ok_or(BootDagError::UnknownDependency)?;
                if svc.phase == BootPhase::CriticalPathToPixels
                    && self.services[dep_idx].phase == BootPhase::DeferredPostDesktop
                {
                    return Err(BootDagError::CriticalDependsOnDeferred);
                }
                dep_indices[i][d] = dep_idx;
                d += 1;
            }
            in_degree[i] = svc.dep_count;
            i += 1;
        }

        // Kahn's topological sort for cycle detection + wave computation.
        let mut topo_order = [0usize; MAX_BOOT_SERVICES];
        let mut topo_len = 0usize;
        let mut wave = [0u16; MAX_BOOT_SERVICES];
        let mut visited = [false; MAX_BOOT_SERVICES];

        while topo_len < n {
            let mut progressed = false;
            let mut idx = 0;
            while idx < n {
                if !visited[idx] && in_degree[idx] == 0 {
                    visited[idx] = true;
                    topo_order[topo_len] = idx;
                    topo_len += 1;
                    progressed = true;

                    // Compute topological wave = 1 + max(dep wave), or 0 if root.
                    let mut w: u16 = 0;
                    let mut d = 0;
                    while d < self.services[idx].dep_count {
                        let dep_idx = dep_indices[idx][d];
                        let candidate = wave[dep_idx] + 1;
                        if candidate > w {
                            w = candidate;
                        }
                        d += 1;
                    }
                    wave[idx] = w;

                    // Decrement in-degree of dependents.
                    let mut j = 0;
                    while j < n {
                        if !visited[j] {
                            let mut dj = 0;
                            while dj < self.services[j].dep_count {
                                if dep_indices[j][dj] == idx {
                                    in_degree[j] -= 1;
                                }
                                dj += 1;
                            }
                        }
                        j += 1;
                    }
                }
                idx += 1;
            }
            if !progressed {
                return Err(BootDagError::CycleDetected);
            }
        }

        // Compute bottom-level critical-path priority (longest path to exit)
        // in reverse topological order, plus sequential/critical totals.
        let mut bottom_level = [0u32; MAX_BOOT_SERVICES];
        let mut sequential_boot_ms: u32 = 0;
        let mut critical_sequential_ms: u32 = 0;

        let mut rev = n;
        while rev > 0 {
            rev -= 1;
            let idx = topo_order[rev];
            let dur = self.services[idx].duration_ms;
            sequential_boot_ms = sequential_boot_ms.saturating_add(dur);
            if self.services[idx].phase == BootPhase::CriticalPathToPixels {
                critical_sequential_ms = critical_sequential_ms.saturating_add(dur);
            }

            let mut max_child_bl: u32 = 0;
            let mut j = 0;
            while j < n {
                if self.services[j].phase == self.services[idx].phase {
                    let mut dj = 0;
                    while dj < self.services[j].dep_count {
                        if dep_indices[j][dj] == idx && bottom_level[j] > max_child_bl {
                            max_child_bl = bottom_level[j];
                        }
                        dj += 1;
                    }
                }
                j += 1;
            }
            bottom_level[idx] = dur.saturating_add(max_child_bl);
        }

        // Infinite-core theoretical critical path for CriticalPathToPixels.
        let mut earliest_inf = [0u32; MAX_BOOT_SERVICES];
        let mut theoretical_critical_path_ms: u32 = 0;
        let mut t = 0;
        while t < n {
            let idx = topo_order[t];
            if self.services[idx].phase == BootPhase::CriticalPathToPixels {
                let mut est = 0u32;
                let mut d = 0;
                while d < self.services[idx].dep_count {
                    let dep_idx = dep_indices[idx][d];
                    if earliest_inf[dep_idx] > est {
                        est = earliest_inf[dep_idx];
                    }
                    d += 1;
                }
                let fin = est.saturating_add(self.services[idx].duration_ms);
                earliest_inf[idx] = fin;
                if fin > theoretical_critical_path_ms {
                    theoretical_critical_path_ms = fin;
                }
            }
            t += 1;
        }

        // List-schedule CriticalPathToPixels across `num_cores`, then
        // DeferredPostDesktop starting at `first_desktop_frame_ms + 200 ms`.
        let mut scheduled = [false; MAX_BOOT_SERVICES];
        let mut start_ms = [0u32; MAX_BOOT_SERVICES];
        let mut finish_ms = [0u32; MAX_BOOT_SERVICES];
        let mut assigned_core = [0u16; MAX_BOOT_SERVICES];
        let mut core_free_at = [0u32; MAX_CORES];

        let mut first_desktop_frame_ms: u32 = 0;
        self.schedule_phase(
            BootPhase::CriticalPathToPixels,
            0,
            num_cores,
            &dep_indices,
            &bottom_level,
            &mut scheduled,
            &mut start_ms,
            &mut finish_ms,
            &mut assigned_core,
            &mut core_free_at,
            &mut first_desktop_frame_ms,
        );

        let deferred_launch_ms =
            first_desktop_frame_ms.saturating_add(DEFERRED_POST_DESKTOP_DELAY_MS);
        let mut total_boot_complete_ms = first_desktop_frame_ms;

        self.schedule_phase(
            BootPhase::DeferredPostDesktop,
            deferred_launch_ms,
            num_cores,
            &dep_indices,
            &bottom_level,
            &mut scheduled,
            &mut start_ms,
            &mut finish_ms,
            &mut assigned_core,
            &mut core_free_at,
            &mut total_boot_complete_ms,
        );

        let mut entries = [ScheduledService::EMPTY; MAX_BOOT_SERVICES];
        let mut k = 0;
        while k < n {
            let idx = topo_order[k];
            let svc = &self.services[idx];
            entries[k] = ScheduledService {
                id: svc.id,
                name: svc.name,
                phase: svc.phase,
                wave: wave[idx],
                core: assigned_core[idx],
                start_ms: start_ms[idx],
                finish_ms: finish_ms[idx],
            };
            k += 1;
        }

        let speedup_x100 = if first_desktop_frame_ms > 0 {
            ((sequential_boot_ms as u64 * 100) / first_desktop_frame_ms as u64) as u32
        } else {
            100
        };

        Ok(BootSchedule {
            entries,
            count: n,
            num_cores,
            sequential_boot_ms,
            critical_sequential_ms,
            theoretical_critical_path_ms,
            first_desktop_frame_ms,
            deferred_launch_ms,
            total_boot_complete_ms,
            speedup_x100,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn schedule_phase(
        &self,
        phase: BootPhase,
        phase_floor_ms: u32,
        num_cores: usize,
        dep_indices: &[[usize; MAX_DEPS_PER_SERVICE]; MAX_BOOT_SERVICES],
        bottom_level: &[u32; MAX_BOOT_SERVICES],
        scheduled: &mut [bool; MAX_BOOT_SERVICES],
        start_ms: &mut [u32; MAX_BOOT_SERVICES],
        finish_ms: &mut [u32; MAX_BOOT_SERVICES],
        assigned_core: &mut [u16; MAX_BOOT_SERVICES],
        core_free_at: &mut [u32; MAX_CORES],
        max_finish_ms: &mut u32,
    ) {
        let n = self.count;
        loop {
            // Find the best ready unscheduled service in this phase:
            // prioritize earliest ready start, breaking ties by longest bottom_level.
            let mut best_idx: Option<usize> = None;
            let mut best_ready_ms: u32 = u32::MAX;
            let mut best_bl: u32 = 0;

            let mut i = 0;
            while i < n {
                if !scheduled[i] && self.services[i].phase == phase {
                    let mut all_deps_done = true;
                    let mut ready_at = phase_floor_ms;
                    let mut d = 0;
                    while d < self.services[i].dep_count {
                        let dep_idx = dep_indices[i][d];
                        if !scheduled[dep_idx] {
                            all_deps_done = false;
                            break;
                        }
                        if finish_ms[dep_idx] > ready_at {
                            ready_at = finish_ms[dep_idx];
                        }
                        d += 1;
                    }
                    if all_deps_done {
                        let better = match best_idx {
                            None => true,
                            Some(_) => {
                                ready_at < best_ready_ms
                                    || (ready_at == best_ready_ms && bottom_level[i] > best_bl)
                            }
                        };
                        if better {
                            best_idx = Some(i);
                            best_ready_ms = ready_at;
                            best_bl = bottom_level[i];
                        }
                    }
                }
                i += 1;
            }

            let idx = match best_idx {
                Some(v) => v,
                None => break,
            };

            // Pick the core that starts this service earliest.
            let mut best_core = 0usize;
            let mut best_start = if core_free_at[0] > best_ready_ms {
                core_free_at[0]
            } else {
                best_ready_ms
            };

            let mut c = 1;
            while c < num_cores {
                let candidate_start = if core_free_at[c] > best_ready_ms {
                    core_free_at[c]
                } else {
                    best_ready_ms
                };
                if candidate_start < best_start {
                    best_start = candidate_start;
                    best_core = c;
                }
                c += 1;
            }

            let fin = best_start.saturating_add(self.services[idx].duration_ms);
            scheduled[idx] = true;
            start_ms[idx] = best_start;
            finish_ms[idx] = fin;
            assigned_core[idx] = best_core as u16;
            core_free_at[best_core] = fin;

            if fin > *max_finish_ms {
                *max_finish_ms = fin;
            }
        }
    }

    fn find_index(&self, id: u16) -> Option<usize> {
        let mut i = 0;
        while i < self.count {
            if self.services[i].id == id {
                return Some(i);
            }
            i += 1;
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sexos_default_boot_dag_achieves_sub_1500ms_from_5200ms_sequential() {
        let planner = ParallelBootDagPlanner::sexos_default_profile();
        let sched = planner.plan(4).expect("valid DAG");

        assert_eq!(sched.sequential_boot_ms, 5_200);
        assert_eq!(sched.critical_sequential_ms, 2_100);
        assert_eq!(sched.theoretical_critical_path_ms, 1_260);
        assert!(
            sched.first_desktop_frame_ms < 1_500,
            "expected < 1500 ms, got {} ms",
            sched.first_desktop_frame_ms
        );
        assert_eq!(sched.first_desktop_frame_ms, 1_260);
        assert_eq!(
            sched.deferred_launch_ms,
            sched.first_desktop_frame_ms + DEFERRED_POST_DESKTOP_DELAY_MS
        );
        // 5200 / 1260 = 4.12x -> 412
        assert_eq!(sched.speedup_x100, 412);

        // Deferred services (wifi, bluetooth, audio, patchwork) must launch >= 200 ms after first frame.
        for deferred_id in [10u16, 11, 12, 13] {
            let entry = sched.find(deferred_id).expect("deferred service present");
            assert_eq!(entry.phase, BootPhase::DeferredPostDesktop);
            assert!(entry.start_ms >= sched.deferred_launch_ms);
        }
    }

    #[test]
    fn multicore_scaling_improves_first_desktop_frame_time() {
        let planner = ParallelBootDagPlanner::sexos_default_profile();
        let s1 = planner.plan(1).unwrap();
        let s2 = planner.plan(2).unwrap();
        let s4 = planner.plan(4).unwrap();

        assert_eq!(s1.first_desktop_frame_ms, s1.critical_sequential_ms);
        assert!(s2.first_desktop_frame_ms < s1.first_desktop_frame_ms);
        assert!(s4.first_desktop_frame_ms <= s2.first_desktop_frame_ms);
        assert_eq!(s4.first_desktop_frame_ms, s4.theoretical_critical_path_ms);
    }

    #[test]
    fn every_service_starts_after_all_dependencies_and_higher_wave() {
        let planner = ParallelBootDagPlanner::sexos_default_profile();
        let sched = planner.plan(4).unwrap();

        for i in 0..planner.count {
            let svc = &planner.services[i];
            let scheduled = sched.find(svc.id).unwrap();
            for &dep_id in svc.dep_slice() {
                let dep = sched.find(dep_id).unwrap();
                assert!(scheduled.start_ms >= dep.finish_ms);
                assert!(scheduled.wave > dep.wave);
            }
        }
    }

    #[test]
    fn cycle_detection_refuses_two_node_and_three_node_cycles_and_self_loop() {
        // Self-loop.
        let mut p_self = ParallelBootDagPlanner::new();
        assert_eq!(
            p_self.add_service(1, "self", 10, BootPhase::CriticalPathToPixels, &[1]),
            Err(BootDagError::CycleDetected)
        );

        // 2-node cycle: 1 <-> 2.
        let mut p2 = ParallelBootDagPlanner::new();
        p2.add_service(1, "a", 10, BootPhase::CriticalPathToPixels, &[2])
            .unwrap();
        p2.add_service(2, "b", 10, BootPhase::CriticalPathToPixels, &[1])
            .unwrap();
        assert_eq!(p2.plan(4), Err(BootDagError::CycleDetected));

        // 3-node cycle: 1 -> 2 -> 3 -> 1.
        let mut p3 = ParallelBootDagPlanner::new();
        p3.add_service(1, "a", 10, BootPhase::CriticalPathToPixels, &[3])
            .unwrap();
        p3.add_service(2, "b", 10, BootPhase::CriticalPathToPixels, &[1])
            .unwrap();
        p3.add_service(3, "c", 10, BootPhase::CriticalPathToPixels, &[2])
            .unwrap();
        assert_eq!(p3.plan(4), Err(BootDagError::CycleDetected));
    }

    #[test]
    fn critical_service_depending_on_deferred_service_is_refused() {
        let mut planner = ParallelBootDagPlanner::new();
        planner
            .add_service(1, "wifi", 500, BootPhase::DeferredPostDesktop, &[])
            .unwrap();
        planner
            .add_service(2, "silk-shell", 200, BootPhase::CriticalPathToPixels, &[1])
            .unwrap();

        assert_eq!(planner.plan(4), Err(BootDagError::CriticalDependsOnDeferred));
    }

    #[test]
    fn unknown_dependency_and_zero_cores_are_refused() {
        let mut planner = ParallelBootDagPlanner::new();
        planner
            .add_service(1, "sexfiles", 100, BootPhase::CriticalPathToPixels, &[99])
            .unwrap();

        assert_eq!(planner.plan(0), Err(BootDagError::InvalidCoreCount));
        assert_eq!(planner.plan(4), Err(BootDagError::UnknownDependency));
    }
}
