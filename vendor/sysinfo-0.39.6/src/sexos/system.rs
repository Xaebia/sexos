// Take a look at the license at the top of the repository in the LICENSE file.
// SexOS: numbers from syscall 87 (`sex_pdx::system_stats` and `mesh_stats`), the ones
// the system monitor shows. A process is a program run (a domain with a name); its CPU
// share is cycles over TSC between two refreshes, its memory the pages it holds.

use crate::{
    Cpu, CpuRefreshKind, LoadAvg, MemoryRefreshKind, Pid, Process, ProcessRefreshKind,
    ProcessesToUpdate,
};

use super::cpu::CpuInner;
use super::process::ProcessInner;

use sex_std::sex_pdx::{mesh_stats as mesh, system_stats as stats};
use std::collections::HashMap;
use std::ffi::OsString;
use std::time::Duration;

declare_signals! {
    (),
    Signal::Kill => (),
    Signal::Term => (),
    _ => None,
}

#[doc = include_str!("../../md_doc/supported_signals.md")]
pub const SUPPORTED_SIGNALS: &[crate::Signal] = supported_signals();
#[doc = include_str!("../../md_doc/minimum_cpu_update_interval.md")]
pub const MINIMUM_CPU_UPDATE_INTERVAL: Duration = Duration::from_millis(100);

const PAGE: u64 = 4096;

/// Seconds since boot (the kernel's millisecond tick).
pub(crate) fn uptime_secs() -> u64 {
    sex_std::sex_pdx::get_ticks() / 1000
}

pub(crate) struct SystemInner {
    process_list: HashMap<Pid, Process>,
    cpus: Vec<Cpu>,
    global_usage: f32,
    /// TSC and idle cycles of all cores at the last CPU refresh.
    cpu_tsc: u64,
    cpu_idle: u64,
    /// TSC and tick at the last process refresh (cycles per millisecond from them).
    proc_tsc: u64,
    proc_ms: u64,
    tsc_per_ms: u64,
    total_memory: u64,
    used_memory: u64,
    free_memory: u64,
}

impl SystemInner {
    pub(crate) fn new() -> Self {
        Self {
            process_list: Default::default(),
            cpus: Vec::new(),
            global_usage: 0.,
            cpu_tsc: 0,
            cpu_idle: 0,
            proc_tsc: 0,
            proc_ms: 0,
            tsc_per_ms: 0,
            total_memory: 0,
            used_memory: 0,
            free_memory: 0,
        }
    }

    pub(crate) fn refresh_memory_specifics(&mut self, _refresh_kind: MemoryRefreshKind) {
        let free = stats::overview().map_or(0, |o| o.free_pages * PAGE);
        match mesh::memory() {
            Some(m) => {
                self.total_memory = m.limit_pages * PAGE;
                self.used_memory = m.lent_pages * PAGE;
                self.free_memory = self.total_memory.saturating_sub(self.used_memory);
            }
            None => {
                self.free_memory = free;
                self.total_memory = free + self.used_memory;
            }
        }
    }

    pub(crate) fn cgroup_limits(&self) -> Option<crate::CGroupLimits> {
        None
    }

    pub(crate) fn refresh_cpu_specifics(&mut self, _refresh_kind: CpuRefreshKind) {
        let Some(o) = stats::overview() else { return };
        let cores = o.cores.max(1) as usize;
        if self.cpus.len() != cores {
            self.refresh_cpu_list(CpuRefreshKind::nothing());
        }
        let span = o.tsc.saturating_sub(self.cpu_tsc);
        if self.cpu_tsc != 0 && span > 0 {
            let idle = o.idle_cycles.saturating_sub(self.cpu_idle) as f64 / (span as f64 * cores as f64);
            self.global_usage = ((1.0 - idle.min(1.0)) * 100.0) as f32;
        }
        for (i, cpu) in self.cpus.iter_mut().enumerate() {
            match mesh::core(i as u32) {
                Some(c) => {
                    if self.cpu_tsc != 0 && span > 0 {
                        let idle = c.idle_cycles.saturating_sub(cpu.inner.idle) as f64 / span as f64;
                        cpu.inner.usage = ((1.0 - idle.min(1.0)) * 100.0) as f32;
                    }
                    cpu.inner.idle = c.idle_cycles;
                }
                // An older kernel answers no per-core idle time: every core shows the average.
                None => cpu.inner.usage = self.global_usage,
            }
        }
        self.cpu_tsc = o.tsc;
        self.cpu_idle = o.idle_cycles;
    }

    pub(crate) fn refresh_cpu_list(&mut self, _refresh_kind: CpuRefreshKind) {
        let cores = stats::overview().map_or(1, |o| o.cores.max(1));
        self.cpus = (0..cores)
            .map(|i| Cpu { inner: CpuInner { name: format!("cpu{i}"), usage: 0., idle: 0 } })
            .collect();
        self.cpu_tsc = 0;
    }

    pub(crate) fn refresh_processes_specifics(
        &mut self,
        processes_to_update: ProcessesToUpdate<'_>,
        _refresh_kind: ProcessRefreshKind,
    ) -> usize {
        let Some(o) = stats::overview() else { return 0 };
        let now_ms = sex_std::sex_pdx::get_ticks();
        if self.proc_ms != 0 && now_ms > self.proc_ms {
            let per_ms = o.tsc.saturating_sub(self.proc_tsc) / (now_ms - self.proc_ms);
            if per_ms > 0 {
                self.tsc_per_ms = per_ms;
            }
        }
        let (tsc_before, had) = (self.proc_tsc, self.proc_tsc != 0);
        let wanted = |pid: Pid| match processes_to_update {
            ProcessesToUpdate::All => true,
            ProcessesToUpdate::Some(pids) => pids.contains(&pid),
        };
        let mut count = 0;
        let mut after = 0;
        while let Some(pd) = stats::next(after) {
            after = pd;
            let pid = Pid(pd as usize);
            if !wanted(pid) {
                continue;
            }
            let Some(d) = stats::domain(pd) else { continue };
            let raw = stats::name(pd);
            let len = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
            let name: OsString = if len == 0 {
                format!("domain {pd}").into()
            } else {
                String::from_utf8_lossy(&raw[..len]).into_owned().into()
            };
            let memory = if d.pages == stats::UNKNOWN { 0 } else { d.pages * PAGE };
            let cpu_ms = if self.tsc_per_ms > 0 { d.cycles / self.tsc_per_ms } else { 0 };
            let entry = self.process_list.entry(pid);
            let p = entry.or_insert_with(|| Process {
                inner: ProcessInner {
                    pid,
                    parent: None,
                    name: OsString::new(),
                    cmd: Vec::new(),
                    memory: 0,
                    cpu_usage: 0.,
                    cycles: d.cycles,
                    task: d.task,
                    cpu_ms: 0,
                    start_time: uptime_secs(),
                    updated: false,
                    exists: true,
                },
            });
            let i = &mut p.inner;
            // A new run in the same domain starts over.
            if i.task != d.task {
                i.cycles = d.cycles;
                i.task = d.task;
                i.start_time = uptime_secs();
            }
            i.cpu_usage = if had {
                stats::tenths_of_core(i.cycles, d.cycles, tsc_before, o.tsc) as f32 / 10.0
            } else {
                0.
            };
            i.cycles = d.cycles;
            i.cmd = vec![name.clone()];
            i.name = name;
            i.memory = memory;
            i.cpu_ms = cpu_ms;
            i.updated = true;
            i.exists = true;
            count += 1;
        }
        self.proc_tsc = o.tsc;
        self.proc_ms = now_ms;
        count
    }

    // COMMON PART

    pub(crate) fn processes(&self) -> &HashMap<Pid, Process> {
        &self.process_list
    }

    pub(crate) fn processes_mut(&mut self) -> &mut HashMap<Pid, Process> {
        &mut self.process_list
    }

    pub(crate) fn process(&self, pid: Pid) -> Option<&Process> {
        self.process_list.get(&pid)
    }

    pub(crate) fn global_cpu_usage(&self) -> f32 {
        self.global_usage
    }

    pub(crate) fn cpus(&self) -> &[Cpu] {
        &self.cpus
    }

    pub(crate) fn total_memory(&self) -> u64 {
        self.total_memory
    }

    pub(crate) fn free_memory(&self) -> u64 {
        self.free_memory
    }

    pub(crate) fn available_memory(&self) -> u64 {
        self.free_memory
    }

    pub(crate) fn used_memory(&self) -> u64 {
        self.used_memory
    }

    pub(crate) fn total_swap(&self) -> u64 {
        0
    }

    pub(crate) fn free_swap(&self) -> u64 {
        0
    }

    pub(crate) fn used_swap(&self) -> u64 {
        0
    }

    pub(crate) fn uptime() -> u64 {
        uptime_secs()
    }

    pub(crate) fn boot_time() -> u64 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs().saturating_sub(uptime_secs()))
    }

    pub(crate) fn load_average() -> LoadAvg {
        LoadAvg { one: 0., five: 0., fifteen: 0. }
    }

    pub(crate) fn name() -> Option<String> {
        Some("SexOS".to_owned())
    }

    pub(crate) fn long_os_version() -> Option<String> {
        Some("SexOS".to_owned())
    }

    pub(crate) fn kernel_version() -> Option<String> {
        None
    }

    pub(crate) fn os_version() -> Option<String> {
        None
    }

    pub(crate) fn distribution_id() -> String {
        "sexos".to_owned()
    }

    pub(crate) fn distribution_id_like() -> Vec<String> {
        Vec::new()
    }

    pub(crate) fn kernel_name() -> Option<&'static str> {
        Some("SexOS")
    }

    pub(crate) fn host_name() -> Option<String> {
        std::env::var("HOSTNAME").ok()
    }

    pub(crate) fn cpu_arch() -> Option<String> {
        Some(std::env::consts::ARCH.to_owned())
    }

    pub(crate) fn physical_core_count() -> Option<usize> {
        stats::overview().map(|o| o.cores as usize)
    }

    pub(crate) fn open_files_limit() -> Option<usize> {
        None
    }
}
