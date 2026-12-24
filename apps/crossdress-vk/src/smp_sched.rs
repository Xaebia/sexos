// SPDX-License-Identifier: GPL-3.0-only
//! Opt-in multi-vCPU (`CROSSDRESS_SMP=1`) scheduler and thread-to-vCPU placement
//! foundation for `crossdress-vk`.
//!
//! Default behavior (`CROSSDRESS_SMP` unset or `0`) keeps a single vCPU (`active = 1`),
//! preserving `#1710` behavior with zero extra hypervisor syscalls.
//!
//! When `CROSSDRESS_SMP=1` or `CROSSDRESS_VCPUS=N` (`1..=16`) is enabled:
//! - Provisions up to `N` vCPUs via `vm::vcpu_create`, gracefully capping to the
//!   hypervisor's actual limit (e.g. `MAX_VCPUS = 8` on `EXHAUSTED`) and falling back
//!   to single-vCPU cooperative mode if the VM only permits 1 vCPU.
//! - Maintains a bounded, race-free thread affinity table (`MAX_THREADS = 256`) with
//!   strict pin flags (`MainUi`, `TlsBound`, `Explicit`) so Win32 UI/message-loop and
//!   TLS-bound threads are never migrated unsafely across vCPUs.
//! - Tracks per-vCPU atomic run/park/wake states and monotonic wake epochs so no wake
//!   notification is lost and no kernel vCPU is ever entered concurrently.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::Mutex;

pub const MIN_VCPUS: usize = 1;
pub const MAX_VCPUS: usize = 16;
pub const DEFAULT_SMP_VCPUS: usize = 4;
pub const MAX_THREADS: usize = 256;

/// Parsed opt-in SMP configuration (`CROSSDRESS_SMP` / `CROSSDRESS_VCPUS` / CLI).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SmpConfig {
    pub enabled: bool,
    pub requested_vcpus: usize,
    /// Optional explicit vCPU pin for the main thread (`CROSSDRESS_SMP_MAIN_VCPU`).
    pub main_vcpu: Option<u8>,
}

impl SmpConfig {
    pub const fn single() -> Self {
        Self {
            enabled: false,
            requested_vcpus: 1,
            main_vcpu: None,
        }
    }

    pub fn from_env() -> Self {
        let smp = std::env::var("CROSSDRESS_SMP").ok();
        let vcpus = std::env::var("CROSSDRESS_VCPUS").ok();
        let main_vcpu = std::env::var("CROSSDRESS_SMP_MAIN_VCPU")
            .ok()
            .and_then(|v| v.trim().parse::<u8>().ok())
            .filter(|&idx| (idx as usize) < MAX_VCPUS);
        let mut cfg = Self::from_kv(smp.as_deref(), vcpus.as_deref());
        // Preserve `main_vcpu` even when SMP is later enabled via CLI (`--smp`/`--vcpus`);
        // `main_pin()` gates it on `self.enabled`.
        cfg.main_vcpu = main_vcpu;
        cfg
    }

    pub fn from_kv(smp: Option<&str>, vcpus: Option<&str>) -> Self {
        let smp_flag = smp.map(str::trim).and_then(|v| {
            if v.eq_ignore_ascii_case("1")
                || v.eq_ignore_ascii_case("true")
                || v.eq_ignore_ascii_case("on")
                || v.eq_ignore_ascii_case("yes")
            {
                Some(true)
            } else if v.eq_ignore_ascii_case("0")
                || v.eq_ignore_ascii_case("false")
                || v.eq_ignore_ascii_case("off")
                || v.eq_ignore_ascii_case("no")
            {
                Some(false)
            } else {
                None
            }
        });
        if smp_flag == Some(false) {
            return Self::single();
        }
        let parsed_vcpus = vcpus
            .map(str::trim)
            .and_then(|v| v.parse::<usize>().ok())
            .map(|n| n.clamp(MIN_VCPUS, MAX_VCPUS));
        match (smp_flag, parsed_vcpus) {
            (Some(true), Some(n)) => Self {
                enabled: n > 1,
                requested_vcpus: n,
                main_vcpu: None,
            },
            (Some(true), None) => Self {
                enabled: true,
                requested_vcpus: DEFAULT_SMP_VCPUS,
                main_vcpu: None,
            },
            (None, Some(n)) if n > 1 => Self {
                enabled: true,
                requested_vcpus: n,
                main_vcpu: None,
            },
            _ => Self::single(),
        }
    }

    /// Pin policy for the Windows main thread based on `main_vcpu`.
    pub const fn main_pin(&self) -> PinKind {
        match self.main_vcpu {
            Some(v) if self.enabled => PinKind::Explicit(v),
            _ => PinKind::MainUi,
        }
    }

    /// Applies optional CLI overrides (`--smp`, `--vcpus N`) on top of env config.
    pub fn with_cli(mut self, cli_smp: bool, cli_vcpus: Option<usize>) -> Self {
        if let Some(n) = cli_vcpus {
            let clamped = n.clamp(MIN_VCPUS, MAX_VCPUS);
            self.requested_vcpus = clamped;
            self.enabled = clamped > 1;
        } else if cli_smp && !self.enabled {
            self.enabled = true;
            self.requested_vcpus = DEFAULT_SMP_VCPUS;
        }
        self
    }
}

/// Pin policy controlling whether a Windows thread may migrate between vCPUs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PinKind {
    /// Main thread / Win32 message loop / window owner: permanently pinned to vCPU 0.
    MainUi,
    /// Thread with host/Win32 TLS affinity: permanently pinned to its initial vCPU.
    TlsBound,
    /// Pinned to a caller-selected vCPU index (modulo `active_vcpus`).
    Explicit(u8),
    /// Worker/compute thread eligible for balanced placement and safe parked migration.
    Free,
}

/// Lifecycle state of a tracked Windows guest thread.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThreadExecState {
    Ready,
    Running,
    Parked,
    Done,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SchedError {
    TableFull,
    NotFound,
    Pinned,
    ThreadRunning,
    InvalidVcpu,
    NotProvisioned,
}

/// Lifecycle state of a kernel vCPU slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum VcpuRunState {
    Offline = 0,
    Idle = 1,
    Running = 2,
    Parked = 3,
}

impl VcpuRunState {
    fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Idle,
            2 => Self::Running,
            3 => Self::Parked,
            _ => Self::Offline,
        }
    }
}

struct VcpuSlot {
    vcpu_id: AtomicU64,
    state: AtomicU8,
    assigned_threads: AtomicU32,
    slices: AtomicU64,
    parks: AtomicU64,
    wakes: AtomicU64,
    wake_epoch: AtomicU64,
}

impl VcpuSlot {
    const fn offline() -> Self {
        Self {
            vcpu_id: AtomicU64::new(0),
            state: AtomicU8::new(VcpuRunState::Offline as u8),
            assigned_threads: AtomicU32::new(0),
            slices: AtomicU64::new(0),
            parks: AtomicU64::new(0),
            wakes: AtomicU64::new(0),
            wake_epoch: AtomicU64::new(0),
        }
    }

    fn bring_online(&self, id: u64) {
        self.vcpu_id.store(id, Ordering::Release);
        self.state.store(VcpuRunState::Idle as u8, Ordering::Release);
    }

    fn load(&self) -> u32 {
        self.assigned_threads.load(Ordering::Acquire)
    }

    fn dec_assigned(&self) {
        let mut cur = self.assigned_threads.load(Ordering::Acquire);
        while cur > 0 {
            match self.assigned_threads.compare_exchange_weak(
                cur,
                cur - 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(next) => cur = next,
            }
        }
    }
}

/// Affinity record for one Windows guest thread.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ThreadEntry {
    pub tid: u32,
    pub teb_va: u64,
    pub vcpu_idx: u8,
    pub pin: PinKind,
    pub state: ThreadExecState,
    pub slices: u64,
}

struct ThreadTable {
    entries: Vec<ThreadEntry>,
    next_synth_tid: u32,
}

impl ThreadTable {
    fn new() -> Self {
        Self {
            entries: Vec::new(),
            next_synth_tid: 0x8000_0004,
        }
    }
}

/// Result of probing and creating kernel vCPUs for a VM.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProvisionReport {
    pub requested: usize,
    pub active: usize,
    pub cooperative_fallback: bool,
    pub last_error: Option<u64>,
    pub vcpu_ids: Vec<u64>,
}

/// Snapshot of scheduler counters and per-vCPU load balance.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SmpStats {
    pub enabled: bool,
    pub requested_vcpus: usize,
    pub active_vcpus: usize,
    pub cooperative_fallback: bool,
    pub live_threads: usize,
    pub total_slices: u64,
    pub total_parks: u64,
    pub total_wakes: u64,
    pub migrations: u64,
    pub per_vcpu_loads: Vec<u32>,
}

/// Race-free multi-vCPU work-placement and affinity scheduler.
pub struct SmpScheduler {
    config: SmpConfig,
    active_vcpus: AtomicUsize,
    cooperative_fallback: AtomicBool,
    migrations: AtomicU64,
    slots: [VcpuSlot; MAX_VCPUS],
    threads: Mutex<ThreadTable>,
}

impl SmpScheduler {
    pub fn new(config: SmpConfig) -> Self {
        Self {
            config,
            active_vcpus: AtomicUsize::new(0),
            cooperative_fallback: AtomicBool::new(false),
            migrations: AtomicU64::new(0),
            slots: [const { VcpuSlot::offline() }; MAX_VCPUS],
            threads: Mutex::new(ThreadTable::new()),
        }
    }

    #[inline]
    pub fn config(&self) -> SmpConfig {
        self.config
    }

    #[inline]
    pub fn active_vcpus(&self) -> usize {
        self.active_vcpus.load(Ordering::Acquire)
    }

    #[inline]
    pub fn is_cooperative_fallback(&self) -> bool {
        self.cooperative_fallback.load(Ordering::Acquire)
    }

    /// Provisions vCPUs using `create_vcpu` (e.g. `|| vm::vcpu_create(machine)`).
    ///
    /// vCPU 0 is mandatory. When SMP is enabled (`requested_vcpus > 1`), additional
    /// vCPUs are created until `requested_vcpus` is reached or the hypervisor returns an
    /// error (e.g. `vm::EXHAUSTED` at `MAX_VCPUS = 8`), capping cleanly to the created
    /// count and marking `cooperative_fallback = true` if only 1 vCPU succeeded.
    pub fn provision_vcpus<F>(&self, mut create_vcpu: F) -> Result<ProvisionReport, u64>
    where
        F: FnMut() -> Result<u64, u64>,
    {
        let target = if self.config.enabled {
            self.config.requested_vcpus.clamp(MIN_VCPUS, MAX_VCPUS)
        } else {
            1
        };
        let mut ids = Vec::with_capacity(target);
        let first = create_vcpu()?;
        self.slots[0].bring_online(first);
        ids.push(first);

        let mut last_error = None;
        for i in 1..target {
            match create_vcpu() {
                Ok(id) => {
                    self.slots[i].bring_online(id);
                    ids.push(id);
                }
                Err(status) => {
                    last_error = Some(status);
                    break;
                }
            }
        }
        let active = ids.len();
        let fallback = self.config.enabled && active == 1;
        self.active_vcpus.store(active, Ordering::Release);
        self.cooperative_fallback.store(fallback, Ordering::Release);
        Ok(ProvisionReport {
            requested: target,
            active,
            cooperative_fallback: fallback,
            last_error,
            vcpu_ids: ids,
        })
    }

    fn pick_least_loaded(&self, active: usize) -> usize {
        let mut best_idx = 0usize;
        let mut best_key = (u32::MAX, u8::MAX, usize::MAX);
        for i in 0..active {
            let load = self.slots[i].load();
            // On equal load with multiple vCPUs, keep vCPU 0 lighter for UI/main work.
            let ui_bias = if active > 1 && i == 0 { 1u8 } else { 0u8 };
            let key = (load, ui_bias, i);
            if key < best_key {
                best_key = key;
                best_idx = i;
            }
        }
        best_idx
    }

    /// Registers a Windows thread and assigns it to a vCPU respecting `pin`.
    ///
    /// Calling again for an already-registered `tid` updates its TEB and returns its
    /// existing assigned vCPU index without double-counting load.
    pub fn register_thread(&self, tid: u32, teb_va: u64, pin: PinKind) -> Result<usize, SchedError> {
        let active = self.active_vcpus();
        if active == 0 {
            return Err(SchedError::NotProvisioned);
        }
        let mut tbl = self.threads.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = tbl.entries.iter_mut().find(|e| e.tid == tid) {
            existing.teb_va = teb_va;
            let idx = existing.vcpu_idx as usize;
            return Ok(idx);
        }
        if tbl.entries.len() >= MAX_THREADS {
            return Err(SchedError::TableFull);
        }
        let vcpu_idx = match pin {
            PinKind::MainUi => 0,
            PinKind::Explicit(v) => (v as usize) % active,
            PinKind::TlsBound | PinKind::Free => self.pick_least_loaded(active),
        };
        tbl.entries.push(ThreadEntry {
            tid,
            teb_va,
            vcpu_idx: vcpu_idx as u8,
            pin,
            state: ThreadExecState::Ready,
            slices: 0,
        });
        self.slots[vcpu_idx]
            .assigned_threads
            .fetch_add(1, Ordering::AcqRel);
        self.wake(vcpu_idx);
        Ok(vcpu_idx)
    }

    /// Resolves a guest thread's TEB (`GS.base`) to its assigned vCPU index.
    ///
    /// In single-vCPU mode (`active <= 1`), returns `0` immediately without locking.
    /// In multi-vCPU mode, newly discovered worker TEBs are registered as `PinKind::Free`
    /// and balanced across `0..active_vcpus`; `main_teb_va` is always pinned to vCPU 0.
    pub fn resolve_teb_vcpu(&self, teb_va: u64, main_teb_va: u64) -> usize {
        let active = self.active_vcpus();
        if active <= 1 || teb_va == 0 {
            return 0;
        }
        let mut tbl = self.threads.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = tbl.entries.iter().find(|e| e.teb_va == teb_va) {
            let idx = existing.vcpu_idx as usize;
            drop(tbl);
            self.wake(idx);
            return idx;
        }
        if tbl.entries.len() >= MAX_THREADS {
            return 0;
        }
        let (pin, vcpu_idx) = if teb_va == main_teb_va {
            (PinKind::MainUi, 0)
        } else {
            (PinKind::Free, self.pick_least_loaded(active))
        };
        let tid = tbl.next_synth_tid;
        tbl.next_synth_tid = tbl.next_synth_tid.wrapping_add(4);
        tbl.entries.push(ThreadEntry {
            tid,
            teb_va,
            vcpu_idx: vcpu_idx as u8,
            pin,
            state: ThreadExecState::Ready,
            slices: 0,
        });
        drop(tbl);
        self.slots[vcpu_idx]
            .assigned_threads
            .fetch_add(1, Ordering::AcqRel);
        self.wake(vcpu_idx);
        vcpu_idx
    }

    /// Updates a tracked thread's execution state.
    pub fn set_thread_state(&self, tid: u32, state: ThreadExecState) -> Result<(), SchedError> {
        let mut tbl = self.threads.lock().unwrap_or_else(|e| e.into_inner());
        let entry = tbl
            .entries
            .iter_mut()
            .find(|e| e.tid == tid)
            .ok_or(SchedError::NotFound)?;
        entry.state = state;
        Ok(())
    }

    /// Safely migrates a `PinKind::Free`, non-running thread to `target_vcpu`.
    ///
    /// Refuses pinned (`MainUi`, `TlsBound`, `Explicit`) and currently-`Running` threads
    /// so Win32 TLS state is never shared across vCPUs concurrently.
    pub fn migrate_thread(&self, tid: u32, target_vcpu: usize) -> Result<usize, SchedError> {
        let active = self.active_vcpus();
        if target_vcpu >= active {
            return Err(SchedError::InvalidVcpu);
        }
        let mut tbl = self.threads.lock().unwrap_or_else(|e| e.into_inner());
        let entry = tbl
            .entries
            .iter_mut()
            .find(|e| e.tid == tid)
            .ok_or(SchedError::NotFound)?;
        if entry.pin != PinKind::Free {
            return Err(SchedError::Pinned);
        }
        if entry.state == ThreadExecState::Running {
            return Err(SchedError::ThreadRunning);
        }
        let old = entry.vcpu_idx as usize;
        if old == target_vcpu {
            return Ok(old);
        }
        entry.vcpu_idx = target_vcpu as u8;
        drop(tbl);
        self.slots[old].dec_assigned();
        self.slots[target_vcpu]
            .assigned_threads
            .fetch_add(1, Ordering::AcqRel);
        self.migrations.fetch_add(1, Ordering::Relaxed);
        self.wake(target_vcpu);
        Ok(old)
    }

    /// Rebalances eligible (`PinKind::Free`, non-`Running`) threads from overloaded vCPUs
    /// to underloaded vCPUs until load skew is `<= 1` or no movable thread remains.
    ///
    /// Scans past pin-only overloaded vCPUs so other overloaded vCPUs still shed load.
    pub fn rebalance(&self) -> usize {
        let active = self.active_vcpus();
        if active <= 1 {
            return 0;
        }
        let mut moved = 0usize;
        for _ in 0..MAX_THREADS {
            let mut min_v = 0usize;
            let mut min_load = u32::MAX;
            let mut loads = [0u32; MAX_VCPUS];
            for i in 0..active {
                let l = self.slots[i].load();
                loads[i] = l;
                if l < min_load {
                    min_load = l;
                    min_v = i;
                }
            }
            let threshold = min_load.saturating_add(1);
            let candidate_tid = {
                let tbl = self.threads.lock().unwrap_or_else(|e| e.into_inner());
                // Pick a movable thread from the highest-loaded overloaded vCPU that actually
                // has one, scanning past any pin-only overloaded vCPUs.
                let mut best: Option<(u32, u32)> = None; // (src_load, tid)
                for e in &tbl.entries {
                    let src = e.vcpu_idx as usize;
                    if src < active
                        && loads[src] > threshold
                        && e.pin == PinKind::Free
                        && matches!(e.state, ThreadExecState::Ready | ThreadExecState::Parked)
                    {
                        if best.is_none_or(|(bl, _)| loads[src] > bl) {
                            best = Some((loads[src], e.tid));
                        }
                    }
                }
                best.map(|(_, tid)| tid)
            };
            let Some(tid) = candidate_tid else { break };
            if self.migrate_thread(tid, min_v).is_err() {
                break;
            }
            moved += 1;
        }
        moved
    }

    /// Upgrades a tracked thread's pin policy to `PinKind::TlsBound` (or `Explicit`) once
    /// host-side TLS/UI affinity is observed, preventing future cross-vCPU migration.
    ///
    /// Returns `Err(SchedError::ThreadRunning)` without mutating `entry.pin` if changing
    /// the pin requires relocating a currently-`Running` thread.
    pub fn pin_thread(&self, tid: u32, pin: PinKind) -> Result<usize, SchedError> {
        let active = self.active_vcpus();
        if active == 0 {
            return Err(SchedError::NotProvisioned);
        }
        let mut tbl = self.threads.lock().unwrap_or_else(|e| e.into_inner());
        let entry = tbl
            .entries
            .iter_mut()
            .find(|e| e.tid == tid)
            .ok_or(SchedError::NotFound)?;
        let old = entry.vcpu_idx as usize;
        let target = match pin {
            PinKind::MainUi => 0,
            PinKind::Explicit(v) => (v as usize) % active,
            PinKind::TlsBound | PinKind::Free => old,
        };
        if target != old && entry.state == ThreadExecState::Running {
            return Err(SchedError::ThreadRunning);
        }
        entry.pin = pin;
        if target != old {
            entry.vcpu_idx = target as u8;
            drop(tbl);
            self.slots[old].dec_assigned();
            self.slots[target]
                .assigned_threads
                .fetch_add(1, Ordering::AcqRel);
            self.wake(target);
            return Ok(target);
        }
        Ok(old)
    }

    /// Resolves the tracked `tid` currently associated with `teb_va`, if any.
    pub fn tid_for_teb(&self, teb_va: u64) -> Option<u32> {
        let tbl = self.threads.lock().unwrap_or_else(|e| e.into_inner());
        tbl.entries.iter().find(|e| e.teb_va == teb_va).map(|e| e.tid)
    }

    /// Removes a terminated thread and frees its affinity slot.
    pub fn unregister_thread(&self, tid: u32) -> bool {
        let mut tbl = self.threads.lock().unwrap_or_else(|e| e.into_inner());
        let Some(pos) = tbl.entries.iter().position(|e| e.tid == tid) else {
            return false;
        };
        let entry = tbl.entries.swap_remove(pos);
        drop(tbl);
        let idx = entry.vcpu_idx as usize;
        if idx < MAX_VCPUS {
            self.slots[idx].dec_assigned();
        }
        true
    }

    /// Returns a copy of a thread's current affinity entry, if registered.
    pub fn thread_entry(&self, tid: u32) -> Option<ThreadEntry> {
        let tbl = self.threads.lock().unwrap_or_else(|e| e.into_inner());
        tbl.entries.iter().find(|e| e.tid == tid).copied()
    }

    /// Exclusively claims `vcpu_idx` for execution (`Idle | Parked -> Running`).
    ///
    /// Guarantees a kernel vCPU handle is never entered concurrently (`vm::BUSY`).
    pub fn try_acquire_run(&self, vcpu_idx: usize) -> bool {
        if vcpu_idx >= self.active_vcpus() {
            return false;
        }
        let slot = &self.slots[vcpu_idx];
        loop {
            let cur = slot.state.load(Ordering::Acquire);
            if cur != VcpuRunState::Idle as u8 && cur != VcpuRunState::Parked as u8 {
                return false;
            }
            if slot
                .state
                .compare_exchange_weak(
                    cur,
                    VcpuRunState::Running as u8,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                )
                .is_ok()
            {
                return true;
            }
        }
    }

    /// Releases `vcpu_idx` after a VM exit (`Running -> Idle`) and accounts one slice.
    pub fn release_run(&self, vcpu_idx: usize) {
        if vcpu_idx >= self.active_vcpus() {
            return;
        }
        let slot = &self.slots[vcpu_idx];
        slot.slices.fetch_add(1, Ordering::Relaxed);
        let _ = slot.state.compare_exchange(
            VcpuRunState::Running as u8,
            VcpuRunState::Idle as u8,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
    }

    /// Parks an idle vCPU (`Idle -> Parked`) and returns the pre-park wake epoch.
    ///
    /// Uses `SeqCst` ordering on both `wake_epoch` and `state` so concurrent `park()` and
    /// `wake()` cannot reorder store-load on weakly-ordered architectures (e.g. ARM64/A14).
    pub fn park(&self, vcpu_idx: usize) -> Option<u64> {
        if vcpu_idx >= self.active_vcpus() {
            return None;
        }
        let slot = &self.slots[vcpu_idx];
        let epoch = slot.wake_epoch.load(Ordering::SeqCst);
        if slot
            .state
            .compare_exchange(
                VcpuRunState::Idle as u8,
                VcpuRunState::Parked as u8,
                Ordering::SeqCst,
                Ordering::SeqCst,
            )
            .is_ok()
        {
            slot.parks.fetch_add(1, Ordering::Relaxed);
            Some(epoch)
        } else {
            None
        }
    }

    /// Wakes `vcpu_idx`, bumping its monotonic wake epoch and transitioning `Parked -> Idle`.
    pub fn wake(&self, vcpu_idx: usize) -> bool {
        if vcpu_idx >= self.active_vcpus() {
            return false;
        }
        let slot = &self.slots[vcpu_idx];
        slot.wake_epoch.fetch_add(1, Ordering::SeqCst);
        if slot
            .state
            .compare_exchange(
                VcpuRunState::Parked as u8,
                VcpuRunState::Idle as u8,
                Ordering::SeqCst,
                Ordering::SeqCst,
            )
            .is_ok()
        {
            slot.wakes.fetch_add(1, Ordering::Relaxed);
            true
        } else {
            false
        }
    }

    pub fn vcpu_state(&self, vcpu_idx: usize) -> VcpuRunState {
        if vcpu_idx >= MAX_VCPUS {
            return VcpuRunState::Offline;
        }
        VcpuRunState::from_u8(self.slots[vcpu_idx].state.load(Ordering::SeqCst))
    }

    pub fn wake_epoch(&self, vcpu_idx: usize) -> u64 {
        if vcpu_idx >= MAX_VCPUS {
            return 0;
        }
        self.slots[vcpu_idx].wake_epoch.load(Ordering::SeqCst)
    }

    pub fn stats(&self) -> SmpStats {
        let active = self.active_vcpus();
        let mut total_slices = 0u64;
        let mut total_parks = 0u64;
        let mut total_wakes = 0u64;
        let mut loads = Vec::with_capacity(active);
        for i in 0..active {
            total_slices = total_slices.saturating_add(self.slots[i].slices.load(Ordering::Relaxed));
            total_parks = total_parks.saturating_add(self.slots[i].parks.load(Ordering::Relaxed));
            total_wakes = total_wakes.saturating_add(self.slots[i].wakes.load(Ordering::Relaxed));
            loads.push(self.slots[i].load());
        }
        let live_threads = self
            .threads
            .lock()
            .map(|t| t.entries.iter().filter(|e| e.state != ThreadExecState::Done).count())
            .unwrap_or(0);
        SmpStats {
            enabled: self.config.enabled,
            requested_vcpus: self.config.requested_vcpus,
            active_vcpus: active,
            cooperative_fallback: self.is_cooperative_fallback(),
            live_threads,
            total_slices,
            total_parks,
            total_wakes,
            migrations: self.migrations.load(Ordering::Relaxed),
            per_vcpu_loads: loads,
        }
    }
}
