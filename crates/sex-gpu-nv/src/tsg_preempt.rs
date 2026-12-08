// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Per-client Time Slice Group (TSG) hardware preemption, fault containment,
//! and automatic hybrid D3cold ↔ D0 runtime power governor (`no_std`).
//!
//! On Ampere GA104 laptops (RTX 3070 Laptop GPU), every client owns an isolated
//! `KEPLER_CHANNEL_GROUP_A` (class `0xA06C`) TSG so a wedged compute or 3D
//! client can be preempted and torn down without taking down `sexdisplay` or
//! other GPU clients. When no GPU sessions or external display heads are
//! active, [`HybridPowerGovernor`] transitions the dGPU to D3cold (0 W) after
//! an idle dwell with hysteresis and wakes immediately on the first open.

/// NVIDIA RM Time Slice Group class (`KEPLER_CHANNEL_GROUP_A`).
pub const KEPLER_CHANNEL_GROUP_A: u32 = 0xA06C;

/// Maximum concurrent client TSGs tracked by [`TsgScheduler`].
pub const MAX_TSG_CLIENTS: usize = 32;

/// Default TSG timeslice in microseconds (1 ms).
pub const DEFAULT_TIMESLICE_US: u32 = 1_000;

/// Extended timeslice in microseconds for display-critical (`sexdisplay`) TSGs.
pub const DISPLAY_CRITICAL_TIMESLICE_US: u32 = 2_000;

/// Number of faults on a single client before escalating from channel reset to
/// full client TSG containment.
pub const MAX_CLIENT_FAULTS_BEFORE_CONTAIN: u8 = 2;

/// Default idle timeout in milliseconds before entering D3cold (5 seconds).
pub const DEFAULT_IDLE_TIMEOUT_MS: u64 = 5_000;

/// Default minimum D0 dwell hysteresis in milliseconds after a wake event.
pub const DEFAULT_MIN_D0_DWELL_MS: u64 = 1_000;

/// Hardware preemption class for a client TSG.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreemptClass {
    Graphics,
    Compute,
    Media,
    Copy,
}

impl PreemptClass {
    /// Relative scheduling priority weight (higher runs first on contention).
    pub const fn priority_weight(self) -> u8 {
        match self {
            Self::Graphics => 4,
            Self::Media => 3,
            Self::Copy => 2,
            Self::Compute => 1,
        }
    }

    /// Default TSG timeslice in microseconds for this workload class.
    pub const fn default_timeslice_us(self) -> u32 {
        match self {
            Self::Graphics => 1_500,
            Self::Media => 1_000,
            Self::Copy => 500,
            Self::Compute => DEFAULT_TIMESLICE_US,
        }
    }

    /// Ampere supports Compute Instruction-Level Preemption (CILP) on Compute
    /// TSGs so long-running shaders can be preempted without waiting for CTA end.
    pub const fn supports_cilp(self) -> bool {
        matches!(self, Self::Compute)
    }
}

/// Lifecycle state of a single [`ClientTsg`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TsgState {
    Active,
    Preempted,
    Faulted,
    Contained,
}

/// Hardware or firmware fault observed on a client TSG.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FaultKind {
    /// Client touched an unmapped/protected GPU virtual address.
    MmuPageFault,
    /// Invalid pushbuffer method or malformed class call.
    MethodError,
    /// Shader/draw exceeded watchdog timeout and did not retire.
    WatchdogTimeout,
    /// Unrecoverable engine exception on the client's channel.
    EngineException,
    /// GSP-RM firmware fatal error or bus-level failure.
    GspFatal,
}

/// Fault-handling action decided by [`TsgScheduler::handle_fault`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FaultAction {
    /// Preempt and isolate only the offending client TSG; tear down its
    /// channels while keeping `sexdisplay` and all other clients alive.
    ContainClient,
    /// Reset only the offending channel inside a multi-channel client TSG.
    ResetChannel,
    /// Hardware preemption failed or GSP-RM hit a fatal error; full GPU
    /// recovery is required.
    FullRecovery,
}

/// Per-client Time Slice Group descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClientTsg {
    pub client_id: u32,
    pub tsg_id: u16,
    pub class: PreemptClass,
    pub state: TsgState,
    /// True for `sexdisplay` / compositor clients that must remain alive when
    /// unrelated 3D or compute clients fault.
    pub display_critical: bool,
    pub timeslice_us: u32,
    pub active_channels: u16,
    pub fault_count: u8,
    pub preempt_count: u32,
}

impl ClientTsg {
    /// Deterministic RM TSG handle (`0xa06c_0000 | tsg_id`).
    pub const fn rm_handle(&self) -> u32 {
        (KEPLER_CHANNEL_GROUP_A << 16) | (self.tsg_id as u32)
    }

    pub const fn is_runnable(&self) -> bool {
        matches!(self.state, TsgState::Active | TsgState::Preempted)
    }
}

/// Summary returned after [`TsgScheduler::handle_fault`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FaultReport {
    pub client_id: u32,
    pub tsg_id: u16,
    pub action: FaultAction,
    pub unaffected_clients: usize,
    pub display_preserved: bool,
}

/// Errors returned by [`TsgScheduler`] operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TsgError {
    TableFull,
    DuplicateClient,
    NotFound,
    AlreadyContained,
    InvalidTimeslice,
}

/// Per-client TSG hardware preemption and fault-containment state machine.
pub struct TsgScheduler {
    slots: [Option<ClientTsg>; MAX_TSG_CLIENTS],
    next_tsg_id: u16,
    active_tsg_id: Option<u16>,
    rr_cursor: usize,
    full_recovery_required: bool,
}

impl TsgScheduler {
    pub const fn new() -> Self {
        Self {
            slots: [None; MAX_TSG_CLIENTS],
            next_tsg_id: 1,
            active_tsg_id: None,
            rr_cursor: 0,
            full_recovery_required: false,
        }
    }

    /// Register a new client TSG with its preemption class and display-critical flag.
    pub fn register_client(
        &mut self,
        client_id: u32,
        class: PreemptClass,
        display_critical: bool,
    ) -> Result<ClientTsg, TsgError> {
        if self.find_index(client_id).is_some() {
            return Err(TsgError::DuplicateClient);
        }
        let Some(slot_idx) = self.slots.iter().position(|s| s.is_none()) else {
            return Err(TsgError::TableFull);
        };
        let tsg_id = self.next_tsg_id;
        self.next_tsg_id = self.next_tsg_id.wrapping_add(1).max(1);
        let timeslice_us = if display_critical {
            DISPLAY_CRITICAL_TIMESLICE_US
        } else {
            class.default_timeslice_us()
        };
        let tsg = ClientTsg {
            client_id,
            tsg_id,
            class,
            state: TsgState::Active,
            display_critical,
            timeslice_us,
            active_channels: 1,
            fault_count: 0,
            preempt_count: 0,
        };
        self.slots[slot_idx] = Some(tsg);
        Ok(tsg)
    }

    /// Update a client's timeslice in microseconds (must be in `100..=100_000`).
    pub fn set_timeslice(&mut self, client_id: u32, timeslice_us: u32) -> Result<(), TsgError> {
        if !(100..=100_000).contains(&timeslice_us) {
            return Err(TsgError::InvalidTimeslice);
        }
        let idx = self.find_index(client_id).ok_or(TsgError::NotFound)?;
        let tsg = self.slots[idx].as_mut().unwrap();
        if tsg.state == TsgState::Contained {
            return Err(TsgError::AlreadyContained);
        }
        tsg.timeslice_us = timeslice_us;
        Ok(())
    }

    /// Attach an additional channel to an existing client TSG.
    pub fn attach_channel(&mut self, client_id: u32) -> Result<u16, TsgError> {
        let idx = self.find_index(client_id).ok_or(TsgError::NotFound)?;
        let tsg = self.slots[idx].as_mut().unwrap();
        if tsg.state == TsgState::Contained {
            return Err(TsgError::AlreadyContained);
        }
        tsg.active_channels = tsg.active_channels.saturating_add(1);
        Ok(tsg.active_channels)
    }

    /// Detach a channel from an existing client TSG.
    pub fn detach_channel(&mut self, client_id: u32) -> Result<u16, TsgError> {
        let idx = self.find_index(client_id).ok_or(TsgError::NotFound)?;
        let tsg = self.slots[idx].as_mut().unwrap();
        tsg.active_channels = tsg.active_channels.saturating_sub(1);
        Ok(tsg.active_channels)
    }

    pub fn get(&self, client_id: u32) -> Option<&ClientTsg> {
        let idx = self.find_index(client_id)?;
        self.slots[idx].as_ref()
    }

    pub fn active_tsg_id(&self) -> Option<u16> {
        self.active_tsg_id
    }

    pub fn full_recovery_required(&self) -> bool {
        self.full_recovery_required
    }

    /// Number of runnable (non-contained, non-faulted) client TSGs.
    pub fn runnable_count(&self) -> usize {
        self.slots
            .iter()
            .flatten()
            .filter(|t| t.is_runnable())
            .count()
    }

    /// Number of contained (isolated/quarantined) client TSGs.
    pub fn contained_count(&self) -> usize {
        self.slots
            .iter()
            .flatten()
            .filter(|t| t.state == TsgState::Contained)
            .count()
    }

    /// Returns true if no full recovery is pending and every registered
    /// display-critical client TSG is still runnable.
    pub fn display_clients_healthy(&self) -> bool {
        if self.full_recovery_required {
            return false;
        }
        self.slots
            .iter()
            .flatten()
            .filter(|t| t.display_critical)
            .all(|t| t.is_runnable())
    }

    /// Select the next runnable TSG for the runlist, prioritizing
    /// display-critical clients and higher [`PreemptClass`] priority weights,
    /// while rotating fairly among peers of equal priority.
    pub fn select_next_runnable(&mut self) -> Option<ClientTsg> {
        if self.full_recovery_required {
            return None;
        }
        let mut best_idx: Option<usize> = None;
        let mut best_key: (bool, u8) = (false, 0);

        for offset in 0..MAX_TSG_CLIENTS {
            let idx = (self.rr_cursor + offset) % MAX_TSG_CLIENTS;
            let Some(tsg) = self.slots[idx] else {
                continue;
            };
            if !tsg.is_runnable() || tsg.active_channels == 0 {
                continue;
            }
            let key = (tsg.display_critical, tsg.class.priority_weight());
            if best_idx.is_none() || key > best_key {
                best_idx = Some(idx);
                best_key = key;
            }
        }

        let idx = best_idx?;
        let tsg = self.slots[idx].as_mut().unwrap();
        tsg.state = TsgState::Active;
        self.active_tsg_id = Some(tsg.tsg_id);
        self.rr_cursor = (idx + 1) % MAX_TSG_CLIENTS;
        Some(*tsg)
    }

    /// Preempt a running client TSG cleanly off the hardware runlist.
    pub fn preempt_client(&mut self, client_id: u32) -> Result<ClientTsg, TsgError> {
        let idx = self.find_index(client_id).ok_or(TsgError::NotFound)?;
        let tsg = self.slots[idx].as_mut().unwrap();
        if tsg.state == TsgState::Contained {
            return Err(TsgError::AlreadyContained);
        }
        tsg.state = TsgState::Preempted;
        tsg.preempt_count = tsg.preempt_count.saturating_add(1);
        if self.active_tsg_id == Some(tsg.tsg_id) {
            self.active_tsg_id = None;
        }
        Ok(*tsg)
    }

    /// Resume a previously preempted client TSG. Contained clients cannot be
    /// resumed and must be torn down.
    pub fn resume_client(&mut self, client_id: u32) -> Result<ClientTsg, TsgError> {
        let idx = self.find_index(client_id).ok_or(TsgError::NotFound)?;
        let tsg = self.slots[idx].as_mut().unwrap();
        if tsg.state == TsgState::Contained {
            return Err(TsgError::AlreadyContained);
        }
        tsg.state = TsgState::Active;
        Ok(*tsg)
    }

    /// Process a fault on `client_id` after attempting hardware TSG preemption.
    ///
    /// - If `kind == FaultKind::GspFatal` or `!preempt_succeeded`, escalates to
    ///   [`FaultAction::FullRecovery`].
    /// - If `kind == FaultKind::MethodError`, this is the client's first fault,
    ///   and the TSG has multiple active channels, returns
    ///   [`FaultAction::ResetChannel`] to reset just the bad channel.
    /// - Otherwise (MMU page fault, watchdog hang, engine exception, single
    ///   channel, or repeat fault), preempts and contains only the faulting
    ///   client ([`FaultAction::ContainClient`]), leaving `sexdisplay` and all
    ///   other GPU clients untouched.
    pub fn handle_fault(
        &mut self,
        client_id: u32,
        kind: FaultKind,
        preempt_succeeded: bool,
    ) -> Result<FaultReport, TsgError> {
        let idx = self.find_index(client_id).ok_or(TsgError::NotFound)?;
        let (tsg_id, action) = {
            let tsg = self.slots[idx].as_mut().unwrap();
            tsg.fault_count = tsg.fault_count.saturating_add(1);

            if kind == FaultKind::GspFatal || !preempt_succeeded {
                tsg.state = TsgState::Faulted;
                self.full_recovery_required = true;
                self.active_tsg_id = None;
                (tsg.tsg_id, FaultAction::FullRecovery)
            } else if kind == FaultKind::MethodError
                && tsg.fault_count < MAX_CLIENT_FAULTS_BEFORE_CONTAIN
                && tsg.active_channels > 1
            {
                tsg.state = TsgState::Preempted;
                tsg.preempt_count = tsg.preempt_count.saturating_add(1);
                tsg.active_channels -= 1;
                if self.active_tsg_id == Some(tsg.tsg_id) {
                    self.active_tsg_id = None;
                }
                (tsg.tsg_id, FaultAction::ResetChannel)
            } else {
                tsg.state = TsgState::Contained;
                tsg.preempt_count = tsg.preempt_count.saturating_add(1);
                tsg.active_channels = 0;
                if self.active_tsg_id == Some(tsg.tsg_id) {
                    self.active_tsg_id = None;
                }
                (tsg.tsg_id, FaultAction::ContainClient)
            }
        };

        let unaffected_clients = if action == FaultAction::FullRecovery {
            0
        } else {
            self.slots
                .iter()
                .flatten()
                .filter(|t| t.client_id != client_id && t.is_runnable())
                .count()
        };

        Ok(FaultReport {
            client_id,
            tsg_id,
            action,
            unaffected_clients,
            display_preserved: self.display_clients_healthy(),
        })
    }

    /// Tear down and remove a client TSG from the scheduler.
    pub fn teardown_client(&mut self, client_id: u32) -> Result<ClientTsg, TsgError> {
        let idx = self.find_index(client_id).ok_or(TsgError::NotFound)?;
        let tsg = self.slots[idx].take().unwrap();
        if self.active_tsg_id == Some(tsg.tsg_id) {
            self.active_tsg_id = None;
        }
        Ok(tsg)
    }

    /// Clear full-recovery state after a GPU reset completes, removing any
    /// faulted or contained TSGs.
    pub fn complete_full_recovery(&mut self) {
        self.full_recovery_required = false;
        self.active_tsg_id = None;
        for slot in &mut self.slots {
            if let Some(tsg) = slot {
                if matches!(tsg.state, TsgState::Faulted | TsgState::Contained) {
                    *slot = None;
                }
            }
        }
    }

    fn find_index(&self, client_id: u32) -> Option<usize> {
        self.slots
            .iter()
            .position(|slot| slot.is_some_and(|tsg| tsg.client_id == client_id))
    }
}

impl Default for TsgScheduler {
    fn default() -> Self {
        Self::new()
    }
}

/// Runtime PCIe power state of the discrete GPU (RTX 3070 Laptop / GA104).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PowerState {
    /// Active full-power state (GSP-RM running, BAR0/VRAM accessible).
    D0,
    /// Powered-off RTD3 state (0 W rail draw on battery/idle).
    D3Cold,
}

/// Deterministic power transition emitted by [`HybridPowerGovernor`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PowerTransition {
    /// Immediately power up PCIe/GSP-RM from D3cold to D0.
    WakeToD0,
    /// Remain powered in D0.
    HoldD0,
    /// Idle dwell and hysteresis satisfied: suspend GSP-RM and enter D3cold (0 W).
    EnterD3Cold,
    /// Already in D3cold with no active sessions or display heads.
    HoldD3Cold,
}

/// Automatic hybrid D3cold ↔ D0 runtime power governor.
///
/// Tracks active GPU client sessions (Vulkan, CUDA, NVDEC/NVENC), active
/// external HDMI/DP display heads, and idle dwell time (`idle_timeout_ms`,
/// default 5000 ms) with wake hysteresis (`min_d0_dwell_ms`, default 1000 ms).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HybridPowerGovernor {
    state: PowerState,
    active_sessions: u32,
    active_heads: u8,
    force_d0: bool,
    idle_timeout_ms: u64,
    min_d0_dwell_ms: u64,
    last_wake_ms: u64,
    idle_since_ms: Option<u64>,
    wake_count: u64,
    d3cold_count: u64,
}

impl HybridPowerGovernor {
    /// Create a governor starting in [`PowerState::D0`] with the default
    /// 5000 ms idle timeout and 1000 ms D0 wake hysteresis.
    pub const fn new(now_ms: u64) -> Self {
        Self::with_timeouts(now_ms, DEFAULT_IDLE_TIMEOUT_MS, DEFAULT_MIN_D0_DWELL_MS)
    }

    /// Create a governor starting in [`PowerState::D3Cold`] (e.g. hybrid
    /// Optimus boot where the iGPU drives the internal panel and the dGPU
    /// stays powered off at 0 W until first demand).
    pub const fn new_in_d3cold(now_ms: u64) -> Self {
        Self {
            state: PowerState::D3Cold,
            active_sessions: 0,
            active_heads: 0,
            force_d0: false,
            idle_timeout_ms: DEFAULT_IDLE_TIMEOUT_MS,
            min_d0_dwell_ms: DEFAULT_MIN_D0_DWELL_MS,
            last_wake_ms: now_ms,
            idle_since_ms: Some(now_ms),
            wake_count: 0,
            d3cold_count: 0,
        }
    }

    /// Create a governor starting in [`PowerState::D0`] with custom timeouts.
    pub const fn with_timeouts(
        now_ms: u64,
        idle_timeout_ms: u64,
        min_d0_dwell_ms: u64,
    ) -> Self {
        Self {
            state: PowerState::D0,
            active_sessions: 0,
            active_heads: 0,
            force_d0: false,
            idle_timeout_ms,
            min_d0_dwell_ms,
            last_wake_ms: now_ms,
            idle_since_ms: Some(now_ms),
            wake_count: 0,
            d3cold_count: 0,
        }
    }

    pub const fn state(&self) -> PowerState {
        self.state
    }

    pub const fn active_sessions(&self) -> u32 {
        self.active_sessions
    }

    pub const fn active_heads(&self) -> u8 {
        self.active_heads
    }

    pub const fn idle_timeout_ms(&self) -> u64 {
        self.idle_timeout_ms
    }

    pub const fn min_d0_dwell_ms(&self) -> u64 {
        self.min_d0_dwell_ms
    }

    pub const fn wake_count(&self) -> u64 {
        self.wake_count
    }

    pub const fn d3cold_count(&self) -> u64 {
        self.d3cold_count
    }

    /// Returns `true` when the dGPU is in D3cold and drawing 0 W.
    pub const fn is_zero_watt_d3cold(&self) -> bool {
        matches!(self.state, PowerState::D3Cold)
    }

    /// Elapsed idle milliseconds at `now_ms` (0 if any session/head is active).
    pub const fn idle_elapsed_ms(&self, now_ms: u64) -> u64 {
        match self.idle_since_ms {
            Some(since) => now_ms.saturating_sub(since),
            None => 0,
        }
    }

    /// Record a new Vulkan/CUDA/NVDEC/NVENC client open.
    /// Wakes immediately from D3cold to D0 on the first open.
    pub fn on_session_open(&mut self, now_ms: u64) -> PowerTransition {
        self.active_sessions = self.active_sessions.saturating_add(1);
        self.idle_since_ms = None;
        self.ensure_d0(now_ms)
    }

    /// Record a client session close. When no sessions or display heads remain,
    /// starts the idle dwell timer from `now_ms`.
    pub fn on_session_close(&mut self, now_ms: u64) -> PowerTransition {
        self.active_sessions = self.active_sessions.saturating_sub(1);
        if self.is_idle() && self.idle_since_ms.is_none() {
            self.idle_since_ms = Some(now_ms);
        }
        match self.state {
            PowerState::D0 => PowerTransition::HoldD0,
            PowerState::D3Cold => PowerTransition::HoldD3Cold,
        }
    }

    /// Update the count of active dGPU-driven HDMI/DP display heads.
    /// Any active head wakes the dGPU immediately and prevents D3cold.
    pub fn set_active_heads(&mut self, heads: u8, now_ms: u64) -> PowerTransition {
        self.active_heads = heads;
        if heads > 0 {
            self.idle_since_ms = None;
            self.ensure_d0(now_ms)
        } else {
            if self.is_idle() && self.idle_since_ms.is_none() {
                self.idle_since_ms = Some(now_ms);
            }
            match self.state {
                PowerState::D0 => PowerTransition::HoldD0,
                PowerState::D3Cold => PowerTransition::HoldD3Cold,
            }
        }
    }

    /// Pin or unpin the dGPU in D0 (e.g. AC performance mode override).
    pub fn set_force_d0(&mut self, force: bool, now_ms: u64) -> PowerTransition {
        self.force_d0 = force;
        if force {
            self.idle_since_ms = None;
            self.ensure_d0(now_ms)
        } else {
            if self.is_idle() && self.idle_since_ms.is_none() {
                self.idle_since_ms = Some(now_ms);
            }
            match self.state {
                PowerState::D0 => PowerTransition::HoldD0,
                PowerState::D3Cold => PowerTransition::HoldD3Cold,
            }
        }
    }

    /// Advance the governor clock to `now_ms` and emit the deterministic
    /// transition for the current state.
    pub fn tick(&mut self, now_ms: u64) -> PowerTransition {
        if !self.is_idle() {
            self.idle_since_ms = None;
            return self.ensure_d0(now_ms);
        }

        match self.state {
            PowerState::D3Cold => PowerTransition::HoldD3Cold,
            PowerState::D0 => {
                let idle_since = *self.idle_since_ms.get_or_insert(now_ms);
                let idle_dwell = now_ms.saturating_sub(idle_since);
                let wake_dwell = now_ms.saturating_sub(self.last_wake_ms);

                if idle_dwell >= self.idle_timeout_ms && wake_dwell >= self.min_d0_dwell_ms {
                    self.state = PowerState::D3Cold;
                    self.d3cold_count = self.d3cold_count.saturating_add(1);
                    PowerTransition::EnterD3Cold
                } else {
                    PowerTransition::HoldD0
                }
            }
        }
    }

    const fn is_idle(&self) -> bool {
        self.active_sessions == 0 && self.active_heads == 0 && !self.force_d0
    }

    fn ensure_d0(&mut self, now_ms: u64) -> PowerTransition {
        match self.state {
            PowerState::D3Cold => {
                self.state = PowerState::D0;
                self.last_wake_ms = now_ms;
                self.wake_count = self.wake_count.saturating_add(1);
                PowerTransition::WakeToD0
            }
            PowerState::D0 => PowerTransition::HoldD0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schedules_multi_client_tsgs_with_display_priority_and_preemption() {
        let mut sched = TsgScheduler::new();

        let disp = sched
            .register_client(100, PreemptClass::Graphics, true)
            .unwrap();
        let compute = sched
            .register_client(200, PreemptClass::Compute, false)
            .unwrap();
        let media = sched
            .register_client(300, PreemptClass::Media, false)
            .unwrap();

        assert_eq!(disp.timeslice_us, DISPLAY_CRITICAL_TIMESLICE_US);
        assert!(compute.class.supports_cilp());
        assert!(!media.class.supports_cilp());
        assert_eq!(disp.rm_handle(), 0xa06c_0001);
        assert_eq!(sched.runnable_count(), 3);

        // Display-critical client is always chosen first on contention.
        let picked = sched.select_next_runnable().unwrap();
        assert_eq!(picked.client_id, 100);
        assert_eq!(sched.active_tsg_id(), Some(disp.tsg_id));

        // Preempting display and resuming works cleanly.
        let preempted = sched.preempt_client(100).unwrap();
        assert_eq!(preempted.state, TsgState::Preempted);
        assert_eq!(preempted.preempt_count, 1);
        assert_eq!(sched.active_tsg_id(), None);

        let resumed = sched.resume_client(100).unwrap();
        assert_eq!(resumed.state, TsgState::Active);
    }

    #[test]
    fn wedged_compute_client_is_contained_without_killing_sexdisplay() {
        let mut sched = TsgScheduler::new();
        sched
            .register_client(1, PreemptClass::Graphics, true) // sexdisplay
            .unwrap();
        sched
            .register_client(2, PreemptClass::Compute, false) // wedged compute job
            .unwrap();
        sched
            .register_client(3, PreemptClass::Media, false) // NVDEC playback
            .unwrap();

        // Compute client wedges on watchdog timeout; hardware CILP preemption succeeds.
        let report = sched
            .handle_fault(2, FaultKind::WatchdogTimeout, true)
            .unwrap();
        assert_eq!(report.action, FaultAction::ContainClient);
        assert_eq!(report.unaffected_clients, 2);
        assert!(report.display_preserved);
        assert!(sched.display_clients_healthy());
        assert!(!sched.full_recovery_required());

        // Contained client cannot be resumed and is never scheduled again.
        assert_eq!(sched.get(2).unwrap().state, TsgState::Contained);
        assert_eq!(sched.resume_client(2), Err(TsgError::AlreadyContained));
        assert_eq!(sched.contained_count(), 1);
        assert_eq!(sched.runnable_count(), 2);

        // sexdisplay and media client continue scheduling normally.
        let next = sched.select_next_runnable().unwrap();
        assert_eq!(next.client_id, 1);

        // Clean teardown of contained client frees its slot.
        let torn = sched.teardown_client(2).unwrap();
        assert_eq!(torn.client_id, 2);
        assert_eq!(sched.contained_count(), 0);
        assert!(sched.get(2).is_none());
    }

    #[test]
    fn isolated_method_error_resets_channel_then_escalates_on_repeat_fault() {
        let mut sched = TsgScheduler::new();
        sched
            .register_client(10, PreemptClass::Graphics, true)
            .unwrap();
        sched
            .register_client(20, PreemptClass::Graphics, false)
            .unwrap();
        assert_eq!(sched.attach_channel(20).unwrap(), 2);

        // First method error on a multi-channel TSG resets just that channel.
        let first = sched
            .handle_fault(20, FaultKind::MethodError, true)
            .unwrap();
        assert_eq!(first.action, FaultAction::ResetChannel);
        assert!(first.display_preserved);
        assert_eq!(sched.get(20).unwrap().active_channels, 1);
        assert_eq!(sched.get(20).unwrap().state, TsgState::Preempted);

        // Second fault escalates to full client containment.
        let second = sched
            .handle_fault(20, FaultKind::MethodError, true)
            .unwrap();
        assert_eq!(second.action, FaultAction::ContainClient);
        assert!(second.display_preserved);
        assert_eq!(sched.get(20).unwrap().state, TsgState::Contained);
        assert_eq!(sched.get(20).unwrap().active_channels, 0);
    }

    #[test]
    fn failed_preemption_or_gsp_fatal_escalates_to_full_recovery() {
        let mut sched = TsgScheduler::new();
        sched
            .register_client(1, PreemptClass::Graphics, true)
            .unwrap();
        sched
            .register_client(2, PreemptClass::Compute, false)
            .unwrap();

        // Hardware fails to preempt a wedged engine -> FullRecovery.
        let report = sched
            .handle_fault(2, FaultKind::EngineException, false)
            .unwrap();
        assert_eq!(report.action, FaultAction::FullRecovery);
        assert!(!report.display_preserved);
        assert!(sched.full_recovery_required());
        assert_eq!(sched.select_next_runnable(), None);

        // Completing full recovery purges faulted slots and restores scheduling.
        sched.complete_full_recovery();
        assert!(!sched.full_recovery_required());
        assert!(sched.get(2).is_none());
        assert!(sched.display_clients_healthy());
        assert_eq!(sched.select_next_runnable().unwrap().client_id, 1);

        // GSP fatal also triggers FullRecovery even if preempt_succeeded is true.
        let fatal = sched.handle_fault(1, FaultKind::GspFatal, true).unwrap();
        assert_eq!(fatal.action, FaultAction::FullRecovery);
        assert!(sched.full_recovery_required());
    }

    #[test]
    fn hybrid_governor_enters_d3cold_after_5s_idle_and_wakes_instantly_on_open() {
        let mut gov = HybridPowerGovernor::new(1_000);
        assert_eq!(gov.state(), PowerState::D0);
        assert_eq!(gov.idle_timeout_ms(), 5_000);
        assert!(!gov.is_zero_watt_d3cold());

        // Before 5000 ms idle, stay in D0.
        assert_eq!(gov.tick(5_999), PowerTransition::HoldD0);
        assert_eq!(gov.state(), PowerState::D0);

        // At 5000 ms idle, transition to D3cold (0 W).
        assert_eq!(gov.tick(6_000), PowerTransition::EnterD3Cold);
        assert_eq!(gov.state(), PowerState::D3Cold);
        assert!(gov.is_zero_watt_d3cold());
        assert_eq!(gov.d3cold_count(), 1);

        // Subsequent ticks while idle remain in D3cold without re-emitting EnterD3Cold.
        assert_eq!(gov.tick(20_000), PowerTransition::HoldD3Cold);
        assert_eq!(gov.d3cold_count(), 1);

        // First Vulkan/CUDA/NVDEC open wakes immediately to D0!
        assert_eq!(gov.on_session_open(20_100), PowerTransition::WakeToD0);
        assert_eq!(gov.state(), PowerState::D0);
        assert_eq!(gov.wake_count(), 1);
        assert_eq!(gov.active_sessions(), 1);

        // Second concurrent open holds D0.
        assert_eq!(gov.on_session_open(20_200), PowerTransition::HoldD0);
        assert_eq!(gov.active_sessions(), 2);

        // Closing one session still holds D0 indefinitely.
        assert_eq!(gov.on_session_close(21_000), PowerTransition::HoldD0);
        assert_eq!(gov.tick(100_000), PowerTransition::HoldD0);
        assert_eq!(gov.state(), PowerState::D0);

        // Closing the final session starts a fresh 5000 ms idle dwell.
        assert_eq!(gov.on_session_close(100_000), PowerTransition::HoldD0);
        assert_eq!(gov.tick(104_999), PowerTransition::HoldD0);
        assert_eq!(gov.tick(105_000), PowerTransition::EnterD3Cold);
        assert_eq!(gov.state(), PowerState::D3Cold);
        assert_eq!(gov.d3cold_count(), 2);
    }

    #[test]
    fn hybrid_governor_respects_active_display_heads_and_d0_hysteresis() {
        // Short idle timeout (200 ms) with longer D0 wake hysteresis (1000 ms)
        // proves hysteresis prevents rapid D0 <-> D3cold flapping.
        let mut gov = HybridPowerGovernor::with_timeouts(0, 200, 1_000);
        assert_eq!(gov.tick(500), PowerTransition::HoldD0); // idle >= 200 but wake_dwell < 1000
        assert_eq!(gov.tick(1_000), PowerTransition::EnterD3Cold);
        assert_eq!(gov.state(), PowerState::D3Cold);

        // External HDMI/DP hotplug wakes dGPU immediately and holds D0.
        assert_eq!(gov.set_active_heads(1, 2_000), PowerTransition::WakeToD0);
        assert_eq!(gov.state(), PowerState::D0);
        assert_eq!(gov.tick(50_000), PowerTransition::HoldD0);

        // Unplugging the external display starts idle countdown.
        assert_eq!(gov.set_active_heads(0, 50_000), PowerTransition::HoldD0);
        assert_eq!(gov.tick(50_199), PowerTransition::HoldD0);
        assert_eq!(gov.tick(50_200), PowerTransition::EnterD3Cold);
        assert_eq!(gov.state(), PowerState::D3Cold);

        // Cold-boot-in-D3cold constructor starts at 0 W until first demand.
        let mut cold = HybridPowerGovernor::new_in_d3cold(0);
        assert!(cold.is_zero_watt_d3cold());
        assert_eq!(cold.tick(10_000), PowerTransition::HoldD3Cold);
        assert_eq!(cold.set_force_d0(true, 10_001), PowerTransition::WakeToD0);
        assert_eq!(cold.tick(99_999), PowerTransition::HoldD0);
    }
}
