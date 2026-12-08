// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Unified Ampere GA104 GPU runtime stack (`no_std` + `alloc`).
//!
//! Coordinates the five core userspace-facing GPU subsystems on RTX 3070
//! Laptop (GA104):
//! - [`VramAllocator`]: 8 GiB GDDR6 `DEVICE_LOCAL` heap with per-`owner_pd` tracking
//! - [`TsgScheduler`]: per-client `KEPLER_CHANNEL_GROUP_A` (`0xA06C`) preemption & fault containment
//! - [`HybridPowerGovernor`]: automatic D3cold (0 W) ↔ D0 wake-on-open & idle sleep
//! - [`MediaEngineInventory`]: GA104 NVDEC (`0xC7B0`) / NVENC (`0xC7B7`) / OFA (`0xC6FA`)
//! - Per-client zero-syscall [`UserdRing`] (`0xC56F` + `0xC361`) creation & teardown

extern crate alloc;

use alloc::collections::BTreeMap;
use alloc::vec::Vec;

use crate::layout::FbLayout;
use crate::media_engines::{
    MediaChannelError, MediaChannelSpec, MediaEngineInventory, MediaEngineKind, VideoCodec,
};
use crate::tsg_preempt::{
    ClientTsg, FaultAction, FaultKind, FaultReport, HybridPowerGovernor, PowerState,
    PowerTransition, PreemptClass, TsgError, TsgScheduler, TsgState,
};
use crate::userd_ring::{RingError, UserdRing};
use crate::vram_alloc::{ReclaimSummary, VramAlloc, VramAllocator, VramError, VramStats};

/// Alias for a physical VRAM allocation receipt returned by [`GpuRuntimeStack::alloc_vram`].
pub type VramAllocation = VramAlloc;

/// Default power-of-two GPFIFO ring capacity allocated for each client channel.
pub const DEFAULT_CLIENT_GPFIFO_ENTRIES: u32 = 512;

/// Maximum hardware channel IDs supported per GPU runlist (`0..4096`).
pub const MAX_CHANNEL_IDS: u16 = 4096;

/// Compute the deterministic Ampere `VOLTA_USERMODE_A` work-submit doorbell
/// token for `channel_id`.
pub const fn doorbell_token_for_channel(channel_id: u16) -> u32 {
    0x0001_0000 | (channel_id as u32)
}

/// Errors returned by [`GpuRuntimeStack`] operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RuntimeStackError {
    Vram(VramError),
    Ring(RingError),
    Tsg(TsgError),
    Media(MediaChannelError),
    ClientNotFound { owner_pd: u32 },
    ClientContained { owner_pd: u32 },
    ChannelTableExhausted,
    FullRecoveryRequired,
}

impl From<VramError> for RuntimeStackError {
    fn from(err: VramError) -> Self {
        Self::Vram(err)
    }
}

impl From<RingError> for RuntimeStackError {
    fn from(err: RingError) -> Self {
        Self::Ring(err)
    }
}

impl From<TsgError> for RuntimeStackError {
    fn from(err: TsgError) -> Self {
        Self::Tsg(err)
    }
}

impl From<MediaChannelError> for RuntimeStackError {
    fn from(err: MediaChannelError) -> Self {
        Self::Media(err)
    }
}

/// Result of opening a GPU client session via [`GpuRuntimeStack::open_client`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClientOpenResult {
    /// Client Protection Domain ID.
    pub owner_pd: u32,
    /// Allocated hardware Time Slice Group descriptor.
    pub tsg: ClientTsg,
    /// Capability-isolated zero-syscall GPFIFO + `USERD` doorbell ring configuration.
    pub userd_ring: UserdRing,
    /// Power transition emitted by [`HybridPowerGovernor`] (`WakeToD0` if woken from D3cold).
    pub power_transition: PowerTransition,
}

/// Detailed summary of a fault handled via [`GpuRuntimeStack::handle_client_fault_detailed`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClientFaultSummary {
    /// Scheduler fault report (`ContainClient`, `ResetChannel`, or `FullRecovery`).
    pub report: FaultReport,
    /// Physical VRAM reclaimed from the faulting client (non-zero on containment).
    pub reclaimed_vram: ReclaimSummary,
    /// Whether the faulting client's zero-syscall `UserdRing` was revoked.
    pub ring_revoked: bool,
    /// Power transition emitted if the faulting client's power session was released.
    pub power_transition: PowerTransition,
}

/// Summary returned by [`GpuRuntimeStack::close_client`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CloseSummary {
    /// Client Protection Domain ID that was closed.
    pub owner_pd: u32,
    /// Whether `owner_pd` had a registered client record or TSG.
    pub existed: bool,
    /// Physical VRAM reclaimed for `owner_pd`.
    pub reclaimed_vram: ReclaimSummary,
    /// Released TSG descriptor, if one was still registered.
    pub tsg_released: Option<ClientTsg>,
    /// Whether a live `UserdRing` was torn down during close.
    pub ring_torn_down: bool,
    /// Power transition emitted by [`HybridPowerGovernor`].
    pub power_transition: PowerTransition,
}

/// Summary returned by [`GpuRuntimeStack::complete_full_recovery`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct FullRecoverySummary {
    /// Number of faulted or contained clients evicted during recovery.
    pub evicted_clients: usize,
    /// Total VRAM blocks reclaimed across all evicted clients.
    pub reclaimed_blocks: usize,
    /// Total VRAM bytes reclaimed across all evicted clients.
    pub reclaimed_bytes: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ClientRecord {
    tsg_id: u16,
    channel_id: u16,
    class: PreemptClass,
    display_critical: bool,
    ring: Option<UserdRing>,
    power_session_active: bool,
}

/// Integrated GPU runtime stack unifying VRAM allocation, per-client TSG
/// preemption & fault containment, automatic D3cold ↔ D0 power management,
/// GA104 media engine discovery, and zero-syscall `USERD` doorbell rings.
pub struct GpuRuntimeStack {
    vram: VramAllocator,
    tsg: TsgScheduler,
    power: HybridPowerGovernor,
    media: MediaEngineInventory,
    clients: BTreeMap<u32, ClientRecord>,
    next_channel_id: u16,
}

impl GpuRuntimeStack {
    /// Construct a runtime stack from pre-configured subsystem instances.
    pub fn new(
        vram: VramAllocator,
        media: MediaEngineInventory,
        power: HybridPowerGovernor,
    ) -> Self {
        Self {
            vram,
            tsg: TsgScheduler::new(),
            power,
            media,
            clients: BTreeMap::new(),
            next_channel_id: 1,
        }
    }

    /// Construct a GA104 runtime stack starting in [`PowerState::D3Cold`] (0 W)
    /// over physical VRAM range `[vram_base, vram_base + vram_size)`.
    pub fn for_ga104_d3cold(
        vram_base: u64,
        vram_size: u64,
        rm_engines: &[u32],
        now_ms: u64,
    ) -> Result<Self, RuntimeStackError> {
        let vram = VramAllocator::new(vram_base, vram_size)?;
        let media = MediaEngineInventory::from_rm_engines(rm_engines);
        let power = HybridPowerGovernor::new_in_d3cold(now_ms);
        Ok(Self::new(vram, media, power))
    }

    /// Construct a GA104 runtime stack starting in [`PowerState::D3Cold`] (0 W)
    /// directly from a computed [`FbLayout`], carving out `[0, reserved_low_bytes)`
    /// and GSP-RM/WPR2 at the top of VRAM.
    pub fn from_fb_layout_d3cold(
        layout: &FbLayout,
        reserved_low_bytes: u64,
        rm_engines: &[u32],
        now_ms: u64,
    ) -> Result<Self, RuntimeStackError> {
        let vram = VramAllocator::from_fb_layout(layout, reserved_low_bytes)?;
        let media = MediaEngineInventory::from_rm_engines(rm_engines);
        let power = HybridPowerGovernor::new_in_d3cold(now_ms);
        Ok(Self::new(vram, media, power))
    }

    /// Read-only access to the physical GDDR6 VRAM allocator.
    pub fn vram(&self) -> &VramAllocator {
        &self.vram
    }

    /// Snapshot of current VRAM utilization and fragmentation.
    pub fn vram_stats(&self) -> VramStats {
        self.vram.stats()
    }

    /// Read-only access to the per-client TSG preemption scheduler.
    pub fn tsg(&self) -> &TsgScheduler {
        &self.tsg
    }

    /// Read-only access to the hybrid D3cold ↔ D0 power governor.
    pub fn power(&self) -> &HybridPowerGovernor {
        &self.power
    }

    /// Current discrete GPU PCIe runtime power state (`D0` or `D3Cold`).
    pub const fn power_state(&self) -> PowerState {
        self.power.state()
    }

    /// Read-only access to the discovered GA104 media engine inventory.
    pub fn media(&self) -> &MediaEngineInventory {
        &self.media
    }

    /// Number of currently open (non-contained) client records.
    pub fn active_client_count(&self) -> usize {
        self.clients
            .values()
            .filter(|c| c.ring.is_some())
            .count()
    }

    /// Inspect a client's active zero-syscall [`UserdRing`], if not revoked.
    pub fn client_ring(&self, owner_pd: u32) -> Option<&UserdRing> {
        self.clients.get(&owner_pd).and_then(|c| c.ring.as_ref())
    }

    /// Mutable access to a client's active zero-syscall [`UserdRing`], if not revoked.
    pub fn client_ring_mut(&mut self, owner_pd: u32) -> Option<&mut UserdRing> {
        self.clients.get_mut(&owner_pd).and_then(|c| c.ring.as_mut())
    }

    /// Returns `true` if GA104 NVDEC supports hardware decoding `codec`.
    pub fn can_decode(&self, codec: VideoCodec) -> bool {
        self.media.supports_decode(codec)
    }

    /// Returns `true` if GA104 NVENC supports hardware encoding `codec`.
    pub fn can_encode(&self, codec: VideoCodec) -> bool {
        self.media.supports_encode(codec)
    }

    /// Returns `true` if GA104 Optical Flow Accelerator (`0xC6FA`) is present.
    pub fn supports_optical_flow(&self) -> bool {
        self.media.supports_optical_flow()
    }

    /// Open a new GPU client session for Protection Domain `owner_pd`.
    ///
    /// Automatically wakes the dGPU from `D3Cold` to `D0` if asleep, allocates
    /// an isolated hardware TSG in [`TsgScheduler`], and creates the client's
    /// zero-syscall [`UserdRing`] configuration.
    pub fn open_client(
        &mut self,
        owner_pd: u32,
        class: PreemptClass,
        now_ms: u64,
    ) -> Result<ClientOpenResult, RuntimeStackError> {
        self.open_client_with_options(
            owner_pd,
            class,
            false,
            DEFAULT_CLIENT_GPFIFO_ENTRIES,
            now_ms,
        )
    }

    /// Open a display-critical (`sexdisplay` / compositor) client session with
    /// elevated TSG scheduling priority and fault-preservation guarantees.
    pub fn open_display_client(
        &mut self,
        owner_pd: u32,
        now_ms: u64,
    ) -> Result<ClientOpenResult, RuntimeStackError> {
        self.open_client_with_options(
            owner_pd,
            PreemptClass::Graphics,
            true,
            DEFAULT_CLIENT_GPFIFO_ENTRIES,
            now_ms,
        )
    }

    /// Open a GPU client session with explicit `display_critical` flag and
    /// power-of-two `ring_entries` GPFIFO ring capacity.
    pub fn open_client_with_options(
        &mut self,
        owner_pd: u32,
        class: PreemptClass,
        display_critical: bool,
        ring_entries: u32,
        now_ms: u64,
    ) -> Result<ClientOpenResult, RuntimeStackError> {
        if self.tsg.full_recovery_required() {
            return Err(RuntimeStackError::FullRecoveryRequired);
        }

        let channel_id = self.allocate_channel_id()?;
        let doorbell_token = doorbell_token_for_channel(channel_id);
        let userd_ring = UserdRing::new(ring_entries, doorbell_token, owner_pd, channel_id)?;
        let tsg = self.tsg.register_client(owner_pd, class, display_critical)?;
        let power_transition = self.power.on_session_open(now_ms);

        self.clients.insert(
            owner_pd,
            ClientRecord {
                tsg_id: tsg.tsg_id,
                channel_id,
                class,
                display_critical,
                ring: Some(userd_ring),
                power_session_active: true,
            },
        );

        Ok(ClientOpenResult {
            owner_pd,
            tsg,
            userd_ring,
            power_transition,
        })
    }

    /// Allocate `bytes` of physical GDDR6 VRAM aligned to `align` (power of two;
    /// minimum 4 KiB) tagged with `owner_pd`.
    pub fn alloc_vram(
        &mut self,
        owner_pd: u32,
        bytes: u64,
        align: u64,
    ) -> Result<VramAllocation, RuntimeStackError> {
        if self.tsg.full_recovery_required() {
            return Err(RuntimeStackError::FullRecoveryRequired);
        }
        let Some(client) = self.clients.get(&owner_pd) else {
            return Err(RuntimeStackError::ClientNotFound { owner_pd });
        };
        if client.ring.is_none() {
            return Err(RuntimeStackError::ClientContained { owner_pd });
        }
        Ok(self.vram.alloc(bytes, align, owner_pd)?)
    }

    /// Free a single physical VRAM allocation owned by `owner_pd`.
    pub fn free_vram(
        &mut self,
        owner_pd: u32,
        addr: u64,
    ) -> Result<VramAllocation, RuntimeStackError> {
        Ok(self.vram.free_checked(addr, owner_pd)?)
    }

    /// Build a validated GA104 [`MediaChannelSpec`] bound to `owner_pd`'s TSG
    /// and channel ID for hardware video decode/encode/OFA.
    pub fn build_media_channel_spec(
        &self,
        owner_pd: u32,
        kind: MediaEngineKind,
        codec: VideoCodec,
        va_space: u32,
    ) -> Result<MediaChannelSpec, RuntimeStackError> {
        let Some(client) = self.clients.get(&owner_pd) else {
            return Err(RuntimeStackError::ClientNotFound { owner_pd });
        };
        if client.ring.is_none() {
            return Err(RuntimeStackError::ClientContained { owner_pd });
        }
        let tsg = self
            .tsg
            .get(owner_pd)
            .ok_or(RuntimeStackError::ClientNotFound { owner_pd })?;
        let spec = MediaChannelSpec::for_codec(&self.media, kind, codec, va_space, client.channel_id)?
            .with_tsg(tsg.rm_handle());
        Ok(spec)
    }

    /// Handle a hardware fault on `owner_pd`: isolates only the faulting client
    /// via [`TsgScheduler`], revokes its zero-syscall [`UserdRing`], and
    /// immediately reclaims 100% of its VRAM via [`VramAllocator::free_owner`],
    /// leaving all other clients and `sexdisplay` completely untouched.
    pub fn handle_client_fault(&mut self, owner_pd: u32, now_ms: u64) -> FaultAction {
        match self.handle_client_fault_detailed(
            owner_pd,
            FaultKind::WatchdogTimeout,
            true,
            now_ms,
        ) {
            Ok(summary) => summary.report.action,
            Err(RuntimeStackError::FullRecoveryRequired) => FaultAction::FullRecovery,
            Err(_) => {
                let _ = self.vram.free_owner(owner_pd);
                if self.tsg.full_recovery_required() {
                    FaultAction::FullRecovery
                } else {
                    FaultAction::ContainClient
                }
            }
        }
    }

    /// Detailed fault handler allowing explicit [`FaultKind`] and hardware
    /// preemption outcome (`preempt_succeeded`).
    pub fn handle_client_fault_detailed(
        &mut self,
        owner_pd: u32,
        kind: FaultKind,
        preempt_succeeded: bool,
        now_ms: u64,
    ) -> Result<ClientFaultSummary, RuntimeStackError> {
        let report = self
            .tsg
            .handle_fault(owner_pd, kind, preempt_succeeded)?;

        let mut reclaimed_vram = ReclaimSummary {
            owner_pd,
            freed_blocks: 0,
            freed_bytes: 0,
        };
        let mut ring_revoked = false;
        let mut power_transition = self.hold_transition();

        match report.action {
            FaultAction::ContainClient => {
                reclaimed_vram = self.vram.free_owner(owner_pd);
                if let Some(client) = self.clients.get_mut(&owner_pd) {
                    ring_revoked = client.ring.take().is_some();
                    if client.power_session_active {
                        client.power_session_active = false;
                        power_transition = self.power.on_session_close(now_ms);
                    }
                }
            }
            FaultAction::ResetChannel => {
                // Only one channel inside a multi-channel TSG was reset; client
                // remains alive and keeps its VRAM allocations.
            }
            FaultAction::FullRecovery => {
                reclaimed_vram = self.vram.free_owner(owner_pd);
                if let Some(client) = self.clients.get_mut(&owner_pd) {
                    ring_revoked = client.ring.take().is_some();
                    if client.power_session_active {
                        client.power_session_active = false;
                        power_transition = self.power.on_session_close(now_ms);
                    }
                }
            }
        }

        Ok(ClientFaultSummary {
            report,
            reclaimed_vram,
            ring_revoked,
            power_transition,
        })
    }

    /// Cleanly close a client session: reclaims all remaining VRAM owned by
    /// `owner_pd`, tears down its `UserdRing`, releases its TSG slot, and
    /// notifies [`HybridPowerGovernor`] so the dGPU can return to D3cold once
    /// idle.
    pub fn close_client(&mut self, owner_pd: u32, now_ms: u64) -> CloseSummary {
        let reclaimed_vram = self.vram.free_owner(owner_pd);
        let tsg_released = self.tsg.teardown_client(owner_pd).ok();
        let record = self.clients.remove(&owner_pd);

        let existed = record.is_some() || tsg_released.is_some();
        let ring_torn_down = record.is_some_and(|r| r.ring.is_some());
        let power_transition = if record.is_some_and(|r| r.power_session_active) {
            self.power.on_session_close(now_ms)
        } else {
            self.hold_transition()
        };

        CloseSummary {
            owner_pd,
            existed,
            reclaimed_vram,
            tsg_released,
            ring_torn_down,
            power_transition,
        }
    }

    /// Update the count of active dGPU-driven external HDMI/DP display heads.
    /// Non-zero heads wake the dGPU to D0 and prevent D3cold.
    pub fn set_active_display_heads(&mut self, heads: u8, now_ms: u64) -> PowerTransition {
        self.power.set_active_heads(heads, now_ms)
    }

    /// Pin or unpin the dGPU in D0 (e.g., AC performance mode override).
    pub fn set_force_d0(&mut self, force: bool, now_ms: u64) -> PowerTransition {
        self.power.set_force_d0(force, now_ms)
    }

    /// Advance the runtime power governor clock to `now_ms`.
    ///
    /// Emits [`PowerTransition::EnterD3Cold`] once the idle timeout and D0 wake
    /// hysteresis have elapsed with 0 active clients and 0 active display heads.
    pub fn tick_power(&mut self, now_ms: u64) -> PowerTransition {
        self.power.tick(now_ms)
    }

    /// Complete a full GPU reset recovery: evicts any faulted or contained
    /// clients, reclaims any leftover VRAM they held, and clears the scheduler's
    /// full-recovery latch.
    pub fn complete_full_recovery(&mut self, now_ms: u64) -> FullRecoverySummary {
        let stale_pds: Vec<u32> = self
            .clients
            .iter()
            .filter_map(|(&pd, _)| {
                let state = self.tsg.get(pd).map(|t| t.state);
                matches!(state, Some(TsgState::Faulted | TsgState::Contained) | None)
                    .then_some(pd)
            })
            .collect();

        let mut summary = FullRecoverySummary::default();
        for pd in stale_pds {
            let reclaimed = self.vram.free_owner(pd);
            summary.evicted_clients += 1;
            summary.reclaimed_blocks += reclaimed.freed_blocks;
            summary.reclaimed_bytes += reclaimed.freed_bytes;
            if let Some(rec) = self.clients.remove(&pd) {
                if rec.power_session_active {
                    let _ = self.power.on_session_close(now_ms);
                }
            }
        }

        self.tsg.complete_full_recovery();
        summary
    }

    /// Inspect the registered TSG ID and channel ID for `owner_pd`, if present.
    pub fn client_ids(&self, owner_pd: u32) -> Option<(u16, u16, PreemptClass, bool)> {
        self.clients
            .get(&owner_pd)
            .map(|c| (c.tsg_id, c.channel_id, c.class, c.display_critical))
    }

    fn hold_transition(&self) -> PowerTransition {
        match self.power.state() {
            PowerState::D0 => PowerTransition::HoldD0,
            PowerState::D3Cold => PowerTransition::HoldD3Cold,
        }
    }

    fn allocate_channel_id(&mut self) -> Result<u16, RuntimeStackError> {
        for _ in 0..MAX_CHANNEL_IDS {
            let candidate = self.next_channel_id;
            self.next_channel_id = (self.next_channel_id + 1) % MAX_CHANNEL_IDS;
            if self.next_channel_id == 0 {
                self.next_channel_id = 1;
            }
            if !self.clients.values().any(|c| c.channel_id == candidate) {
                return Ok(candidate);
            }
        }
        Err(RuntimeStackError::ChannelTableExhausted)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media_engines::{
        NV2080_ENGINE_TYPE_NVDEC0, NV2080_ENGINE_TYPE_NVENC0, NV2080_ENGINE_TYPE_OFA,
    };
    use crate::tsg_preempt::DEFAULT_IDLE_TIMEOUT_MS;
    use crate::vram_alloc::{PAGE_2M, PAGE_64K};

    const GA104_ENGINES: &[u32] = &[
        1, // GR0
        9, // COPY0
        NV2080_ENGINE_TYPE_NVDEC0,
        NV2080_ENGINE_TYPE_NVENC0,
        NV2080_ENGINE_TYPE_OFA,
    ];

    #[test]
    fn open_wakes_d3cold_allocates_tsg_and_ring_then_close_returns_to_d3cold() {
        let mut stack =
            GpuRuntimeStack::for_ga104_d3cold(64 << 20, 512 << 20, GA104_ENGINES, 0).unwrap();
        assert_eq!(stack.power_state(), PowerState::D3Cold);
        assert_eq!(stack.tick_power(1_000), PowerTransition::HoldD3Cold);

        let opened = stack
            .open_client(101, PreemptClass::Graphics, 2_000)
            .unwrap();
        assert_eq!(opened.power_transition, PowerTransition::WakeToD0);
        assert_eq!(stack.power_state(), PowerState::D0);
        assert_eq!(opened.userd_ring.owner_pd(), 101);
        assert_eq!(opened.userd_ring.entries(), DEFAULT_CLIENT_GPFIFO_ENTRIES);
        assert_eq!(stack.active_client_count(), 1);

        let blk = stack.alloc_vram(101, 4 << 20, PAGE_2M).unwrap();
        assert_eq!(blk.owner_pd, 101);
        assert_eq!(stack.vram_stats().allocated_bytes, 4 << 20);

        let closed = stack.close_client(101, 3_000);
        assert!(closed.existed);
        assert!(closed.ring_torn_down);
        assert_eq!(closed.reclaimed_vram.freed_bytes, 4 << 20);
        assert_eq!(closed.power_transition, PowerTransition::HoldD0);
        assert_eq!(stack.vram_stats().allocated_bytes, 0);
        assert_eq!(stack.active_client_count(), 0);

        // Before idle timeout -> remains in D0.
        assert_eq!(
            stack.tick_power(3_000 + DEFAULT_IDLE_TIMEOUT_MS - 1),
            PowerTransition::HoldD0
        );
        // At idle timeout -> transitions cleanly back to 0 W D3cold.
        assert_eq!(
            stack.tick_power(3_000 + DEFAULT_IDLE_TIMEOUT_MS),
            PowerTransition::EnterD3Cold
        );
        assert_eq!(stack.power_state(), PowerState::D3Cold);
    }

    #[test]
    fn contained_client_cannot_allocate_more_vram_and_close_does_not_double_decrement_power() {
        let mut stack =
            GpuRuntimeStack::for_ga104_d3cold(0, 64 << 20, GA104_ENGINES, 0).unwrap();

        let _disp = stack.open_display_client(1, 100).unwrap();
        let _bad = stack.open_client(2, PreemptClass::Compute, 200).unwrap();
        let _disp_buf = stack.alloc_vram(1, 4 << 20, PAGE_64K).unwrap();
        let _bad_buf = stack.alloc_vram(2, 8 << 20, PAGE_2M).unwrap();

        assert_eq!(stack.power().active_sessions(), 2);

        // Fault on client 2 -> contained, VRAM reclaimed, power session decremented once.
        assert_eq!(
            stack.handle_client_fault(2, 300),
            FaultAction::ContainClient
        );
        assert_eq!(stack.power().active_sessions(), 1);
        assert_eq!(stack.vram().owner_allocated_bytes(2), 0);
        assert_eq!(stack.vram().owner_allocated_bytes(1), 4 << 20);
        assert!(stack.client_ring(2).is_none());
        assert!(stack.client_ring(1).is_some());
        assert!(stack.tsg().display_clients_healthy());

        // Contained client cannot allocate new VRAM.
        assert_eq!(
            stack.alloc_vram(2, PAGE_64K, PAGE_64K),
            Err(RuntimeStackError::ClientContained { owner_pd: 2 })
        );

        // Closing already-contained client releases TSG slot without double-decrementing power.
        let close2 = stack.close_client(2, 400);
        assert!(close2.existed);
        assert!(!close2.ring_torn_down);
        assert_eq!(close2.reclaimed_vram.freed_bytes, 0);
        assert_eq!(stack.power().active_sessions(), 1);
        assert_eq!(stack.tsg().contained_count(), 0);
    }
}
