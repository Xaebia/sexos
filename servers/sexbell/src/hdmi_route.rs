// SPDX-License-Identifier: GPL-3.0-only
//! Discrete GPU HDMI/DisplayPort audio routing & isolation boundary helpers (`#1415`).
//!
//! Pure `#![no_std]` policy module, host-tested in `tests/bell_sof_hdmi_routing.rs`.
//!
//! Architectural boundary with RTX thread `#1415` (`origin/claude/rtx-bell-hdmi`):
//! - On hybrid GPU laptops (such as the Alienware x17 R1 with GA104 `10de:24dd` +
//!   GA104 HD Audio `10de:228b`), function 0 (`10de:24dd`) is owned by `sexgpu-nv`.
//! - Physical IOMMU domain separation (`SLOT_DISPLAY_HDA_DMA`, `sex_pcipm::handover::audio_isolated`,
//!   `kernel/src/iommu.rs::isolate`, and `power::AUDIO_USE`) belongs to the `#1415`
//!   kernel/GPU thread and is NOT duplicated here.
//! - This module provides the pure Bell-side validation and peer-epoch state machine
//!   so Bell never enables bus mastering or keeps an HDMI audio route open without a
//!   dedicated DMA pool, a live GPU peer epoch, and a verified monitor ELD.

/// Retry sentinel matching `sex_pdx::crash_log::RETRY` (contended peer snapshot).
pub const PEER_RETRY_STATUS: u64 = 1;

/// NVIDIA PCI Vendor ID (`0x10de`).
pub const VENDOR_NVIDIA: u16 = 0x10de;
/// Known Ampere discrete GPU HD Audio device IDs (`GA102`, `GA104`, `GA106`).
pub const NVIDIA_DISPLAY_AUDIO_DEVICES: [u16; 3] = [0x1aef, 0x228b, 0x228e];

/// Returns `true` when `(vendor, device)` is a discrete NVIDIA HD Audio display function.
pub const fn is_nvidia_display_audio(vendor: u16, device: u16) -> bool {
    if vendor != VENDOR_NVIDIA {
        return false;
    }
    let mut i = 0;
    while i < NVIDIA_DISPLAY_AUDIO_DEVICES.len() {
        if NVIDIA_DISPLAY_AUDIO_DEVICES[i] == device {
            return true;
        }
        i += 1;
    }
    false
}

/// Snapshot of the GPU service's peer-state slot (`BELL_GPU_STATE_SLOT`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PeerSnapshot {
    pub live: bool,
    pub epoch: u64,
}

/// Outcome of polling the GPU peer state while a discrete HDMI audio route is open.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PeerPoll {
    Live,
    Retry,
    Lost,
    Unavailable(u64),
}

/// Checks whether the GPU peer remains live at the expected `epoch`.
/// A contended snapshot (`PEER_RETRY_STATUS`) supplies no evidence that the GPU stopped.
pub fn check_peer(result: Result<PeerSnapshot, u64>, epoch: u64) -> PeerPoll {
    match result {
        Ok(peer) if peer.live && peer.epoch == epoch => PeerPoll::Live,
        Ok(_) => PeerPoll::Lost,
        Err(status) if status == PEER_RETRY_STATUS => PeerPoll::Retry,
        Err(status) => PeerPoll::Unavailable(status),
    }
}

/// Refusal reason when discrete GPU HDMI audio isolation preconditions are not met.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IsolationRefusal {
    NotDiscreteDisplayAudio,
    EldNotVerified,
    GpuNotLive,
    MissingDedicatedDmaPool,
    SharedDmaPoolForbidden,
    DmaAddressMissing,
    RouteAlreadyActive,
}

/// Preconditions checked by Bell before opening a discrete GPU HDMI audio route.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IsolationBoundary {
    pub vendor: u16,
    pub device: u16,
    pub eld_verified: bool,
    pub gpu_live: bool,
    pub dedicated_dma_region_ok: bool,
    pub dma_peer_pd_none: bool,
    pub dma_address_present: bool,
    pub route_already_active: bool,
}

impl IsolationBoundary {
    /// Fail-closed check ensuring Bell never enables bus mastering on a discrete GPU
    /// HDA function without dedicated IOMMU-isolated DMA and live `sexgpu-nv` epoch.
    pub const fn validate(&self) -> Result<(), IsolationRefusal> {
        if !is_nvidia_display_audio(self.vendor, self.device) {
            return Err(IsolationRefusal::NotDiscreteDisplayAudio);
        }
        if !self.eld_verified {
            return Err(IsolationRefusal::EldNotVerified);
        }
        if self.route_already_active {
            return Err(IsolationRefusal::RouteAlreadyActive);
        }
        if !self.gpu_live {
            return Err(IsolationRefusal::GpuNotLive);
        }
        if !self.dedicated_dma_region_ok {
            return Err(IsolationRefusal::MissingDedicatedDmaPool);
        }
        if !self.dma_peer_pd_none {
            return Err(IsolationRefusal::SharedDmaPoolForbidden);
        }
        if !self.dma_address_present {
            return Err(IsolationRefusal::DmaAddressMissing);
        }
        Ok(())
    }
}
