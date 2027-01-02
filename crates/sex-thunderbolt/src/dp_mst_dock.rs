// SPDX-License-Identifier: GPL-3.0-only
//! DisplayPort 1.4 / 2.1 Multi-Stream Transport (MST) Dock Topology &
//! Link-Bandwidth Planner (`#![no_std]` + `alloc`).
//!
//! Models daisy-chained MST docks and monitors, computes per-stream bandwidth
//! with optional VESA Display Stream Compression ([`DscCompression`]), allocates
//! 64-slot Virtual Channel (VC) payload tables in O(1) via a 64-bit VC ID
//! bitset (slot 0 = MTP header, slots 1..=63 = VC payload streams), rejects
//! link oversubscription, and preserves logical monitor IDs and desktop layouts
//! across dock disconnect/reconnect.

use alloc::collections::BTreeMap;
use alloc::vec::Vec;

/// Total time slots per DisplayPort Multi-Stream Transport Packet (MTP).
pub const TOTAL_VC_SLOTS: usize = 64;
/// Usable Virtual Channel payload slots per MTP (slot 0 is reserved for the MTP header).
pub const USABLE_VC_SLOTS: u8 = 63;
/// Maximum number of hops in a DisplayPort MST Relative Address (4-bit LCT 1..=15).
pub const MAX_MST_HOPS: usize = 15;
/// Maximum downstream/sink port number encodable in a 4-bit MST RAD nibble (1..=15).
pub const MAX_MST_PORT: u8 = 15;

/// DisplayPort 1.4 (8b/10b) and 2.1 (128b/132b) per-lane link rates.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DpLinkRate {
    /// DP 1.2 RBR: 1.62 Gbps/lane raw (1.296 Gbps/lane effective, 8b/10b).
    Rbr,
    /// DP 1.2 HBR: 2.70 Gbps/lane raw (2.160 Gbps/lane effective, 8b/10b).
    Hbr,
    /// DP 1.2 HBR2: 5.40 Gbps/lane raw (4.320 Gbps/lane effective, 8b/10b).
    Hbr2,
    /// DP 1.4 HBR3: 8.10 Gbps/lane raw (6.480 Gbps/lane effective, 8b/10b).
    Hbr3,
    /// DP 2.1 UHBR10: 10.0 Gbps/lane raw (~9.697 Gbps/lane effective, 128b/132b).
    Uhbr10,
    /// DP 2.1 UHBR13.5: 13.5 Gbps/lane raw (~13.091 Gbps/lane effective, 128b/132b).
    Uhbr13_5,
    /// DP 2.1 UHBR20: 20.0 Gbps/lane raw (~19.394 Gbps/lane effective, 128b/132b).
    Uhbr20,
}

impl DpLinkRate {
    /// Effective data rate per lane in Mbps after channel coding (8b/10b or 128b/132b).
    pub const fn effective_mbps_per_lane(self) -> u32 {
        match self {
            Self::Rbr => 1_296,
            Self::Hbr => 2_160,
            Self::Hbr2 => 4_320,
            Self::Hbr3 => 6_480,
            Self::Uhbr10 => 9_697,
            Self::Uhbr13_5 => 13_091,
            Self::Uhbr20 => 19_394,
        }
    }

    /// Total effective link bandwidth in Mbps for `lanes` (1, 2, or 4).
    pub const fn total_effective_mbps(self, lanes: u8) -> u32 {
        self.effective_mbps_per_lane().saturating_mul(lanes as u32)
    }

    /// True if this rate uses DP 2.1 128b/132b channel coding.
    pub const fn is_dp21_uhbr(self) -> bool {
        matches!(self, Self::Uhbr10 | Self::Uhbr13_5 | Self::Uhbr20)
    }
}

/// VESA Display Stream Compression (DSC 1.2a) configuration for a stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DscCompression {
    /// Uncompressed transport (1:1).
    None,
    /// 2:1 visually lossless compression.
    Ratio2x,
    /// 3:1 visually lossless compression (standard DP 1.4/2.1 high-refresh dock mode).
    Ratio3x,
    /// Explicit compressed bits-per-pixel in 1/16 bpp units (e.g., `128` = 8.0 bpp).
    TargetBppX16(u16),
}

impl DscCompression {
    /// Effective bits-per-pixel multiplied by 16 (fixed-point `bpp * 16`) for a
    /// source pixel depth of `source_bpp` (e.g., 24 for 8 bpc RGB, 30 for 10 bpc).
    pub const fn effective_bpp_x16(self, source_bpp: u8) -> u32 {
        self.effective_bpp_x16_u32(source_bpp as u32)
    }

    #[inline(always)]
    const fn effective_bpp_x16_u32(self, source_bpp: u32) -> u32 {
        let src_x16 = source_bpp.saturating_mul(16);
        match self {
            Self::None => src_x16,
            Self::Ratio2x => src_x16.div_ceil(2),
            Self::Ratio3x => src_x16.div_ceil(3),
            Self::TargetBppX16(bpp_x16) => bpp_x16 as u32,
        }
    }
}

/// Display timing mode for a connected MST monitor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DisplayMode {
    pub width: u32,
    pub height: u32,
    pub refresh_hz: u32,
    /// Bits per color component (typically 8 for 24 bpp, or 10 for 30 bpp).
    pub bpc: u8,
}

impl DisplayMode {
    /// Standard 4K UHD (3840x2160) @ 120 Hz, 8 bpc (24 bpp).
    pub const UHD_4K_120HZ_8BPC: Self = Self {
        width: 3840,
        height: 2160,
        refresh_hz: 120,
        bpc: 8,
    };

    /// Standard 4K UHD (3840x2160) @ 120 Hz, 10 bpc (30 bpp).
    pub const UHD_4K_120HZ_10BPC: Self = Self {
        width: 3840,
        height: 2160,
        refresh_hz: 120,
        bpc: 10,
    };

    /// Standard 4K UHD (3840x2160) @ 60 Hz, 8 bpc (24 bpp).
    pub const UHD_4K_60HZ_8BPC: Self = Self {
        width: 3840,
        height: 2160,
        refresh_hz: 60,
        bpc: 8,
    };

    /// Exact required DisplayPort stream bandwidth in Mbps (`u64` fast path, `None` only on overflow).
    #[inline(always)]
    fn required_mbps_u64_fast(self, dsc: DscCompression) -> Option<u64> {
        const DENOM_U64: u64 = 16 * 1_000_000;
        let source_bpp = (self.bpc as u32) * 3;
        let eff_bpp_x16 = dsc.effective_bpp_x16_u32(source_bpp) as u64;
        let px = (self.width as u64).checked_mul(self.height as u64)?;
        let px_s = px.checked_mul(self.refresh_hz as u64)?;
        let tot = px_s.checked_mul(106)? / 100;
        let bits_x16 = tot.checked_mul(eff_bpp_x16)?;
        Some(bits_x16.div_ceil(DENOM_U64))
    }

    #[cold]
    fn required_mbps_u128_slow(self, dsc: DscCompression) -> u128 {
        let source_bpp = (self.bpc as u32) * 3;
        let eff_bpp_x16 = dsc.effective_bpp_x16_u32(source_bpp) as u128;
        let active_px_per_sec =
            (self.width as u128) * (self.height as u128) * (self.refresh_hz as u128);
        let total_px_per_sec = (active_px_per_sec * 106) / 100;
        let bits_per_sec_x16 = total_px_per_sec * eff_bpp_x16;
        bits_per_sec_x16.div_ceil(16u128 * 1_000_000u128)
    }

    /// Required DisplayPort stream bandwidth in Mbps, including ~6% CVT-RBv2
    /// blanking overhead and optional [`DscCompression`]. Saturates at `u32::MAX`.
    #[inline]
    pub fn required_mbps(self, dsc: DscCompression) -> u32 {
        match self.required_mbps_u64_fast(dsc) {
            Some(v) => v.min(u32::MAX as u64) as u32,
            None => self.required_mbps_u128_slow(dsc).min(u32::MAX as u128) as u32,
        }
    }
}

/// Relative Address (RAD) of a sink or branch in a daisy-chained MST tree.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MstRelativeAddress {
    /// Port hops from the root MST branch (e.g., `[1]` or `[1, 2]` for daisy-chained monitor).
    pub hops: Vec<u8>,
}

impl MstRelativeAddress {
    pub fn new(hops: &[u8]) -> Self {
        Self {
            hops: hops.to_vec(),
        }
    }

    pub fn depth(&self) -> usize {
        self.hops.len()
    }

    /// True when the RAD has `1..=MAX_MST_HOPS` hops and every port is in `1..=MAX_MST_PORT`.
    #[inline]
    pub fn is_valid(&self) -> bool {
        !self.hops.is_empty()
            && self.hops.len() <= MAX_MST_HOPS
            && self.hops.iter().all(|&p| (1..=MAX_MST_PORT).contains(&p))
    }
}

/// Persistent physical identity of a monitor (derived from EDID manufacturer,
/// product code, and serial number) used to preserve layout across reconnects.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MonitorIdentity {
    pub edid_manufacturer: u16,
    pub edid_product: u16,
    pub serial_number: u32,
}

/// Stable logical monitor identifier assigned by the compositor / MST planner.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MonitorId(pub u32);

/// Desktop placement metadata preserved across dock disconnect/reconnect.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MonitorLayout {
    pub x: i32,
    pub y: i32,
    pub primary: bool,
    pub rotation_deg: u16,
}

impl Default for MonitorLayout {
    fn default() -> Self {
        Self {
            x: 0,
            y: 0,
            primary: false,
            rotation_deg: 0,
        }
    }
}

/// A single Virtual Channel payload allocation inside the 64-slot MTP table.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VcAllocation {
    pub vc_id: u8,
    pub monitor_id: MonitorId,
    pub start_slot: u8,
    pub slot_count: u8,
    pub required_mbps: u32,
    pub dsc: DscCompression,
}

/// 64-slot DisplayPort MST Virtual Channel payload table.
///
/// Slot `0` is always `0` (MTP header). Slots `1..=63` hold the `vc_id` of the
/// stream occupying that time slot, or `0` if unallocated.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VcPayloadTable {
    slots: [u8; TOTAL_VC_SLOTS],
    allocations: Vec<VcAllocation>,
    used_slots: u8,
    /// Bitmask of allocated VC IDs (bit 0 is permanently set for the MTP header).
    vc_id_mask: u64,
}

impl VcPayloadTable {
    pub fn new() -> Self {
        Self {
            slots: [0u8; TOTAL_VC_SLOTS],
            allocations: Vec::new(),
            used_slots: 0,
            vc_id_mask: 1u64,
        }
    }

    /// Raw 64-slot MTP table (`slots[0]` is always `0` for the MTP header).
    #[inline]
    pub fn raw_slots(&self) -> &[u8; TOTAL_VC_SLOTS] {
        &self.slots
    }

    /// Active VC allocations in slot order.
    #[inline]
    pub fn allocations(&self) -> &[VcAllocation] {
        &self.allocations
    }

    /// Total payload slots currently allocated (0..=63) in O(1).
    #[inline]
    pub const fn used_slots(&self) -> u8 {
        self.used_slots
    }

    /// Remaining free payload slots (0..=63) in O(1).
    #[inline]
    pub const fn free_slots(&self) -> u8 {
        USABLE_VC_SLOTS.saturating_sub(self.used_slots)
    }

    fn allocate(
        &mut self,
        monitor_id: MonitorId,
        slot_count: u8,
        required_mbps: u32,
        dsc: DscCompression,
    ) -> Result<VcAllocation, MstError> {
        if slot_count == 0 {
            return Err(MstError::InvalidMode);
        }
        let used = self.used_slots;
        if used.saturating_add(slot_count) > USABLE_VC_SLOTS {
            return Err(MstError::LinkOversubscribed {
                needed_slots: slot_count,
                available_slots: USABLE_VC_SLOTS.saturating_sub(used),
                used_slots: used,
            });
        }
        let vc_id = self.next_free_vc_id().ok_or(MstError::VcIdExhausted)?;
        let start_slot = 1 + used;
        let end_slot = start_slot + slot_count;
        self.slots[start_slot as usize..end_slot as usize].fill(vc_id);
        self.used_slots = used + slot_count;
        self.vc_id_mask |= 1u64 << vc_id;
        let alloc = VcAllocation {
            vc_id,
            monitor_id,
            start_slot,
            slot_count,
            required_mbps,
            dsc,
        };
        self.allocations.push(alloc.clone());
        Ok(alloc)
    }

    /// Removes `monitor_id` and compacts only the tail allocations that shifted.
    /// Returns `(removed, first_moved_index)`.
    fn remove_monitor(&mut self, monitor_id: MonitorId) -> Option<(VcAllocation, usize)> {
        let pos = self
            .allocations
            .iter()
            .position(|a| a.monitor_id == monitor_id)?;
        let old_used = self.used_slots;
        let removed = self.allocations.remove(pos);
        self.used_slots = self.used_slots.saturating_sub(removed.slot_count);
        if removed.vc_id >= 1 && removed.vc_id <= USABLE_VC_SLOTS {
            self.vc_id_mask &= !(1u64 << removed.vc_id);
        }
        self.compact_from(pos, removed.start_slot, old_used);
        Some((removed, pos))
    }

    fn clear(&mut self) {
        self.slots = [0u8; TOTAL_VC_SLOTS];
        self.allocations.clear();
        self.used_slots = 0;
        self.vc_id_mask = 1u64;
    }

    /// Compact allocations starting from `pos` so payload slots stay contiguous from slot 1.
    fn compact_from(&mut self, pos: usize, start_cursor: u8, old_used: u8) {
        let mut cursor = start_cursor;
        for alloc in &mut self.allocations[pos..] {
            alloc.start_slot = cursor;
            let end = cursor + alloc.slot_count;
            self.slots[cursor as usize..end as usize].fill(alloc.vc_id);
            cursor = end;
        }
        let old_end = (1 + old_used) as usize;
        if (cursor as usize) < old_end {
            self.slots[cursor as usize..old_end].fill(0);
        }
    }

    /// O(1) lowest free VC ID in `1..=63` via single `trailing_zeros`.
    #[inline(always)]
    const fn next_free_vc_id(&self) -> Option<u8> {
        let free = !self.vc_id_mask;
        let id = free.trailing_zeros();
        if id <= USABLE_VC_SLOTS as u32 {
            Some(id as u8)
        } else {
            None
        }
    }
}

impl Default for VcPayloadTable {
    fn default() -> Self {
        Self::new()
    }
}

/// Active monitor attached to the MST dock topology.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConnectedMonitor {
    pub id: MonitorId,
    pub identity: MonitorIdentity,
    pub address: MstRelativeAddress,
    pub mode: DisplayMode,
    pub dsc: DscCompression,
    pub layout: MonitorLayout,
    pub vc_allocation: VcAllocation,
}

/// Errors returned by [`MstTopology`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MstError {
    /// Lane count must be 1, 2, or 4.
    InvalidLaneCount(u8),
    /// Display mode had zero width, height, refresh, bpc, or zero DSC target bpp.
    InvalidMode,
    /// MST relative address was empty, exceeded 15 hops, or used an invalid port (outside 1..=15).
    InvalidAddress,
    /// A monitor is already connected at this MST relative address.
    AddressInUse,
    /// A monitor with this identity is already connected (at another address).
    IdentityInUse,
    /// Adding this monitor would exceed the 63 usable VC payload slots.
    LinkOversubscribed {
        needed_slots: u8,
        available_slots: u8,
        used_slots: u8,
    },
    /// All 63 VC IDs are already allocated.
    VcIdExhausted,
    /// Monitor ID was not found among currently connected monitors.
    MonitorNotFound(MonitorId),
}

/// DisplayPort 1.4 / 2.1 MST Dock Topology & Link-Bandwidth Planner.
#[derive(Clone, Debug)]
pub struct MstTopology {
    link_rate: DpLinkRate,
    lanes: u8,
    dock_connected: bool,
    vc_table: VcPayloadTable,
    monitors: BTreeMap<MonitorId, ConnectedMonitor>,
    /// Persistent `MonitorIdentity -> (MonitorId, MonitorLayout)` preserved across dock reconnects.
    remembered_layouts: BTreeMap<MonitorIdentity, (MonitorId, MonitorLayout)>,
    next_monitor_id: u32,
    id_wrapped: bool,
}

impl MstTopology {
    /// Create a new MST topology planner for a DisplayPort link with `link_rate` and `lanes` (1, 2, or 4).
    pub fn new(link_rate: DpLinkRate, lanes: u8) -> Result<Self, MstError> {
        if !matches!(lanes, 1 | 2 | 4) {
            return Err(MstError::InvalidLaneCount(lanes));
        }
        Ok(Self {
            link_rate,
            lanes,
            dock_connected: true,
            vc_table: VcPayloadTable::new(),
            monitors: BTreeMap::new(),
            remembered_layouts: BTreeMap::new(),
            next_monitor_id: 1,
            id_wrapped: false,
        })
    }

    /// Active DisplayPort link rate.
    pub const fn link_rate(&self) -> DpLinkRate {
        self.link_rate
    }

    /// Active lane count (1, 2, or 4).
    pub const fn lanes(&self) -> u8 {
        self.lanes
    }

    /// Total effective link bandwidth in Mbps.
    pub const fn link_capacity_mbps(&self) -> u32 {
        self.link_rate.total_effective_mbps(self.lanes)
    }

    /// True if the dock is currently connected.
    pub const fn is_dock_connected(&self) -> bool {
        self.dock_connected
    }

    /// Current 64-slot VC payload table.
    #[inline]
    pub fn vc_table(&self) -> &VcPayloadTable {
        &self.vc_table
    }

    #[inline]
    fn compute_slots_and_mbps(
        &self,
        mode: DisplayMode,
        dsc: DscCompression,
    ) -> Result<(u8, u32), MstError> {
        if mode.width == 0 || mode.height == 0 || mode.refresh_hz == 0 || mode.bpc == 0 {
            return Err(MstError::InvalidMode);
        }
        let cap_mbps = self.link_capacity_mbps() as u64;
        if cap_mbps == 0 {
            return Err(MstError::InvalidMode);
        }
        if let Some(req_mbps) = mode.required_mbps_u64_fast(dsc) {
            if req_mbps == 0 {
                return Err(MstError::InvalidMode);
            }
            if let Some(num) = req_mbps.checked_mul(USABLE_VC_SLOTS as u64) {
                let slots = num.div_ceil(cap_mbps).min(u8::MAX as u64) as u8;
                return Ok((slots, req_mbps.min(u32::MAX as u64) as u32));
            }
        }
        self.compute_slots_and_mbps_slow(mode, dsc, cap_mbps)
    }

    #[cold]
    fn compute_slots_and_mbps_slow(
        &self,
        mode: DisplayMode,
        dsc: DscCompression,
        cap_mbps: u64,
    ) -> Result<(u8, u32), MstError> {
        let req_mbps_u128 = mode.required_mbps_u128_slow(dsc);
        if req_mbps_u128 == 0 {
            return Err(MstError::InvalidMode);
        }
        let slots = (req_mbps_u128.saturating_mul(USABLE_VC_SLOTS as u128))
            .div_ceil(cap_mbps as u128)
            .min(u8::MAX as u128) as u8;
        let required_mbps = req_mbps_u128.min(u32::MAX as u128) as u32;
        Ok((slots, required_mbps))
    }

    /// Compute the number of VC payload slots (out of 63) required for `mode` with `dsc`
    /// on the current link rate and lane count.
    ///
    /// Returns `u8::MAX` if the stream requires more than 255 slots.
    #[inline]
    pub fn required_vc_slots(&self, mode: DisplayMode, dsc: DscCompression) -> Result<u8, MstError> {
        self.compute_slots_and_mbps(mode, dsc).map(|(slots, _)| slots)
    }

    #[inline]
    fn alloc_monitor_id(&self) -> MonitorId {
        let cand = self.next_monitor_id.max(1);
        if !self.id_wrapped {
            return MonitorId(cand);
        }
        self.alloc_monitor_id_wrapped(cand)
    }

    #[cold]
    fn alloc_monitor_id_wrapped(&self, mut cand: u32) -> MonitorId {
        while self.monitors.contains_key(&MonitorId(cand))
            || self.remembered_layouts.values().any(|&(id, _)| id == MonitorId(cand))
        {
            cand = cand.wrapping_add(1).max(1);
        }
        MonitorId(cand)
    }

    /// Attach a daisy-chained MST monitor and allocate its VC payload slots.
    ///
    /// If `identity` was seen before (including prior to a dock disconnect), its
    /// previous [`MonitorId`] and [`MonitorLayout`] are automatically restored.
    /// Rejects with [`MstError::LinkOversubscribed`] if insufficient VC slots remain.
    pub fn attach_monitor(
        &mut self,
        identity: MonitorIdentity,
        address: MstRelativeAddress,
        mode: DisplayMode,
        dsc: DscCompression,
    ) -> Result<ConnectedMonitor, MstError> {
        if !address.is_valid() {
            return Err(MstError::InvalidAddress);
        }
        if self.monitors.values().any(|m| m.address == address) {
            return Err(MstError::AddressInUse);
        }
        // Single lookup resolves both active-identity collision and remembered layout.
        let (monitor_id, layout, is_new) = match self.remembered_layouts.get(&identity) {
            Some(&(id, saved_layout)) => {
                if self.monitors.contains_key(&id) {
                    return Err(MstError::IdentityInUse);
                }
                (id, saved_layout, false)
            }
            None => (self.alloc_monitor_id(), MonitorLayout::default(), true),
        };

        let (slot_count, required_mbps) = self.compute_slots_and_mbps(mode, dsc)?;

        // Attempt VC slot allocation first so oversubscription leaves topology untouched.
        let vc_allocation = self
            .vc_table
            .allocate(monitor_id, slot_count, required_mbps, dsc)?;

        if is_new {
            if monitor_id.0 == u32::MAX {
                self.id_wrapped = true;
                self.next_monitor_id = 1;
            } else {
                self.next_monitor_id = monitor_id.0 + 1;
            }
            self.remembered_layouts
                .insert(identity, (monitor_id, layout));
        }

        self.dock_connected = true;
        let connected = ConnectedMonitor {
            id: monitor_id,
            identity,
            address,
            mode,
            dsc,
            layout,
            vc_allocation,
        };
        self.monitors.insert(monitor_id, connected.clone());
        Ok(connected)
    }

    /// Update and persist the desktop layout for a connected monitor.
    pub fn set_monitor_layout(
        &mut self,
        id: MonitorId,
        layout: MonitorLayout,
    ) -> Result<(), MstError> {
        let mon = self
            .monitors
            .get_mut(&id)
            .ok_or(MstError::MonitorNotFound(id))?;
        mon.layout = layout;
        self.remembered_layouts.insert(mon.identity, (id, layout));
        Ok(())
    }

    /// Detach a single monitor and compact the 64-slot VC payload table.
    pub fn detach_monitor(&mut self, id: MonitorId) -> Result<ConnectedMonitor, MstError> {
        let removed = self
            .monitors
            .remove(&id)
            .ok_or(MstError::MonitorNotFound(id))?;
        if let Some((_, moved_from)) = self.vc_table.remove_monitor(id) {
            self.refresh_vc_allocations_from(moved_from);
        }
        Ok(removed)
    }

    /// Compaction moves the surviving streams' start slots from `from_idx` onward;
    /// copy the table's updated allocations back into each affected connected monitor.
    fn refresh_vc_allocations_from(&mut self, from_idx: usize) {
        for alloc in &self.vc_table.allocations()[from_idx..] {
            if let Some(mon) = self.monitors.get_mut(&alloc.monitor_id) {
                mon.vc_allocation = alloc.clone();
            }
        }
    }

    /// Disconnect the MST dock, tearing down all active monitors and VC payload
    /// slots while preserving every remembered `MonitorIdentity -> (MonitorId, MonitorLayout)`.
    pub fn disconnect_dock(&mut self) -> Vec<MonitorId> {
        let removed: Vec<MonitorId> = self.monitors.keys().copied().collect();
        self.monitors.clear();
        self.vc_table.clear();
        self.dock_connected = false;
        removed
    }

    /// Mark the dock reconnected, optionally with a newly trained DisplayPort link rate & lane count.
    /// Clears any stale active streams/VC allocations so payload slots always match the new link.
    pub fn reconnect_dock(&mut self, link_rate: DpLinkRate, lanes: u8) -> Result<(), MstError> {
        if !matches!(lanes, 1 | 2 | 4) {
            return Err(MstError::InvalidLaneCount(lanes));
        }
        self.monitors.clear();
        self.vc_table.clear();
        self.link_rate = link_rate;
        self.lanes = lanes;
        self.dock_connected = true;
        Ok(())
    }

    /// Look up a currently connected monitor by ID.
    #[inline]
    pub fn monitor(&self, id: MonitorId) -> Option<&ConnectedMonitor> {
        self.monitors.get(&id)
    }

    /// Number of currently connected monitors.
    #[inline]
    pub fn connected_monitor_count(&self) -> usize {
        self.monitors.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MON_LEFT: MonitorIdentity = MonitorIdentity {
        edid_manufacturer: 0x10AC, // Dell
        edid_product: 0x4201,
        serial_number: 0x0001_0001,
    };
    const MON_RIGHT: MonitorIdentity = MonitorIdentity {
        edid_manufacturer: 0x10AC,
        edid_product: 0x4201,
        serial_number: 0x0001_0002,
    };
    const MON_THIRD: MonitorIdentity = MonitorIdentity {
        edid_manufacturer: 0x1E6D, // LG
        edid_product: 0x5B02,
        serial_number: 0x0002_0003,
    };

    #[test]
    fn dual_4k_120hz_with_dsc_3x_fits_in_64_slot_hbr3_table() {
        let mut mst = MstTopology::new(DpLinkRate::Hbr3, 4).unwrap();
        assert_eq!(mst.link_capacity_mbps(), 25_920);
        assert_eq!(mst.vc_table().raw_slots()[0], 0); // MTP header slot

        let m1 = mst
            .attach_monitor(
                MON_LEFT,
                MstRelativeAddress::new(&[1]),
                DisplayMode::UHD_4K_120HZ_8BPC,
                DscCompression::Ratio3x,
            )
            .unwrap();
        let m2 = mst
            .attach_monitor(
                MON_RIGHT,
                MstRelativeAddress::new(&[1, 2]), // daisy-chained off port 1 -> 2
                DisplayMode::UHD_4K_120HZ_8BPC,
                DscCompression::Ratio3x,
            )
            .unwrap();

        assert_eq!(m1.vc_allocation.start_slot, 1);
        assert_eq!(m1.vc_allocation.slot_count, 21);
        assert_eq!(m2.vc_allocation.start_slot, 22);
        assert_eq!(m2.vc_allocation.slot_count, 21);
        assert_eq!(mst.vc_table().used_slots(), 42);
        assert_eq!(mst.vc_table().free_slots(), 21);

        // Verify raw 64-slot table layout: slot 0 = 0 (header), 1..=21 = VC1, 22..=42 = VC2, 43..=63 = 0.
        let raw = mst.vc_table().raw_slots();
        assert_eq!(raw[0], 0);
        assert!(raw[1..=21].iter().all(|&s| s == m1.vc_allocation.vc_id));
        assert!(raw[22..=42].iter().all(|&s| s == m2.vc_allocation.vc_id));
        assert!(raw[43..64].iter().all(|&s| s == 0));
    }

    #[test]
    fn dual_4k_120hz_without_dsc_is_oversubscribed_on_hbr3_but_fits_on_uhbr20() {
        // On DP 1.4 HBR3 (4 lanes = 25.92 Gbps), one uncompressed 4K@120Hz 8bpc (~25.3 Gbps)
        // consumes 62 slots, so a second 4K@120Hz stream is rejected as oversubscribed.
        let mut hbr3 = MstTopology::new(DpLinkRate::Hbr3, 4).unwrap();
        let m1 = hbr3
            .attach_monitor(
                MON_LEFT,
                MstRelativeAddress::new(&[1]),
                DisplayMode::UHD_4K_120HZ_8BPC,
                DscCompression::None,
            )
            .unwrap();
        assert_eq!(m1.vc_allocation.slot_count, 62);
        assert_eq!(hbr3.vc_table().free_slots(), 1);

        let err = hbr3
            .attach_monitor(
                MON_RIGHT,
                MstRelativeAddress::new(&[2]),
                DisplayMode::UHD_4K_120HZ_8BPC,
                DscCompression::None,
            )
            .unwrap_err();
        assert_eq!(
            err,
            MstError::LinkOversubscribed {
                needed_slots: 62,
                available_slots: 1,
                used_slots: 62,
            }
        );
        // Oversubscription must leave existing allocation untouched.
        assert_eq!(hbr3.connected_monitor_count(), 1);
        assert_eq!(hbr3.vc_table().used_slots(), 62);

        // On DP 2.1 UHBR20 (4 lanes = 77.576 Gbps), dual uncompressed 4K@120Hz fits easily.
        let mut uhbr20 = MstTopology::new(DpLinkRate::Uhbr20, 4).unwrap();
        assert!(uhbr20.link_rate().is_dp21_uhbr());
        let u1 = uhbr20
            .attach_monitor(
                MON_LEFT,
                MstRelativeAddress::new(&[1]),
                DisplayMode::UHD_4K_120HZ_8BPC,
                DscCompression::None,
            )
            .unwrap();
        let u2 = uhbr20
            .attach_monitor(
                MON_RIGHT,
                MstRelativeAddress::new(&[1, 2]),
                DisplayMode::UHD_4K_120HZ_8BPC,
                DscCompression::None,
            )
            .unwrap();
        assert_eq!(u1.vc_allocation.slot_count, 21);
        assert_eq!(u2.vc_allocation.slot_count, 21);
        assert_eq!(uhbr20.vc_table().used_slots(), 42);
    }

    #[test]
    fn oversubscription_on_third_10bpc_dsc_monitor_rejected_cleanly() {
        let mut mst = MstTopology::new(DpLinkRate::Hbr3, 4).unwrap();
        // 4K@120Hz 10 bpc with DSC 3:1 -> 26 slots each -> 2 monitors = 52 slots, 11 free.
        mst.attach_monitor(
            MON_LEFT,
            MstRelativeAddress::new(&[1]),
            DisplayMode::UHD_4K_120HZ_10BPC,
            DscCompression::Ratio3x,
        )
        .unwrap();
        mst.attach_monitor(
            MON_RIGHT,
            MstRelativeAddress::new(&[2]),
            DisplayMode::UHD_4K_120HZ_10BPC,
            DscCompression::Ratio3x,
        )
        .unwrap();
        assert_eq!(mst.vc_table().used_slots(), 52);

        // 3rd 4K@120Hz 10 bpc monitor needs 26 slots > 11 free -> rejected.
        assert_eq!(
            mst.attach_monitor(
                MON_THIRD,
                MstRelativeAddress::new(&[2, 1]),
                DisplayMode::UHD_4K_120HZ_10BPC,
                DscCompression::Ratio3x,
            ),
            Err(MstError::LinkOversubscribed {
                needed_slots: 26,
                available_slots: 11,
                used_slots: 52,
            })
        );
        assert_eq!(mst.connected_monitor_count(), 2);
    }

    #[test]
    fn same_identity_at_a_second_address_is_refused() {
        let mut mst = MstTopology::new(DpLinkRate::Hbr3, 4).unwrap();
        mst.attach_monitor(
            MON_LEFT,
            MstRelativeAddress::new(&[1]),
            DisplayMode::UHD_4K_120HZ_8BPC,
            DscCompression::Ratio3x,
        )
        .unwrap();
        let used = mst.vc_table().used_slots();
        assert_eq!(
            mst.attach_monitor(
                MON_LEFT,
                MstRelativeAddress::new(&[2]),
                DisplayMode::UHD_4K_120HZ_8BPC,
                DscCompression::Ratio3x,
            ),
            Err(MstError::IdentityInUse)
        );
        assert_eq!(mst.connected_monitor_count(), 1);
        assert_eq!(mst.vc_table().used_slots(), used);
        assert_eq!(mst.vc_table().allocations().len(), 1);
    }

    #[test]
    fn monitor_id_and_layout_preserved_across_dock_reconnect_and_compaction() {
        let mut mst = MstTopology::new(DpLinkRate::Hbr3, 4).unwrap();
        let left = mst
            .attach_monitor(
                MON_LEFT,
                MstRelativeAddress::new(&[1]),
                DisplayMode::UHD_4K_120HZ_8BPC,
                DscCompression::Ratio3x,
            )
            .unwrap();
        let right = mst
            .attach_monitor(
                MON_RIGHT,
                MstRelativeAddress::new(&[2]),
                DisplayMode::UHD_4K_120HZ_8BPC,
                DscCompression::Ratio3x,
            )
            .unwrap();

        let left_layout = MonitorLayout {
            x: 0,
            y: 0,
            primary: true,
            rotation_deg: 0,
        };
        let right_layout = MonitorLayout {
            x: 3840,
            y: 0,
            primary: false,
            rotation_deg: 90,
        };
        mst.set_monitor_layout(left.id, left_layout).unwrap();
        mst.set_monitor_layout(right.id, right_layout).unwrap();

        // Detaching left monitor compacts right monitor down to start_slot = 1,
        // and the connected monitor's own copy of its allocation follows.
        assert_ne!(right.vc_allocation.start_slot, 1);
        mst.detach_monitor(left.id).unwrap();
        assert_eq!(mst.vc_table().allocations().len(), 1);
        assert_eq!(mst.vc_table().allocations()[0].start_slot, 1);
        assert_eq!(
            mst.monitor(right.id).unwrap().vc_allocation,
            mst.vc_table().allocations()[0]
        );

        // Full dock disconnect clears active streams and VC table.
        let dropped = mst.disconnect_dock();
        assert_eq!(dropped, alloc::vec![right.id]);
        assert!(!mst.is_dock_connected());
        assert_eq!(mst.vc_table().used_slots(), 0);
        assert_eq!(mst.connected_monitor_count(), 0);

        // Reconnect dock with monitors plugged into SWAPPED MST ports: IDs & layouts must match!
        mst.reconnect_dock(DpLinkRate::Hbr3, 4).unwrap();
        let right_re = mst
            .attach_monitor(
                MON_RIGHT,
                MstRelativeAddress::new(&[1]), // previously port 2
                DisplayMode::UHD_4K_120HZ_8BPC,
                DscCompression::Ratio3x,
            )
            .unwrap();
        let left_re = mst
            .attach_monitor(
                MON_LEFT,
                MstRelativeAddress::new(&[2]), // previously port 1
                DisplayMode::UHD_4K_120HZ_8BPC,
                DscCompression::Ratio3x,
            )
            .unwrap();

        assert_eq!(right_re.id, right.id);
        assert_eq!(right_re.layout, right_layout);
        assert_eq!(left_re.id, left.id);
        assert_eq!(left_re.layout, left_layout);
    }

    #[test]
    fn dp_link_rates_monotonic_and_dsc_target_bpp_validation() {
        let rates = [
            DpLinkRate::Rbr,
            DpLinkRate::Hbr,
            DpLinkRate::Hbr2,
            DpLinkRate::Hbr3,
            DpLinkRate::Uhbr10,
            DpLinkRate::Uhbr13_5,
            DpLinkRate::Uhbr20,
        ];
        for pair in rates.windows(2) {
            assert!(pair[0].effective_mbps_per_lane() < pair[1].effective_mbps_per_lane());
        }
        assert!(!DpLinkRate::Hbr3.is_dp21_uhbr());
        assert!(DpLinkRate::Uhbr10.is_dp21_uhbr());
        assert!(DpLinkRate::Uhbr13_5.is_dp21_uhbr());
        assert!(DpLinkRate::Uhbr20.is_dp21_uhbr());

        assert_eq!(MstTopology::new(DpLinkRate::Hbr3, 3).unwrap_err(), MstError::InvalidLaneCount(3));

        // Explicit DSC 8.0 bpp (128 / 16) matches 3:1 compression of 24 bpp.
        let mbps_ratio3 = DisplayMode::UHD_4K_120HZ_8BPC.required_mbps(DscCompression::Ratio3x);
        let mbps_8bpp = DisplayMode::UHD_4K_120HZ_8BPC.required_mbps(DscCompression::TargetBppX16(128));
        assert_eq!(mbps_ratio3, mbps_8bpp);
    }

    #[test]
    fn hostile_display_mode_bandwidth_never_truncates_and_invalid_rad_rejected() {
        let mut mst = MstTopology::new(DpLinkRate::Hbr3, 4).unwrap();
        // Huge mode whose exact bitrate exceeds u32::MAX Mbps must saturate and fail oversubscription,
        // never silently truncate via `as u32` into a small slot count!
        let huge = DisplayMode {
            width: 1_000_000,
            height: 1_000_000,
            refresh_hz: 240,
            bpc: 12,
        };
        assert_eq!(huge.required_mbps(DscCompression::None), u32::MAX);
        assert_eq!(mst.required_vc_slots(huge, DscCompression::None), Ok(u8::MAX));
        assert!(matches!(
            mst.attach_monitor(
                MON_LEFT,
                MstRelativeAddress::new(&[1]),
                huge,
                DscCompression::None,
            ),
            Err(MstError::LinkOversubscribed { needed_slots: 255, .. })
        ));

        // Zero DSC target bpp must be rejected as InvalidMode.
        assert_eq!(
            mst.required_vc_slots(DisplayMode::UHD_4K_60HZ_8BPC, DscCompression::TargetBppX16(0)),
            Err(MstError::InvalidMode)
        );

        // Invalid MST relative addresses (empty, port 0, port > 15, > 15 hops) must be rejected.
        for bad_rad in [
            MstRelativeAddress::new(&[]),
            MstRelativeAddress::new(&[0]),
            MstRelativeAddress::new(&[16]),
            MstRelativeAddress::new(&[1; 16]),
        ] {
            assert_eq!(
                mst.attach_monitor(
                    MON_LEFT,
                    bad_rad,
                    DisplayMode::UHD_4K_60HZ_8BPC,
                    DscCompression::Ratio3x,
                ),
                Err(MstError::InvalidAddress)
            );
        }

        // Reconnecting at a lower link rate without disconnect_dock clears stale VC allocations.
        mst.attach_monitor(
            MON_LEFT,
            MstRelativeAddress::new(&[1]),
            DisplayMode::UHD_4K_120HZ_8BPC,
            DscCompression::Ratio3x,
        )
        .unwrap();
        mst.reconnect_dock(DpLinkRate::Rbr, 1).unwrap();
        assert_eq!(mst.connected_monitor_count(), 0);
        assert_eq!(mst.vc_table().used_slots(), 0);
    }
}
