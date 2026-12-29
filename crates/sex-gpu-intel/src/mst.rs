// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Intel Gen12+ (Tiger Lake) DisplayPort MST bridge over the shared vendor-neutral
//! [`sex_display_mst`] sideband, topology, PBN budgeting, and VCPI engine (`#![no_std]`).
//!
//! Hardware-specific pieces kept here:
//! - [`IntelAux`]: bridges `sex_display_mst::DpcdAux` onto [`crate::aux`] DPCD over GMBUS/AUX MMIO.
//! - [`send_act`]: asserts `DP_TP_CTL_FORCE_ACT` (`1 << 25`) and polls `DP_TP_STATUS_ACT_SENT` (`1 << 24`).
//! - [`MstPortStateMachine`]: drives port hot-plug probing, per-sink EDID timing negotiation
//!   with bandwidth fallback (`select_mode_with_fallback`), VCPI allocation, and ACT triggers.

pub use sex_display_mst::{
    check_mode_bandwidth, dp_msg_data_crc8, dp_msg_header_crc4, dpcd, pbn_for_mode,
    required_vc_slots, select_mode_with_fallback, ConnStatusNotify, DpcdAux, LinkAddressReply,
    MstCap, MstError, MstMode, MstPortDesc, MstRad, PathResources, PeerDeviceType, PortMode,
    ReqId, VcpiEntry, MAX_MST_PORTS, MAX_MST_STREAMS, MAX_RAD_HOPS, STANDARD_FALLBACK_MODES,
    TOTAL_VC_SLOTS, USABLE_VC_SLOTS,
};

use crate::aux;
use crate::modeset;
use crate::regs;
use crate::{Error, Mmio};

/// `DP_TP_CTL` bit 25: Force ACT (Allocation Change Trigger) sequence on Gen12+ transcoder.
pub const DP_TP_CTL_FORCE_ACT: u32 = 1 << 25;
/// `DP_TP_STATUS` bit 24: Hardware finished transmitting ACT sequence.
pub const DP_TP_STATUS_ACT_SENT: u32 = 1 << 24;

fn map_err(e: MstError) -> Error {
    match e {
        MstError::BadArgument => Error::BadArgument,
        MstError::Timeout(r) => Error::Timeout(r),
        MstError::Garbled => Error::Garbled,
        MstError::Nak => Error::Nak,
        MstError::Defer => Error::Defer,
        MstError::NotSupported | MstError::Busy | MstError::BandwidthExceeded => Error::NotSupported,
    }
}

fn to_mst_err(e: Error) -> MstError {
    match e {
        Error::BadArgument => MstError::BadArgument,
        Error::Timeout(r) => MstError::Timeout(r),
        Error::Garbled => MstError::Garbled,
        Error::Nak => MstError::Nak,
        Error::Defer => MstError::Defer,
        Error::NotSupported => MstError::NotSupported,
    }
}

struct IntelAux<'a, M: Mmio> {
    m: &'a mut M,
    port: u32,
}

impl<M: Mmio> DpcdAux for IntelAux<'_, M> {
    fn dpcd_read(&mut self, addr: u32, buf: &mut [u8]) -> Result<(), MstError> {
        aux::dpcd_read(self.m, self.port, addr, buf).map_err(to_mst_err)
    }

    fn dpcd_write(&mut self, addr: u32, data: &[u8]) -> Result<(), MstError> {
        aux::dpcd_write(self.m, self.port, addr, data).map_err(to_mst_err)
    }
}

pub fn encode_sideband_packet(
    rad: MstRad,
    broadcast: bool,
    path_msg: bool,
    seqno: u8,
    body: &[u8],
    out: &mut [u8; 64],
) -> Result<usize, Error> {
    sex_display_mst::encode_sideband_packet(rad, broadcast, path_msg, seqno, body, out).map_err(map_err)
}

pub fn decode_sideband_chunk(
    pkt: &[u8],
    payload_out: &mut [u8; 48],
) -> Result<(bool, bool, usize), Error> {
    sex_display_mst::decode_sideband_chunk(pkt, payload_out).map_err(map_err)
}

pub fn decode_sideband_packet(
    pkt: &[u8],
    payload_out: &mut [u8; 48],
) -> Result<(u8, usize), Error> {
    sex_display_mst::decode_sideband_packet(pkt, payload_out).map_err(map_err)
}

pub fn read_mst_cap(m: &mut impl Mmio, port: u32) -> Result<MstCap, Error> {
    sex_display_mst::read_mst_cap(&mut IntelAux { m, port }).map_err(map_err)
}

pub fn set_mst_ctrl(m: &mut impl Mmio, port: u32, enable: bool) -> Result<(), Error> {
    sex_display_mst::set_mst_ctrl(&mut IntelAux { m, port }, enable).map_err(map_err)
}

pub fn link_address(
    m: &mut impl Mmio,
    port: u32,
    rad: MstRad,
    seqno: u8,
) -> Result<LinkAddressReply, Error> {
    sex_display_mst::link_address(&mut IntelAux { m, port }, rad, seqno).map_err(map_err)
}

pub fn enum_path_resources(
    m: &mut impl Mmio,
    port: u32,
    rad: MstRad,
    port_number: u8,
    seqno: u8,
) -> Result<PathResources, Error> {
    sex_display_mst::enum_path_resources(&mut IntelAux { m, port }, rad, port_number, seqno)
        .map_err(map_err)
}

pub fn allocate_payload(
    m: &mut impl Mmio,
    port: u32,
    rad: MstRad,
    port_number: u8,
    vc_id: u8,
    pbn: u16,
    num_sdp_streams: u8,
    seqno: u8,
) -> Result<(), Error> {
    sex_display_mst::allocate_payload(
        &mut IntelAux { m, port },
        rad,
        port_number,
        vc_id,
        pbn,
        num_sdp_streams,
        seqno,
    )
    .map_err(map_err)
}

pub fn clear_payload_id_table(m: &mut impl Mmio, port: u32, seqno: u8) -> Result<(), Error> {
    sex_display_mst::clear_payload_id_table(&mut IntelAux { m, port }, seqno).map_err(map_err)
}

pub fn remote_i2c_read_edid(
    m: &mut impl Mmio,
    port: u32,
    rad: MstRad,
    port_number: u8,
    out: &mut [u8; 256],
    seqno: &mut u8,
) -> Result<usize, Error> {
    sex_display_mst::remote_i2c_read_edid(&mut IntelAux { m, port }, rad, port_number, out, seqno)
        .map_err(map_err)
}

pub fn poll_connection_status_notify(
    m: &mut impl Mmio,
    port: u32,
) -> Result<Option<ConnStatusNotify>, Error> {
    sex_display_mst::poll_connection_status_notify(&mut IntelAux { m, port }).map_err(map_err)
}

/// Triggers an Allocation Change Trigger (ACT) sequence on Tiger Lake transcoder `trans`
/// and waits for `DP_TP_STATUS_ACT_SENT`.
pub fn send_act(m: &mut impl Mmio, trans: u32, budget: u32) -> Result<(), Error> {
    m.modify(modeset::dp_tp_ctl(trans), 0, DP_TP_CTL_FORCE_ACT);
    let mut sent = false;
    for _ in 0..budget.max(1) {
        if (m.read(modeset::dp_tp_status(trans)) & DP_TP_STATUS_ACT_SENT) != 0 {
            sent = true;
            break;
        }
    }
    m.modify(modeset::dp_tp_ctl(trans), DP_TP_CTL_FORCE_ACT, 0);
    if !sent {
        return Err(Error::Timeout(modeset::dp_tp_status(trans)));
    }
    Ok(())
}

/// Thin Intel wrapper around the shared [`sex_display_mst::VcpiTable`].
#[derive(Clone, Copy, Debug)]
pub struct VcpiTable(pub sex_display_mst::VcpiTable);

impl Default for VcpiTable {
    fn default() -> Self {
        Self::new()
    }
}

impl VcpiTable {
    pub const fn new() -> Self {
        Self(sex_display_mst::VcpiTable::new())
    }

    pub fn used_slots(&self) -> u8 {
        self.0.used_slots()
    }

    pub fn free_slots(&self) -> u8 {
        self.0.free_slots()
    }

    pub fn active_count(&self) -> usize {
        self.0.active_count()
    }

    pub fn entries(&self) -> impl Iterator<Item = &VcpiEntry> {
        self.0.entries()
    }

    pub fn allocate(
        &mut self,
        m: &mut impl Mmio,
        port: u32,
        rad: MstRad,
        port_number: u8,
        pbn: u16,
        slot_count: u8,
        pipe: Option<u32>,
    ) -> Result<VcpiEntry, Error> {
        self.0
            .allocate(&mut IntelAux { m, port }, rad, port_number, pbn, slot_count, pipe)
            .map_err(map_err)
    }

    pub fn allocate_mode(
        &mut self,
        m: &mut impl Mmio,
        port: u32,
        rad: MstRad,
        port_number: u8,
        pbn: u16,
        slot_count: u8,
        pipe: Option<u32>,
        mode: MstMode,
    ) -> Result<VcpiEntry, Error> {
        self.0
            .allocate_mode(
                &mut IntelAux { m, port },
                rad,
                port_number,
                pbn,
                slot_count,
                pipe,
                mode,
            )
            .map_err(map_err)
    }

    pub fn deallocate(&mut self, m: &mut impl Mmio, port: u32, vc_id: u8) -> Result<VcpiEntry, Error> {
        self.0.deallocate(&mut IntelAux { m, port }, vc_id).map_err(map_err)
    }

    pub fn clear_all(&mut self, m: &mut impl Mmio, port: u32) -> Result<(), Error> {
        self.0.clear_all(&mut IntelAux { m, port }).map_err(map_err)
    }
}

/// Per-connector DP-MST hot-plug & VCPI state machine.
/// Guarantees zero orphaned pipelines and zero leaked VCPI slots across 20+ plug/unplug cycles.
pub struct MstPortStateMachine {
    pub port: u32,
    pub mode: PortMode,
    pub link_rate_khz: u32,
    pub lanes: u8,
    pub vcpi: VcpiTable,
    pub allocated_pipes: [bool; regs::PIPES as usize],
    master_trans: Option<u32>,
    seqno: u8,
    pub hotplug_cycles: u32,
    pub fallback_events: u32,
    pub refused_events: u32,
}

impl MstPortStateMachine {
    pub const fn new(port: u32) -> Self {
        Self {
            port,
            mode: PortMode::Disconnected,
            link_rate_khz: 540_000,
            lanes: 4,
            vcpi: VcpiTable::new(),
            allocated_pipes: [false; regs::PIPES as usize],
            master_trans: None,
            seqno: 0,
            hotplug_cycles: 0,
            fallback_events: 0,
            refused_events: 0,
        }
    }

    pub fn orphaned_pipes(&self) -> usize {
        let pipe_count = self.allocated_pipes.iter().filter(|&&used| used).count();
        if self.mode == PortMode::Disconnected {
            pipe_count
        } else {
            pipe_count.saturating_sub(self.vcpi.active_count())
        }
    }

    fn next_seq(&mut self) -> u8 {
        let s = self.seqno & 0x01;
        self.seqno ^= 1;
        s
    }

    /// Probes a newly plugged port: verifies `MSTM_CAP`, enables `MSTM_CTRL`, runs `LINK_ADDRESS`,
    /// reads each sink's EDID (`REMOTE_I2C_READ`), validates PBN & MTP slots (refusing over-budget
    /// modes and falling back to a lower mode when needed), allocates VCPI + `ALLOCATE_PAYLOAD`,
    /// and triggers Tiger Lake `send_act()`.
    pub fn on_plug(
        &mut self,
        m: &mut impl Mmio,
        link_rate_khz: u32,
        lanes: u8,
        avail_pipes: &[u32],
        fallback_pixel_khz: u32,
    ) -> Result<usize, Error> {
        if self.mode != PortMode::Disconnected {
            self.on_unplug(m);
        }
        self.link_rate_khz = link_rate_khz;
        self.lanes = lanes;
        self.hotplug_cycles = self.hotplug_cycles.saturating_add(1);

        let cap = read_mst_cap(m, self.port)?;
        if !cap.mst_capable {
            self.mode = PortMode::Sst;
            return Ok(0);
        }

        set_mst_ctrl(m, self.port, true)?;
        let _ = clear_payload_id_table(m, self.port, self.next_seq());
        let _ = self.vcpi.clear_all(m, self.port);

        let reply = link_address(m, self.port, MstRad::ROOT, self.next_seq())?;
        self.mode = PortMode::Mst;

        let fallback_mode = MstMode {
            width: 1920,
            height: 1080,
            refresh_mhz: 60_000,
            pixel_khz: fallback_pixel_khz,
        };

        let mut lit = 0usize;
        for desc in reply.ports[..reply.port_count].iter() {
            if desc.input_port || !desc.ddps || !desc.peer_device_type.is_sink() {
                continue;
            }
            if lit >= avail_pipes.len() || lit >= MAX_MST_STREAMS {
                break;
            }
            let pipe = avail_pipes[lit];
            if (pipe as usize) >= self.allocated_pipes.len() || self.allocated_pipes[pipe as usize] {
                continue;
            }
            let rad = MstRad::from_hops(&[desc.port_number]).unwrap_or(MstRad::ROOT);
            let res = enum_path_resources(m, self.port, MstRad::ROOT, desc.port_number, self.next_seq())?;

            let mut edid = [0u8; 256];
            let mut seq = self.next_seq();
            let mut edid_modes = [MstMode::EMPTY; 4];
            let mut mode_count = 0usize;
            if let Ok(len) = remote_i2c_read_edid(m, self.port, MstRad::ROOT, desc.port_number, &mut edid, &mut seq) {
                let mut timings = [crate::timing::Timing::default(); 4];
                let tc = crate::timing::edid_timings(&edid[..len], &mut timings);
                for t in timings[..tc].iter() {
                    if t.clock_khz > 0 && mode_count < edid_modes.len() {
                        edid_modes[mode_count] = MstMode {
                            width: t.h[0],
                            height: t.v[0],
                            refresh_mhz: t.refresh_mhz().max(60_000),
                            pixel_khz: t.clock_khz,
                        };
                        mode_count += 1;
                    }
                }
            }

            let Ok((chosen_mode, pbn, slots, fell_back)) = select_mode_with_fallback(
                &edid_modes[..mode_count],
                fallback_mode,
                modeset::BPP_8BPC,
                res.avail_pbn,
                self.vcpi.free_slots(),
                link_rate_khz,
                lanes,
            ) else {
                self.refused_events = self.refused_events.saturating_add(1);
                continue;
            };
            if fell_back {
                self.fallback_events = self.fallback_events.saturating_add(1);
            }

            let entry = self.vcpi.allocate_mode(
                m,
                self.port,
                rad,
                desc.port_number,
                pbn,
                slots,
                Some(pipe),
                chosen_mode,
            )?;
            if let Err(e) = allocate_payload(
                m,
                self.port,
                MstRad::ROOT,
                desc.port_number,
                entry.vc_id,
                pbn,
                1,
                self.next_seq(),
            ) {
                let _ = self.vcpi.deallocate(m, self.port, entry.vc_id);
                return Err(e);
            }
            if self.master_trans.is_none() {
                self.master_trans = Some(pipe);
            }
            self.allocated_pipes[pipe as usize] = true;
            lit += 1;
        }
        if lit > 0 {
            if let Some(trans) = self.master_trans {
                let _ = send_act(m, trans, 64);
            }
        }
        Ok(lit)
    }

    pub fn on_sink_unplug(&mut self, m: &mut impl Mmio, port_number: u8) -> Result<Option<u32>, Error> {
        let target = self.vcpi.entries().find(|e| e.port_number == port_number).copied();
        let Some(entry) = target else {
            return Ok(None);
        };
        let _ = allocate_payload(
            m,
            self.port,
            MstRad::ROOT,
            entry.port_number,
            entry.vc_id,
            0,
            0,
            self.next_seq(),
        );
        self.vcpi.deallocate(m, self.port, entry.vc_id)?;
        if let Some(trans) = self.master_trans {
            let _ = send_act(m, trans, 64);
        }
        if let Some(p) = entry.pipe {
            if (p as usize) < self.allocated_pipes.len() {
                self.allocated_pipes[p as usize] = false;
            }
        }
        Ok(entry.pipe)
    }

    pub fn on_unplug(&mut self, m: &mut impl Mmio) {
        if self.mode == PortMode::Mst {
            let mut ids = [(0u8, 0u8); MAX_MST_STREAMS];
            let mut n = 0usize;
            for entry in self.vcpi.entries() {
                if n < ids.len() {
                    ids[n] = (entry.port_number, entry.vc_id);
                    n += 1;
                }
            }
            for (port_num, vc_id) in ids[..n].iter().copied() {
                let _ = allocate_payload(m, self.port, MstRad::ROOT, port_num, vc_id, 0, 0, self.next_seq());
            }
            let _ = clear_payload_id_table(m, self.port, self.next_seq());
            let _ = self.vcpi.clear_all(m, self.port);
            if let Some(trans) = self.master_trans {
                let _ = send_act(m, trans, 64);
            }
            let _ = set_mst_ctrl(m, self.port, false);
        }
        self.allocated_pipes = [false; regs::PIPES as usize];
        self.master_trans = None;
        self.mode = PortMode::Disconnected;
    }
}
