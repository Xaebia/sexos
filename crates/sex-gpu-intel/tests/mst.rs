// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Host tests for Intel DisplayPort 1.4/2.1 MST Hub, Sideband Messaging,
//! VCPI Slot Allocator, ACT trigger, and 25x Hot-Plug Soak (zero leaks).

use std::collections::{HashMap, VecDeque};
use sex_gpu_intel::mst::{
    self, check_mode_bandwidth, dpcd, clear_payload_id_table, decode_sideband_packet,
    dp_msg_data_crc8, dp_msg_header_crc4, encode_sideband_packet, enum_path_resources,
    link_address, pbn_for_mode, poll_connection_status_notify, read_mst_cap,
    remote_i2c_read_edid, required_vc_slots, send_act, set_mst_ctrl, MstError, MstPortStateMachine,
    MstRad, PeerDeviceType, PortMode, ReqId,
};
use sex_gpu_intel::regs::*;
use sex_gpu_intel::{aux, modeset, Error, Mmio};

fn make_edid(pixel_khz: u32, h: u16, v: u16, ext_blocks: u8) -> [u8; 256] {
    let mut e = [0u8; 256];
    e[0..8].copy_from_slice(&[0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x00]);
    let clk10 = (pixel_khz / 10) as u16;
    e[54..56].copy_from_slice(&clk10.to_le_bytes());
    let h_blank = 160u16;
    let v_blank = 45u16;
    e[56] = (h & 0xFF) as u8;
    e[57] = (h_blank & 0xFF) as u8;
    e[58] = (((h >> 8) & 0x0F) << 4 | ((h_blank >> 8) & 0x0F)) as u8;
    e[59] = (v & 0xFF) as u8;
    e[60] = (v_blank & 0xFF) as u8;
    e[61] = (((v >> 8) & 0x0F) << 4 | ((v_blank >> 8) & 0x0F)) as u8;
    e[126] = ext_blocks;
    e[127] = 0u8.wrapping_sub(e[0..127].iter().fold(0u8, |a, &b| a.wrapping_add(b)));
    if ext_blocks > 0 {
        e[128] = 0x02;
        e[255] = 0u8.wrapping_sub(e[128..255].iter().fold(0u8, |a, &b| a.wrapping_add(b)));
    }
    e
}

fn encode_chunk(sot: bool, eot: bool, body: &[u8]) -> Vec<u8> {
    let mut pkt = vec![0u8; 4 + body.len()];
    pkt[0] = 0x10; // LCT=1, LCR=0
    pkt[1] = ((body.len() + 1) as u8) & 0x3F;
    let seq = ((sot as u8) << 7) | ((eot as u8) << 6);
    pkt[2] = seq;
    let crc4 = dp_msg_header_crc4(&pkt[..3], 5);
    pkt[2] = seq | (crc4 & 0x0F);
    pkt[3..3 + body.len()].copy_from_slice(body);
    pkt[3 + body.len()] = dp_msg_data_crc8(body);
    pkt
}

struct MstHubSim {
    regs: HashMap<u32, u32>,
    dpcd: [u8; 0x2000],
    output_ports: Vec<u8>,
    sink_edids: HashMap<u8, [u8; 256]>,
    sink_pbn: HashMap<u8, u16>,
    sink_present: HashMap<u8, bool>,
    allocated_payloads: HashMap<u8, (u8, u16)>,
    clear_table_calls: u32,
    act_triggers: u32,
    down_req_buf: [u8; 64],
    down_req_written: usize,
    down_rep_queue: VecDeque<Vec<u8>>,
}

impl MstHubSim {
    fn new(mst_capable: bool) -> Self {
        let mut s = Self {
            regs: HashMap::new(),
            dpcd: [0u8; 0x2000],
            output_ports: vec![1, 2],
            sink_edids: HashMap::new(),
            sink_pbn: HashMap::new(),
            sink_present: HashMap::new(),
            allocated_payloads: HashMap::new(),
            clear_table_calls: 0,
            act_triggers: 0,
            down_req_buf: [0u8; 64],
            down_req_written: 0,
            down_rep_queue: VecDeque::new(),
        };
        s.dpcd[dpcd::MSTM_CAP as usize] = if mst_capable { dpcd::MST_CAP_BIT } else { 0 };
        s
    }

    fn attach_sink(&mut self, port_num: u8, avail_pbn: u16, edid: [u8; 256]) {
        self.sink_present.insert(port_num, true);
        self.sink_pbn.insert(port_num, avail_pbn);
        self.sink_edids.insert(port_num, edid);
    }

    fn detach_sink(&mut self, port_num: u8) {
        self.sink_present.insert(port_num, false);
        // Queue UP_REQ CONNECTION_STATUS_NOTIFY on port unplug.
        let mut body = [0u8; 19];
        body[0] = ReqId::ConnectionStatusNotify as u8;
        body[1] = (port_num & 0x0F) << 4;
        body[2..18].copy_from_slice(&[0xAA; 16]);
        body[18] = 3; // PeerDeviceType::SstSink, ddps = 0
        let mut pkt = [0u8; 64];
        let n = encode_sideband_packet(MstRad::ROOT, false, false, 0, &body, &mut pkt).unwrap();
        self.dpcd[dpcd::UP_REQ as usize..dpcd::UP_REQ as usize + n].copy_from_slice(&pkt[..n]);
        self.dpcd[dpcd::DEVICE_SERVICE_IRQ_VECTOR as usize] |= dpcd::UP_REQ_MSG_RDY;
    }

    fn stage_next_down_rep(&mut self) {
        if let Some(pkt) = self.down_rep_queue.pop_front() {
            self.dpcd[dpcd::DOWN_REP as usize..dpcd::DOWN_REP as usize + pkt.len()].copy_from_slice(&pkt);
            self.dpcd[dpcd::DEVICE_SERVICE_IRQ_VECTOR as usize] |= dpcd::DOWN_REP_MSG_RDY;
        }
    }

    fn handle_down_req(&mut self) {
        let mut body = [0u8; 48];
        let pkt = &self.down_req_buf[..self.down_req_written];
        let Ok((req_id, len)) = decode_sideband_packet(pkt, &mut body) else {
            return;
        };
        let mut reply = [0u8; 256];
        let reply_len = match req_id {
            x if x == ReqId::LinkAddress as u8 => {
                reply[0] = ReqId::LinkAddress as u8;
                reply[1..17].copy_from_slice(&[0x11; 16]); // branch GUID
                let mut off = 18usize;
                // Port 0: input port (2 bytes)
                reply[off] = 0x80 | (1 << 4) | 0;
                reply[off + 1] = 0xC0;
                off += 2;
                let mut count = 1u8;
                let ports = self.output_ports.clone();
                for p in ports {
                    let present = *self.sink_present.get(&p).unwrap_or(&false);
                    let peer = if present { 3u8 } else { 0u8 };
                    reply[off] = (peer << 4) | (p & 0x0F);
                    reply[off + 1] = if present { 0x40 } else { 0x00 };
                    off += 2;
                    if present {
                        // DP 1.4 Table 2-151: inline 16B Peer GUID present when !input && peer!=0 && ddps==1.
                        reply[off..off + 16].copy_from_slice(&[0xA0 + p; 16]);
                        off += 16;
                    }
                    reply[off] = 0x14; // DPCD 1.4
                    reply[off + 1] = 0x10; // 1 SDP stream
                    off += 2;
                    count += 1;
                }
                reply[17] = count;
                off
            }
            x if x == ReqId::EnumPathResources as u8 && len >= 2 => {
                let p = body[1] & 0x0F;
                let avail = *self.sink_pbn.get(&p).unwrap_or(&0);
                reply[0] = ReqId::EnumPathResources as u8;
                reply[1] = p;
                reply[2..4].copy_from_slice(&avail.to_be_bytes());
                reply[4..6].copy_from_slice(&avail.to_be_bytes());
                6
            }
            x if x == ReqId::AllocatePayload as u8 && len >= 5 => {
                let p = (body[1] >> 4) & 0x0F;
                let vc_id = body[2] & 0x7F;
                let pbn = u16::from_be_bytes([body[3], body[4]]);
                if pbn == 0 {
                    self.allocated_payloads.remove(&p);
                } else {
                    self.allocated_payloads.insert(p, (vc_id, pbn));
                }
                reply[0] = ReqId::AllocatePayload as u8;
                reply[1] = p;
                2
            }
            x if x == ReqId::ClearPayloadIdTable as u8 => {
                self.allocated_payloads.clear();
                self.clear_table_calls += 1;
                reply[0] = ReqId::ClearPayloadIdTable as u8;
                1
            }
            x if x == ReqId::RemoteI2cRead as u8 && len >= 7 => {
                let p = (body[1] >> 4) & 0x0F;
                let off = body[4] as usize;
                let n = (body[6] as usize).min(16);
                reply[0] = ReqId::RemoteI2cRead as u8;
                reply[1] = p;
                reply[2] = n as u8;
                let edid = self.sink_edids.get(&p).copied().unwrap_or([0u8; 256]);
                reply[3..3 + n].copy_from_slice(&edid[off..off + n]);
                3 + n
            }
            _ => {
                reply[0] = req_id | 0x80;
                18
            }
        };

        self.down_rep_queue.clear();
        let chunks: Vec<&[u8]> = reply[..reply_len].chunks(48).collect();
        for (i, ch) in chunks.iter().enumerate() {
            self.down_rep_queue.push_back(encode_chunk(i == 0, i + 1 == chunks.len(), ch));
        }
        self.stage_next_down_rep();
        self.down_req_written = 0;
    }

    fn aux(&mut self, port: u32, ctl: u32) {
        let n = ((ctl & AUX_SIZE_MASK) >> AUX_SIZE_SHIFT) as usize;
        let mut msg = [0u8; 20];
        for i in 0..5 {
            aux::unpack(*self.regs.get(&aux_data(port, i)).unwrap_or(&0), &mut msg[i as usize * 4..i as usize * 4 + 4]);
        }
        let cmd = msg[0] >> 4;
        let addr = ((msg[0] & 0xF) as usize) << 16 | (msg[1] as usize) << 8 | msg[2] as usize;
        let len = if n > 3 { msg[3] as usize + 1 } else { 0 };
        let mut reply = vec![0u8];
        match cmd {
            aux::NATIVE_READ => reply.extend_from_slice(&self.dpcd[addr..addr + len]),
            aux::NATIVE_WRITE => {
                let data = &msg[4..4 + len];
                if addr == dpcd::DEVICE_SERVICE_IRQ_VECTOR as usize {
                    self.dpcd[addr] &= !data[0];
                    if (data[0] & dpcd::DOWN_REP_MSG_RDY) != 0 {
                        self.stage_next_down_rep();
                    }
                } else {
                    self.dpcd[addr..addr + len].copy_from_slice(data);
                    if addr == dpcd::PAYLOAD_ALLOCATE_SET as usize && len == 3 {
                        self.dpcd[dpcd::PAYLOAD_TABLE_UPDATE_STATUS as usize] |= dpcd::PAYLOAD_TABLE_UPDATED;
                    } else if addr == dpcd::PAYLOAD_TABLE_UPDATE_STATUS as usize {
                        self.dpcd[addr] &= !data[0];
                    } else if addr >= dpcd::DOWN_REQ as usize && addr < dpcd::DOWN_REQ as usize + 48 {
                        let rel = addr - dpcd::DOWN_REQ as usize;
                        self.down_req_buf[rel..rel + len].copy_from_slice(data);
                        self.down_req_written = self.down_req_written.max(rel + len);
                        let hdr_lct = (self.down_req_buf[0] >> 4) & 0x0F;
                        let rad_bytes = (hdr_lct.saturating_sub(1) as usize).div_ceil(2);
                        let expected_total = 3 + rad_bytes + (self.down_req_buf[1 + rad_bytes] & 0x3F) as usize;
                        if self.down_req_written >= expected_total {
                            self.handle_down_req();
                        }
                    }
                }
            }
            _ => reply[0] = 0x10,
        }
        for (i, c) in reply.chunks(4).enumerate() {
            self.regs.insert(aux_data(port, i as u32), aux::pack(c));
        }
        self.regs.insert(aux_ctl(port), AUX_DONE | (reply.len() as u32) << AUX_SIZE_SHIFT);
    }
}

impl Mmio for MstHubSim {
    fn read(&mut self, offset: u32) -> u32 {
        *self.regs.get(&offset).unwrap_or(&0)
    }
    fn write(&mut self, offset: u32, value: u32) {
        if offset == aux_ctl(3) && (value & AUX_SEND_BUSY) != 0 {
            self.aux(3, value);
            return;
        }
        if offset == modeset::dp_tp_ctl(1) && (value & mst::DP_TP_CTL_FORCE_ACT) != 0 {
            self.act_triggers += 1;
            self.regs.insert(modeset::dp_tp_status(1), mst::DP_TP_STATUS_ACT_SENT);
        }
        self.regs.insert(offset, value);
    }
}

#[test]
fn sideband_crc_and_packet_roundtrip() {
    let rad = MstRad::from_hops(&[1, 2, 3]).unwrap();
    let body = [ReqId::EnumPathResources as u8, 2];
    let mut pkt = [0u8; 64];
    let n = encode_sideband_packet(rad, false, true, 1, &body, &mut pkt).unwrap();
    assert!(n >= 7);
    let mut out = [0u8; 48];
    let (id, olen) = decode_sideband_packet(&pkt[..n], &mut out).unwrap();
    assert_eq!(id, ReqId::EnumPathResources as u8);
    assert_eq!(&out[..olen], &body);
    // Corrupt body CRC -> Garbled.
    pkt[n - 1] ^= 0x55;
    assert_eq!(decode_sideband_packet(&pkt[..n], &mut out), Err(Error::Garbled));
    assert_ne!(dp_msg_header_crc4(&[0x10, 0x02, 0xC0], 5), 0xFF);
    assert_ne!(dp_msg_data_crc8(&[1, 2, 3]), 0);
}

#[test]
fn mst_probe_edid_vcpi_act_and_partial_unplug() {
    let mut sim = MstHubSim::new(true);
    let mut edid1 = [0u8; 256];
    edid1[0..8].copy_from_slice(&[0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x00]);
    edid1[126] = 0; // 128-byte base EDID
    let mut edid2 = [0u8; 256];
    edid2[0..8].copy_from_slice(&[0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x00]);
    edid2[126] = 1; // 256-byte EDID with CTA extension
    edid2[128] = 0x02;

    sim.attach_sink(1, 2000, edid1);
    sim.attach_sink(2, 2000, edid2);

    let cap = read_mst_cap(&mut sim, 3).unwrap();
    assert!(cap.mst_capable);
    set_mst_ctrl(&mut sim, 3, true).unwrap();

    let la = link_address(&mut sim, 3, MstRad::ROOT, 0).unwrap();
    assert_eq!(la.port_count, 3);
    assert!(la.ports[1].ddps && la.ports[2].ddps);

    let res = enum_path_resources(&mut sim, 3, MstRad::ROOT, 1, 1).unwrap();
    assert_eq!(res.avail_pbn, 2000);

    let mut read_edid2 = [0u8; 256];
    let mut seq = 0;
    let len = remote_i2c_read_edid(&mut sim, 3, MstRad::ROOT, 2, &mut read_edid2, &mut seq).unwrap();
    assert_eq!(len, 256);
    assert_eq!(&read_edid2[..8], &edid2[..8]);
    assert_eq!(read_edid2[128], 0x02);

    let mut sm = MstPortStateMachine::new(3);
    let lit = sm.on_plug(&mut sim, 540_000, 4, &[1, 2, 3], 148_500).unwrap();
    assert_eq!(lit, 2);
    assert_eq!(sm.mode, PortMode::Mst);
    assert_eq!(sm.vcpi.active_count(), 2);
    assert_eq!(sm.orphaned_pipes(), 0);
    assert_eq!(sim.act_triggers, 1, "on_plug must trigger runtime DP_TP_CTL ACT");
    let pbn = pbn_for_mode(148_500, 24);
    let expected_slots = required_vc_slots(pbn, 540_000, 4).unwrap();
    assert_eq!(sm.vcpi.used_slots(), expected_slots * 2);

    send_act(&mut sim, 1, 16).unwrap();
    assert_eq!(sim.act_triggers, 2);

    // Partial downstream unplug on port 1 via CONNECTION_STATUS_NOTIFY
    sim.detach_sink(1);
    let csn = poll_connection_status_notify(&mut sim, 3).unwrap().unwrap();
    assert_eq!(csn.port_number, 1);
    assert!(!csn.ddps);
    let freed_pipe = sm.on_sink_unplug(&mut sim, csn.port_number).unwrap();
    assert_eq!(freed_pipe, Some(1));
    assert_eq!(sim.act_triggers, 3, "on_sink_unplug must trigger runtime DP_TP_CTL ACT");
    assert_eq!(sm.vcpi.active_count(), 1);
    assert_eq!(sm.vcpi.used_slots(), expected_slots);
    assert_eq!(sm.orphaned_pipes(), 0);

    // Unplug root MST hub -> zero leaked allocations & zero orphaned pipelines
    sm.on_unplug(&mut sim);
    assert_eq!(sim.act_triggers, 4, "on_unplug must trigger runtime DP_TP_CTL ACT");
    assert_eq!(sm.mode, PortMode::Disconnected);
    assert_eq!(sm.vcpi.active_count(), 0);
    assert_eq!(sm.vcpi.used_slots(), 0);
    assert_eq!(sm.orphaned_pipes(), 0);
    assert!(sim.allocated_payloads.is_empty());
}

#[test]
fn four_port_hub_peer_guid_and_multipacket_edid_dotclock() {
    let mut sim = MstHubSim::new(true);
    sim.output_ports = vec![1, 2, 3, 4];
    // Ports 1 and 3 connected with distinct EDID pixel clocks; ports 2 and 4 unconnected (ddps=0, no Peer GUID).
    let edid_1440p = make_edid(241_500, 2560, 1440, 0);
    let edid_1080p = make_edid(148_500, 1920, 1080, 0);
    sim.attach_sink(1, 2500, edid_1440p);
    sim.attach_sink(3, 2500, edid_1080p);

    // LINK_ADDRESS is 18 + 2 + 20 + 4 + 20 + 4 = 68 bytes (>48B), requiring SOT/EOT multi-packet reassembly.
    let la = link_address(&mut sim, 3, MstRad::ROOT, 0).unwrap();
    assert_eq!(la.port_count, 5);
    assert!(la.ports[0].input_port);
    assert!(la.ports[1].ddps && la.ports[1].peer_device_type == PeerDeviceType::SstSink);
    assert!(!la.ports[2].ddps && la.ports[2].peer_device_type == PeerDeviceType::None);
    assert!(la.ports[3].ddps && la.ports[3].peer_device_type == PeerDeviceType::SstSink);
    assert!(!la.ports[4].ddps && la.ports[4].peer_device_type == PeerDeviceType::None);

    let mut sm = MstPortStateMachine::new(3);
    // Fallback pixel_khz = 74_250 MUST NOT override real EDID pixel clocks (241_500 / 148_500).
    let lit = sm.on_plug(&mut sim, 540_000, 4, &[1, 2, 3], 74_250).unwrap();
    assert_eq!(lit, 2);
    assert_eq!(sim.act_triggers, 1);
    let slots_1440p = required_vc_slots(pbn_for_mode(241_500, 24), 540_000, 4).unwrap();
    let slots_1080p = required_vc_slots(pbn_for_mode(148_500, 24), 540_000, 4).unwrap();
    assert_eq!(sm.vcpi.used_slots(), slots_1440p + slots_1080p);
    sm.on_unplug(&mut sim);
    assert_eq!(sim.act_triggers, 2);
    assert_eq!(sm.vcpi.used_slots(), 0);
}

#[test]
fn soak_25_hotplug_cycles_zero_leaks_and_sst_fallback() {
    let mut sim = MstHubSim::new(true);
    let edid = [0u8; 256];
    let mut sm = MstPortStateMachine::new(3);

    for cycle in 0..25u32 {
        // Alternate single sink, dual sink, and SST fallback cycles.
        if cycle % 5 == 4 {
            sim.dpcd[dpcd::MSTM_CAP as usize] = 0; // SST monitor
            let lit = sm.on_plug(&mut sim, 270_000, 4, &[1, 2], 148_500).unwrap();
            assert_eq!(lit, 0);
            assert_eq!(sm.mode, PortMode::Sst);
        } else {
            sim.dpcd[dpcd::MSTM_CAP as usize] = dpcd::MST_CAP_BIT;
            sim.attach_sink(1, 2500, edid);
            if cycle % 2 == 0 {
                sim.attach_sink(2, 2500, edid);
            } else {
                sim.sink_present.insert(2, false);
            }
            let lit = sm.on_plug(&mut sim, 810_000, 4, &[1, 2, 3], 148_500).unwrap();
            assert_eq!(lit, if cycle % 2 == 0 { 2 } else { 1 });
            assert_eq!(sm.mode, PortMode::Mst);
            assert_eq!(sm.orphaned_pipes(), 0);
            assert!(sm.vcpi.used_slots() > 0);
            if cycle % 2 == 0 {
                let _ = sm.on_sink_unplug(&mut sim, 1).unwrap();
                assert_eq!(sm.vcpi.active_count(), 1);
                assert_eq!(sm.orphaned_pipes(), 0);
            }
        }
        sm.on_unplug(&mut sim);
        assert_eq!(sm.mode, PortMode::Disconnected);
        assert_eq!(sm.vcpi.used_slots(), 0);
        assert_eq!(sm.vcpi.active_count(), 0);
        assert_eq!(sm.orphaned_pipes(), 0);
        assert!(sim.allocated_payloads.is_empty());
    }
    assert_eq!(sm.hotplug_cycles, 25);

    // Direct VCPI oversubscription test: link at RBR 1-lane cannot carry two 4K60 streams.
    assert!(required_vc_slots(pbn_for_mode(533_250, 24), 162_000, 1).is_none());
    let _ = clear_payload_id_table(&mut sim, 3, 0);
}

#[test]
fn two_4k60_monitors_on_hbr2_x4_refuses_oversub_and_falls_back() {
    let mut sim = MstHubSim::new(true);
    // Two 4K60 (3840x2160@60, 533_250 kHz CVT-RB) sinks plugged into an HBR2 x4 (540_000 x 4) hub.
    // Sink 1 consumes 47 / 63 slots (1908 PBN), leaving 16 free slots.
    // Sink 2's 4K60 (47 slots) is refused cleanly by bandwidth check and falls back to 1920x1080@60 (14 slots).
    let edid_4k60 = make_edid(533_250, 3840, 2160, 0);
    sim.attach_sink(1, 2560, edid_4k60);
    sim.attach_sink(2, 2560, edid_4k60);

    // Direct bandwidth refusal check: 4K60 cannot fit in 16 remaining slots (no silent clamping).
    assert_eq!(
        check_mode_bandwidth(533_250, 24, 2560, 16, 540_000, 4),
        Err(MstError::BandwidthExceeded)
    );

    let mut sm = MstPortStateMachine::new(3);
    let lit = sm.on_plug(&mut sim, 540_000, 4, &[1, 2, 3], 148_500).unwrap();
    assert_eq!(lit, 2, "both monitors must light (no black screen on second 4K60)");
    assert_eq!(sm.fallback_events, 1);
    assert_eq!(sm.refused_events, 0);

    let entries: Vec<_> = sm.vcpi.entries().copied().collect();
    assert_eq!(entries.len(), 2);
    assert_eq!((entries[0].mode.width, entries[0].mode.height), (3840, 2160));
    assert_eq!(entries[0].slot_count, 47);
    assert_eq!((entries[1].mode.width, entries[1].mode.height), (1920, 1080));
    assert_eq!(entries[1].slot_count, 14);
    assert_eq!(sm.vcpi.used_slots(), 61);
    assert!(sm.vcpi.used_slots() <= 63);

    sm.on_unplug(&mut sim);
    assert_eq!(sm.vcpi.used_slots(), 0);
}
