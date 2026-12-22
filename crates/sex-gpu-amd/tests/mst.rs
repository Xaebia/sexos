// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Host tests for AMD DCN DisplayPort 1.4/2.1 MST Hub, Sideband Messaging,
//! DCN SAT Stream Allocation Table, VCPI Slot Allocator, and 25x Hot-Plug Soak.

use std::collections::{HashMap, VecDeque};
use sex_gpu_amd::dcn35;
use sex_gpu_amd::mst::{
    check_mode_bandwidth, dcn_sat, dpcd, clear_payload_id_table, decode_sideband_packet, dp_msg_data_crc8,
    dp_msg_header_crc4, encode_sideband_packet, link_address, pbn_for_mode,
    poll_connection_status_notify, program_dcn_sat, read_mst_cap, remote_i2c_read_edid,
    required_vc_slots, set_mst_ctrl, MstChannelStateMachine, MstError, MstRad, PeerDeviceType, PortMode,
    ReqId,
};
use sex_gpu_amd::regs::*;
use sex_gpu_amd::{aux, Mmio};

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

struct AmdMstSim {
    regs: HashMap<u32, u32>,
    dpcd: [u8; 0x2000],
    output_ports: Vec<u8>,
    sink_edids: HashMap<u8, [u8; 256]>,
    sink_pbn: HashMap<u8, u16>,
    sink_present: HashMap<u8, bool>,
    allocated_payloads: HashMap<u8, (u8, u16)>,
    tx: (Vec<u8>, Vec<u8>, usize),
    down_req_buf: [u8; 64],
    down_req_written: usize,
    down_rep_queue: VecDeque<Vec<u8>>,
    sat_updates: u32,
}

impl AmdMstSim {
    fn new(mst_capable: bool) -> Self {
        let mut s = Self {
            regs: HashMap::new(),
            dpcd: [0u8; 0x2000],
            output_ports: vec![1, 2],
            sink_edids: HashMap::new(),
            sink_pbn: HashMap::new(),
            sink_present: HashMap::new(),
            allocated_payloads: HashMap::new(),
            tx: (Vec::new(), Vec::new(), 0),
            down_req_buf: [0u8; 64],
            down_req_written: 0,
            down_rep_queue: VecDeque::new(),
            sat_updates: 0,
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
        let mut body = [0u8; 19];
        body[0] = ReqId::ConnectionStatusNotify as u8;
        body[1] = (port_num & 0x0F) << 4;
        body[2..18].copy_from_slice(&[0xBB; 16]);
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
        let Ok((req_id, len)) = decode_sideband_packet(pkt, &mut body) else { return };
        let mut reply = [0u8; 256];
        let reply_len = match req_id {
            x if x == ReqId::LinkAddress as u8 => {
                reply[0] = ReqId::LinkAddress as u8;
                reply[1..17].copy_from_slice(&[0x22; 16]);
                let mut off = 18usize;
                reply[off] = 0x80 | (1 << 4);
                reply[off + 1] = 0xC0;
                off += 2;
                let mut count = 1u8;
                let ports = self.output_ports.clone();
                for p in ports {
                    let present = *self.sink_present.get(&p).unwrap_or(&false);
                    let peer = if present { 3u8 } else { 0u8 };
                    reply[off] = (peer << 4) | p;
                    reply[off + 1] = if present { 0x40 } else { 0x00 };
                    off += 2;
                    if present {
                        // DP 1.4 Table 2-151: inline 16B Peer GUID present when !input && peer!=0 && ddps==1.
                        reply[off..off + 16].copy_from_slice(&[0xB0 + p; 16]);
                        off += 16;
                    }
                    reply[off] = 0x14;
                    reply[off + 1] = 0x10;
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

    fn run_aux(&mut self, ch: u32) {
        let req = self.tx.0.clone();
        let mut reply = Vec::new();
        let cmd = req[0] >> 4;
        let addr = ((req[0] as usize & 0xF) << 16) | ((req[1] as usize) << 8) | (req[2] as usize);
        let len = if req.len() > 3 { req[3] as usize + 1 } else { 0 };
        if cmd == aux::NATIVE_READ {
            reply.push(0);
            reply.extend_from_slice(&self.dpcd[addr..addr + len]);
        } else if cmd == aux::NATIVE_WRITE {
            let data = &req[4..4 + len];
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
            reply.push(0);
        }
        self.regs.insert(aux(ch, AUX_SW_STATUS), AUX_SW_DONE | (reply.len() as u32) << AUX_SW_REPLY_BYTE_COUNT_SHIFT);
        self.tx.1 = reply;
    }
}

fn channel_of(off: u32) -> Option<(u32, u32)> {
    let base = at(AUX_CONTROL);
    if off < base || off >= base + 6 * AUX_STRIDE * 4 { return None; }
    let rel = (off - base) / 4;
    Some((rel / AUX_STRIDE, AUX_CONTROL + rel % AUX_STRIDE))
}

impl Mmio for AmdMstSim {
    fn read(&mut self, off: u32) -> u32 {
        if let Some((_ch, reg)) = channel_of(off) {
            match reg {
                AUX_ARB_CONTROL => {
                    let v = *self.regs.get(&off).unwrap_or(&0) & !AUX_REG_RW_CNTL_STATUS_MASK;
                    let s = if v & AUX_SW_USE_AUX_REG_REQ != 0 { ARB_SW } else { 0 };
                    return v | (s << AUX_REG_RW_CNTL_STATUS_SHIFT);
                }
                AUX_SW_DATA => {
                    let b = *self.tx.1.get(self.tx.2).unwrap_or(&0);
                    self.tx.2 += 1;
                    return (b as u32) << AUX_SW_DATA_SHIFT;
                }
                _ => {}
            }
        }
        *self.regs.get(&off).unwrap_or(&0)
    }
    fn write(&mut self, off: u32, v: u32) {
        if off == dcn35::dig::at(1, dcn_sat::DP_MSE_SAT_UPDATE) && (v & dcn_sat::SAT_UPDATE_BIT) != 0 {
            self.sat_updates += 1;
            self.regs.insert(off, v & !dcn_sat::SAT_UPDATE_BIT);
            return;
        }
        if let Some((ch, reg)) = channel_of(off) {
            match reg {
                AUX_CONTROL => {
                    let done = if v & AUX_RESET != 0 { AUX_RESET_DONE } else { 0 };
                    self.regs.insert(off, (v & !AUX_RESET_DONE) | done);
                    return;
                }
                AUX_INTERRUPT_CONTROL if v & AUX_SW_DONE_ACK != 0 => {
                    self.regs.insert(aux(ch, AUX_SW_STATUS), 0);
                    return;
                }
                AUX_SW_DATA => {
                    if v & AUX_SW_AUTOINCREMENT_DISABLE != 0 {
                        if v & AUX_SW_DATA_RW != 0 {
                            self.tx.2 = 0;
                        } else {
                            self.tx.0.clear();
                            self.tx.0.push(((v & AUX_SW_DATA_MASK) >> AUX_SW_DATA_SHIFT) as u8);
                        }
                    } else {
                        self.tx.0.push(((v & AUX_SW_DATA_MASK) >> AUX_SW_DATA_SHIFT) as u8);
                    }
                    return;
                }
                AUX_SW_CONTROL => {
                    self.regs.insert(off, v & !AUX_SW_GO);
                    if v & AUX_SW_GO != 0 {
                        self.run_aux(ch);
                    }
                    return;
                }
                _ => {}
            }
        }
        self.regs.insert(off, v);
    }
}

#[test]
fn amd_mst_probe_sat_and_25_hotplug_soak() {
    let mut sim = AmdMstSim::new(true);
    let mut edid = [0u8; 256];
    edid[0..8].copy_from_slice(&[0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x00]);
    let mut sm = MstChannelStateMachine::new(1, 1);

    for cycle in 0..25u32 {
        sim.attach_sink(1, 2500, edid);
        if cycle % 2 == 0 {
            sim.attach_sink(2, 2500, edid);
        } else {
            sim.sink_present.insert(2, false);
        }
        let lit = sm.on_plug(&mut sim, 540_000, 4, &[1, 2, 3], 148_500).unwrap();
        assert_eq!(lit, if cycle % 2 == 0 { 2 } else { 1 });
        assert_eq!(sm.mode, PortMode::Mst);
        assert_eq!(sm.orphaned_pipes(), 0);
        if cycle == 0 {
            assert!(sim.sat_updates >= 1);
            let mut got_edid = [0u8; 256];
            let mut seq = 0;
            let len = remote_i2c_read_edid(&mut sim, 1, MstRad::ROOT, 1, &mut got_edid, &mut seq).unwrap();
            assert_eq!(len, 128);
            assert_eq!(&got_edid[..8], &edid[..8]);
            sim.detach_sink(2);
            let csn = poll_connection_status_notify(&mut sim, 1).unwrap().unwrap();
            assert_eq!(csn.port_number, 2);
            assert_eq!(sm.on_sink_unplug(&mut sim, 2).unwrap(), Some(2));
        }
        sm.on_unplug(&mut sim);
        assert_eq!(sm.mode, PortMode::Disconnected);
        assert_eq!(sm.vcpi.used_slots(), 0);
        assert_eq!(sm.orphaned_pipes(), 0);
        assert!(sim.allocated_payloads.is_empty());
    }
    assert_eq!(sm.hotplug_cycles, 25);
    assert!(read_mst_cap(&mut sim, 1).unwrap().mst_capable);
    let _ = link_address(&mut sim, 1, MstRad::ROOT, 0);
    let _ = set_mst_ctrl(&mut sim, 1, false);
    let _ = program_dcn_sat(&mut sim, 1, &sm.vcpi, 16);
    let _ = clear_payload_id_table(&mut sim, 1, 0);
    assert!(required_vc_slots(pbn_for_mode(148_500, 24), 540_000, 4).is_some());
}

#[test]
fn amd_four_port_hub_peer_guid_and_multipacket_edid_dotclock() {
    let mut sim = AmdMstSim::new(true);
    sim.output_ports = vec![1, 2, 3, 4];
    let edid_1440p = make_edid(241_500, 2560, 1440, 0);
    let edid_1080p = make_edid(148_500, 1920, 1080, 0);
    sim.attach_sink(1, 2500, edid_1440p);
    sim.attach_sink(3, 2500, edid_1080p);

    let la = link_address(&mut sim, 1, MstRad::ROOT, 0).unwrap();
    assert_eq!(la.port_count, 5);
    assert!(la.ports[0].input_port);
    assert!(la.ports[1].ddps && la.ports[1].peer_device_type == PeerDeviceType::SstSink);
    assert!(!la.ports[2].ddps && la.ports[2].peer_device_type == PeerDeviceType::None);
    assert!(la.ports[3].ddps && la.ports[3].peer_device_type == PeerDeviceType::SstSink);
    assert!(!la.ports[4].ddps && la.ports[4].peer_device_type == PeerDeviceType::None);

    let mut sm = MstChannelStateMachine::new(1, 1);
    let lit = sm.on_plug(&mut sim, 540_000, 4, &[1, 2, 3], 74_250).unwrap();
    assert_eq!(lit, 2);
    assert_eq!(sm.mode, PortMode::Mst);
    let slots_1440p = required_vc_slots(pbn_for_mode(241_500, 24), 540_000, 4).unwrap();
    let slots_1080p = required_vc_slots(pbn_for_mode(148_500, 24), 540_000, 4).unwrap();
    assert_eq!(sm.vcpi.used_slots(), slots_1440p + slots_1080p);
    sm.on_unplug(&mut sim);
    assert_eq!(sm.vcpi.used_slots(), 0);
}

#[test]
fn amd_two_4k60_monitors_on_hbr2_x4_refuses_oversub_and_falls_back() {
    let mut sim = AmdMstSim::new(true);
    let edid_4k60 = make_edid(533_250, 3840, 2160, 0);
    sim.attach_sink(1, 2560, edid_4k60);
    sim.attach_sink(2, 2560, edid_4k60);

    assert_eq!(
        check_mode_bandwidth(533_250, 24, 2560, 16, 540_000, 4),
        Err(MstError::BandwidthExceeded)
    );

    let mut sm = MstChannelStateMachine::new(1, 1);
    let lit = sm.on_plug(&mut sim, 540_000, 4, &[1, 2, 3], 148_500).unwrap();
    assert_eq!(lit, 2);
    assert_eq!(sm.fallback_events, 1);
    let entries: Vec<_> = sm.vcpi.entries().copied().collect();
    assert_eq!((entries[0].mode.width, entries[0].mode.height), (3840, 2160));
    assert_eq!(entries[0].slot_count, 47);
    assert_eq!((entries[1].mode.width, entries[1].mode.height), (1920, 1080));
    assert_eq!(entries[1].slot_count, 14);
    assert_eq!(sm.vcpi.used_slots(), 61);
    sm.on_unplug(&mut sim);
    assert_eq!(sm.vcpi.used_slots(), 0);
}
