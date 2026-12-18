// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Host tests for Intel DisplayPort 1.4/2.1 MST Hub, Sideband Messaging,
//! VCPI Slot Allocator, ACT trigger, and 25x Hot-Plug Soak (zero leaks).

use std::collections::HashMap;
use sex_gpu_intel::mst::{
    self, dpcd, clear_payload_id_table, decode_sideband_packet,
    dp_msg_data_crc8, dp_msg_header_crc4, encode_sideband_packet, enum_path_resources,
    link_address, pbn_for_mode, poll_connection_status_notify, read_mst_cap,
    remote_i2c_read_edid, required_vc_slots, send_act, set_mst_ctrl, MstPortStateMachine,
    MstRad, PortMode, ReqId,
};
use sex_gpu_intel::regs::*;
use sex_gpu_intel::{aux, modeset, Error, Mmio};

struct MstHubSim {
    regs: HashMap<u32, u32>,
    dpcd: [u8; 0x2000],
    sink_edids: HashMap<u8, [u8; 256]>,
    sink_pbn: HashMap<u8, u16>,
    sink_present: HashMap<u8, bool>,
    allocated_payloads: HashMap<u8, (u8, u16)>,
    clear_table_calls: u32,
    act_triggers: u32,
    down_req_buf: [u8; 64],
    down_req_written: usize,
}

impl MstHubSim {
    fn new(mst_capable: bool) -> Self {
        let mut s = Self {
            regs: HashMap::new(),
            dpcd: [0u8; 0x2000],
            sink_edids: HashMap::new(),
            sink_pbn: HashMap::new(),
            sink_present: HashMap::new(),
            allocated_payloads: HashMap::new(),
            clear_table_calls: 0,
            act_triggers: 0,
            down_req_buf: [0u8; 64],
            down_req_written: 0,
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

    fn handle_down_req(&mut self) {
        let mut body = [0u8; 48];
        let pkt = &self.down_req_buf[..self.down_req_written];
        let Ok((req_id, len)) = decode_sideband_packet(pkt, &mut body) else {
            return;
        };
        let mut reply = [0u8; 48];
        let reply_len = match req_id {
            x if x == ReqId::LinkAddress as u8 => {
                reply[0] = ReqId::LinkAddress as u8;
                reply[1..17].copy_from_slice(&[0x11; 16]); // branch GUID
                let mut off = 18usize;
                // Port 0: input port
                reply[off] = 0x80 | (1 << 4) | 0;
                reply[off + 1] = 0xC0;
                off += 2;
                let mut count = 1u8;
                for p in [1u8, 2u8] {
                    let present = *self.sink_present.get(&p).unwrap_or(&false);
                    let peer = if present { 3u8 } else { 0u8 };
                    reply[off] = (peer << 4) | (p & 0x0F);
                    reply[off + 1] = if present { 0x40 } else { 0x00 };
                    reply[off + 2] = 0x14; // DPCD 1.4
                    reply[off + 3] = 0x10; // 1 SDP stream
                    off += 4;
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

        let mut rpkt = [0u8; 64];
        let rn = encode_sideband_packet(MstRad::ROOT, false, false, 0, &reply[..reply_len], &mut rpkt).unwrap();
        self.dpcd[dpcd::DOWN_REP as usize..dpcd::DOWN_REP as usize + rn].copy_from_slice(&rpkt[..rn]);
        self.dpcd[dpcd::DEVICE_SERVICE_IRQ_VECTOR as usize] |= dpcd::DOWN_REP_MSG_RDY;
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
    let pbn = pbn_for_mode(148_500, 24);
    let expected_slots = required_vc_slots(pbn, 540_000, 4).unwrap();
    assert_eq!(sm.vcpi.used_slots(), expected_slots * 2);

    send_act(&mut sim, 1, 16).unwrap();
    assert_eq!(sim.act_triggers, 1);

    // Partial downstream unplug on port 1 via CONNECTION_STATUS_NOTIFY
    sim.detach_sink(1);
    let csn = poll_connection_status_notify(&mut sim, 3).unwrap().unwrap();
    assert_eq!(csn.port_number, 1);
    assert!(!csn.ddps);
    let freed_pipe = sm.on_sink_unplug(&mut sim, csn.port_number).unwrap();
    assert_eq!(freed_pipe, Some(1));
    assert_eq!(sm.vcpi.active_count(), 1);
    assert_eq!(sm.vcpi.used_slots(), expected_slots);
    assert_eq!(sm.orphaned_pipes(), 0);

    // Unplug root MST hub -> zero leaked allocations & zero orphaned pipelines
    sm.on_unplug(&mut sim);
    assert_eq!(sm.mode, PortMode::Disconnected);
    assert_eq!(sm.vcpi.active_count(), 0);
    assert_eq!(sm.vcpi.used_slots(), 0);
    assert_eq!(sm.orphaned_pipes(), 0);
    assert!(sim.allocated_payloads.is_empty());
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
