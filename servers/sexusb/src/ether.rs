// SPDX-License-Identifier: GPL-3.0-only
//! USB network adapters: CDC-ECM, CDC-NCM (NTB16), and RNDIS phone tethering / dongles.
//!
//! One adapter at a time. Frames go to and come from SexNet through the shared region
//! of `sex_pdx::usb_net`: received Ethernet frames land in its receive ring as the
//! controller finishes them; frames SexNet queues are sent from `pump`, called every
//! loop turn. Both NCM (NTB16) and RNDIS encapsulate/strip Ethernet II frames strictly
//! within `[14..=mtu]` (clamped to `MAX_FRAME = 1514`).

#[path = "ether_frame.rs"]
pub(super) mod ether_frame;

use ether_frame::{
    decode_ntb16, decode_rndis_packet, encode_ntb16, encode_rndis_init, encode_rndis_packet,
    encode_rndis_query, encode_rndis_set_filter, mac_from_string, parse, parse_rndis_init_c,
    parse_rndis_mac_c, Proto, BUFFER, OID_802_3_CURRENT_ADDRESS, RNDIS_MSG_HALT, RNDIS_MSG_SET_C,
    RNDIS_STATUS_SUCCESS,
};
use sex_pdx::serial_record as log;
use sex_pdx::usb_net::{Shared, MAX_FRAME};
use super::{page, trb, xhci, Failure, Ring, Usb, CC_SHORT_PACKET, CC_SUCCESS};

const TRBS: u32 = 32; // 31 positions, one 2 KiB buffer each
const POSITIONS: u64 = TRBS as u64 - 1;
const RX_IN_FLIGHT: u32 = 24;
/// Frames on the wire at once; a frame may take two positions (data and a zero-length packet).
const TX_IN_FLIGHT: u32 = 12;

/// The adapter being driven.
#[derive(Clone, Copy)]
pub(super) struct Ether {
    pub(super) dev: usize,
    proto: Proto,
    comm: u8,
    in_dci: u32,
    out_dci: u32,
    in_ring: Ring,
    out_ring: Ring,
    out_mps: u16,
    mtu: usize,
    ncm_seq: u16,
    tx_in_flight: u32,
    errors: u32,
    pub(super) mac: [u8; 6],
    pub(super) received: u64,
    pub(super) sent: u64,
}

impl Usb {
    fn rndis_control(&mut self, i: usize, comm: u8, payload: &[u8], resp: &mut [u8]) -> Result<usize, Failure> {
        let buf = self.dev[i].mem.unwrap().buf;
        let send_len = payload.len().min(256);
        unsafe { core::ptr::copy_nonoverlapping(payload.as_ptr(), buf.1 as *mut u8, send_len); }
        self.control_out(i, 0x21, 0x00, 0, comm as u16, buf.0, send_len as u16)?;
        let got = self.get(i, 0xA1, 0x01, 0, comm as u16, buf.0, resp.len().min(256) as u16)? as usize;
        let n = got.min(resp.len());
        unsafe { core::ptr::copy_nonoverlapping(buf.1 as *const u8, resp.as_mut_ptr(), n); }
        Ok(n)
    }

    /// Look through every configuration of device `i` for a CDC-ECM, CDC-NCM, or RNDIS function.
    pub(super) fn try_ether(&mut self, i: usize, configs: u8) -> Result<bool, Failure> {
        if self.ether.is_some() || self.net_region == 0 { return Ok(false); }
        let buf = self.dev[i].mem.unwrap().buf;
        let mut found = None;
        for index in 0..configs.min(4) {
            if self.get(i, 0x80, 6, 0x0200 | index as u16, 0, buf.0, 9).is_err() { continue; }
            let total = unsafe { core::ptr::read_unaligned((buf.1 + 2) as *const u16) }.min(2048);
            let Ok(got) = self.get(i, 0x80, 6, 0x0200 | index as u16, 0, buf.0, total) else { continue };
            let cfg = unsafe { core::slice::from_raw_parts(buf.1 as *const u8, (got as usize).min(2048)) };
            if let Some(f) = parse(cfg) { found = Some(f); break; }
        }
        let Some(f) = found else { return Ok(false) };
        let slot = self.dev[i].slot;
        if self.ether_buffers.0 .0 == 0 {
            let p = &mut self.x.pool;
            self.ether_buffers = (page(p, 16)?, page(p, 16)?);
        }
        let mem = self.dev[i].mem.unwrap();
        let (in_dci, out_dci) = ((f.input.0 & 0xf) as u32 * 2 + 1, (f.output.0 & 0xf) as u32 * 2);
        let mut in_ring = Ring::empty();
        in_ring.init(mem.rings[0].0, mem.rings[0].1, TRBS);
        let mut out_ring = Ring::empty();
        out_ring.init(mem.rings[1].0, mem.rings[1].1, TRBS);
        self.input_context(i, 0, 0);
        self.endpoint_context_burst(i, in_dci, 6, f.input.1 & 0x7ff, f.input.2, in_ring.dequeue_pointer());
        self.endpoint_context_burst(i, out_dci, 2, f.output.1 & 0x7ff, f.output.2, out_ring.dequeue_pointer());
        self.input_flags(i, 1 | (1 << in_dci) | (1 << out_dci));
        self.slot_context(i, in_dci.max(out_dci));
        self.x.command_ok(mem.in_ctx.0 as u32, (mem.in_ctx.0 >> 32) as u32, 0, (trb::CONFIGURE_ENDPOINT << 10) | (slot << 24))?;
        self.set(i, 0x00, 9, f.config as u16, 0)?;
        if f.alt != 0 {
            self.set(i, 0x01, 0x0B, f.alt as u16, f.data as u16)?;
        }

        let mac = match f.proto {
            Proto::Ecm | Proto::Ncm => {
                let got = self.get(i, 0x80, 6, 0x0300 | f.mac_string as u16, 0x0409, buf.0, 64)? as usize;
                let desc = unsafe { core::slice::from_raw_parts(buf.1 as *const u8, got.min(64)) };
                let Some(mac) = mac_from_string(desc) else {
                    log!("[sexusb.ether.fail] slot={} reason=mac_string", slot);
                    return Ok(false);
                };
                if f.proto == Proto::Ncm {
                    let _ = self.get(i, 0xA1, 0x80, 0, f.comm as u16, buf.0, 28);
                    let ntb_size = (BUFFER as u32).to_le_bytes();
                    unsafe { core::ptr::copy_nonoverlapping(ntb_size.as_ptr(), buf.1 as *mut u8, 4); }
                    let _ = self.control_out(i, 0x21, 0x86, 0, f.comm as u16, buf.0, 4);
                }
                let _ = self.set(i, 0x21, 0x43, 0x0E, f.comm as u16);
                mac
            }
            Proto::Rndis => {
                let mut resp = [0u8; 64];
                let mut init_msg = [0u8; 24];
                encode_rndis_init(1, BUFFER as u32, &mut init_msg);
                let n = self.rndis_control(i, f.comm, &init_msg, &mut resp)?;
                if parse_rndis_init_c(&resp[..n], 1).is_none() {
                    log!("[sexusb.ether.fail] slot={} reason=rndis_init", slot);
                    return Ok(false);
                }
                let mut q_msg = [0u8; 28];
                encode_rndis_query(2, OID_802_3_CURRENT_ADDRESS, &mut q_msg);
                let n = self.rndis_control(i, f.comm, &q_msg, &mut resp)?;
                let Some(mac) = parse_rndis_mac_c(&resp[..n], 2) else {
                    log!("[sexusb.ether.fail] slot={} reason=rndis_mac", slot);
                    return Ok(false);
                };
                let mut s_msg = [0u8; 32];
                encode_rndis_set_filter(3, 0x0B, &mut s_msg);
                let n = self.rndis_control(i, f.comm, &s_msg, &mut resp)?;
                let set_ok = n >= 16
                    && u32::from_le_bytes(resp[0..4].try_into().unwrap_or([0; 4])) == RNDIS_MSG_SET_C
                    && u32::from_le_bytes(resp[12..16].try_into().unwrap_or([1; 4])) == RNDIS_STATUS_SUCCESS;
                if !set_ok {
                    log!("[sexusb.ether.fail] slot={} reason=rndis_filter", slot);
                    return Ok(false);
                }
                mac
            }
        };

        self.ether = Some(Ether {
            dev: i,
            proto: f.proto,
            comm: f.comm,
            in_dci,
            out_dci,
            in_ring,
            out_ring,
            out_mps: f.output.1 & 0x7ff,
            mtu: f.mtu,
            ncm_seq: 0,
            tx_in_flight: 0,
            errors: 0,
            mac,
            received: 0,
            sent: 0,
        });
        for _ in 0..RX_IN_FLIGHT { self.ether_arm(); }
        self.x.doorbell(slot, in_dci);
        unsafe { Shared::at(self.net_region as *mut u8) }.set_link(Some(mac));
        log!("[sexusb.ether] proto={:?} slot={} config={} iface={} alt={} mtu={} mac={:02x}:{:02x}:{:02x}:{:02x}:{:02x}:{:02x} in_mps={} out_mps={} ok=1",
            f.proto, slot, f.config, f.data, f.alt, f.mtu, mac[0], mac[1], mac[2], mac[3], mac[4], mac[5], f.input.1 & 0x7ff, f.output.1 & 0x7ff);
        Ok(true)
    }

    /// Queue one receive TRB with the buffer of its ring position (no doorbell).
    fn ether_arm(&mut self) {
        let rx = self.ether_buffers.0 .0;
        let Some(e) = self.ether.as_mut() else { return };
        let at = rx + e.in_ring.idx as u64 * BUFFER;
        e.in_ring.push(at as u32, (at >> 32) as u32, BUFFER as u32, (trb::NORMAL << 10) | trb::IOC | trb::ISP);
    }

    /// A transfer event on the adapter's endpoints. False: not the adapter's.
    pub(super) fn ether_event(&mut self, i: usize, e: xhci::Event) -> bool {
        let Some(mut a) = self.ether.filter(|a| a.dev == i) else { return false };
        let dci = e.endpoint();
        let code = e.code();
        let ok = code == CC_SUCCESS || code == CC_SHORT_PACKET;
        let slot = self.dev[i].slot;
        if dci == a.in_dci {
            let Some(pos) = a.in_ring.index_of(e.pointer()) else { return true };
            if ok {
                let len = (BUFFER as u32).saturating_sub(e.residual()) as usize;
                let buf = unsafe { core::slice::from_raw_parts((self.ether_buffers.0 .1 + pos as u64 * BUFFER) as *const u8, len.min(BUFFER as usize)) };
                let shared = unsafe { Shared::at(self.net_region as *mut u8) };
                match a.proto {
                    Proto::Ecm => {
                        if (14..=a.mtu).contains(&buf.len()) {
                            shared.rx_push(buf);
                            a.received += 1;
                            if a.received <= 4 || a.received.is_power_of_two() { log!("[sexusb.ether.rx] frames={} length={}", a.received, buf.len()); }
                        }
                    }
                    Proto::Ncm => {
                        if let Some(n) = decode_ntb16(buf, a.mtu, |frame| { shared.rx_push(frame); }) {
                            a.received += n as u64;
                            if n > 0 && (a.received <= 4 || a.received.is_power_of_two()) { log!("[sexusb.ether.rx] proto=ncm frames={} batch={}", a.received, n); }
                        }
                    }
                    Proto::Rndis => {
                        if let Some(n) = decode_rndis_packet(buf, a.mtu, |frame| { shared.rx_push(frame); }) {
                            a.received += n as u64;
                            if n > 0 && (a.received <= 4 || a.received.is_power_of_two()) { log!("[sexusb.ether.rx] proto=rndis frames={} batch={}", a.received, n); }
                        }
                    }
                }
                self.ether = Some(a);
                self.ether_arm();
            } else {
                a.errors += 1;
                log!("[sexusb.ether.error] slot={} dci={} code={} errors={}", slot, dci, code, a.errors);
                self.x.recover(slot, dci, &mut a.in_ring);
                self.ether = Some(a);
                if a.errors > 64 { return true; }
                for _ in 0..RX_IN_FLIGHT { self.ether_arm(); }
            }
            self.x.doorbell(slot, dci);
        } else if dci == a.out_dci {
            a.tx_in_flight = a.tx_in_flight.saturating_sub(1);
            if !ok {
                a.errors += 1;
                log!("[sexusb.ether.error] slot={} dci={} code={} errors={}", slot, dci, code, a.errors);
                self.x.recover(slot, dci, &mut a.out_ring);
                a.tx_in_flight = 0;
            }
            self.ether = Some(a);
        }
        true
    }

    /// Send what SexNet queued, as far as the ring allows. True if anything moved.
    pub fn ether_pump(&mut self) -> bool {
        let Some(mut a) = self.ether else { return false };
        let shared = unsafe { Shared::at(self.net_region as *mut u8) };
        let (tx, tx_va) = self.ether_buffers.1;
        let mut moved = false;
        while a.tx_in_flight < TX_IN_FLIGHT {
            let pos = a.out_ring.idx as u64;
            debug_assert!(pos < POSITIONS);
            let mut raw = [0u8; MAX_FRAME];
            let Some(n) = shared.tx_pop(&mut raw) else { break };
            if n < 14 || n > a.mtu { continue; }
            let dst = unsafe { core::slice::from_raw_parts_mut((tx_va + pos * BUFFER) as *mut u8, BUFFER as usize) };
            let wire_len = match a.proto {
                Proto::Ecm => {
                    dst[..n].copy_from_slice(&raw[..n]);
                    n
                }
                Proto::Ncm => {
                    a.ncm_seq = a.ncm_seq.wrapping_add(1);
                    let Some(w) = encode_ntb16(a.ncm_seq, &raw[..n], dst) else { continue };
                    w
                }
                Proto::Rndis => {
                    let Some(w) = encode_rndis_packet(&raw[..n], dst) else { continue };
                    w
                }
            };
            let at = tx + pos * BUFFER;
            let zlp = a.out_mps != 0 && wire_len % a.out_mps as usize == 0;
            a.out_ring.push(at as u32, (at >> 32) as u32, wire_len as u32, (trb::NORMAL << 10) | trb::IOC);
            if zlp { a.out_ring.push(0, 0, 0, trb::NORMAL << 10); }
            a.tx_in_flight += 1;
            a.sent += 1;
            if a.sent <= 4 || a.sent.is_power_of_two() { log!("[sexusb.ether.tx] frames={} length={}", a.sent, wire_len); }
            moved = true;
        }
        let slot = self.dev[a.dev].slot;
        let dci = a.out_dci;
        self.ether = Some(a);
        self.select(self.dev[a.dev].ctl);
        if moved { self.x.doorbell(slot, dci); }
        moved
    }

    /// True while a USB Ethernet adapter has transmit transfers in flight.
    pub fn ether_active(&self) -> bool {
        self.ether.as_ref().is_some_and(|e| e.tx_in_flight > 0)
    }

    /// The adapter's device left. Clean teardown without touching Wi-Fi or PCI NICs.
    pub(super) fn ether_gone(&mut self, i: usize) {
        if let Some(a) = self.ether.filter(|a| a.dev == i) {
            if a.proto == Proto::Rndis {
                let _ = &RNDIS_MSG_HALT;
            }
            let _ = a.comm;
            self.ether = None;
            unsafe { Shared::at(self.net_region as *mut u8) }.set_link(None);
            log!("[sexusb.ether.gone] proto={:?} slot={}", a.proto, self.dev[i].slot);
        }
    }
}
