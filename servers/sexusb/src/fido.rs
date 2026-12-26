// SPDX-License-Identifier: GPL-3.0-only
//! FIDO2 CTAP2-over-USB-HID device driver wired live into SexUSB.

use sex_pdx::serial_record as log;
use super::ctap2_hid::{
    self, ClientPinRequest, ClientPinSubCommand, Ctap2Command, Ctap2Status, CtapHidCmd,
    CtapHidCodec, CtapHidEvent, GetAssertionRequest, KeepaliveStatus,
    MakeCredentialRequest, RelyingParty, UserEntity, COSE_ALG_EDDSA, COSE_ALG_ES256,
    COSE_ALG_RS256, DEFAULT_TIMEOUT_MS, INIT_NONCE_LEN, PACKET_SIZE,
};
use super::{trb, xhci, page, Ring, Usb};

#[derive(Clone)]
pub(super) struct FidoKey {
    pub(super) dev: usize,
    pub(super) iface: u8,
    pub(super) out_dci: u32,
    pub(super) out_ring: Ring,
    pub(super) out_buf: (u64, u64),
    pub(super) codec: CtapHidCodec,
    pub(super) last_cmd: Option<Ctap2Command>,
    pub(super) last_status: Option<Ctap2Status>,
    pub(super) info_probed: bool,
    pub(super) supports_wink: bool,
    pub(super) supports_cbor: bool,
    pub(super) supports_rk: bool,
    pub(super) supports_uv: bool,
    pub(super) staged_hash: [u8; 32],
    pub(super) staged_mask: u8,
}

impl FidoKey {
    pub(super) fn new(dev: usize, iface: u8, out_dci: u32, out_ring: Ring, out_buf: (u64, u64)) -> Self {
        Self {
            dev,
            iface,
            out_dci,
            out_ring,
            out_buf,
            codec: CtapHidCodec::new(DEFAULT_TIMEOUT_MS),
            last_cmd: None,
            last_status: None,
            info_probed: false,
            supports_wink: false,
            supports_cbor: false,
            supports_rk: false,
            supports_uv: false,
            staged_hash: [0u8; 32],
            staged_mask: 0,
        }
    }
}

fn now_ms() -> u64 {
    sex_pdx::get_ticks()
}

impl Usb {
    /// Start a detected FIDO2 CTAPHID security key and send `CTAPHID_INIT`.
    pub(super) fn start_fido(&mut self, i: usize, _k: usize, iface: u8, out_ep: Option<(u8, u16)>) {
        if self.fido.is_some() {
            log!("[sexusb.ctap2.skip] slot={} reason=already_bound", self.dev[i].slot);
            return;
        }
        let mut out_dci = 0u32;
        let mut out_ring = Ring::empty();
        let mut out_buf = (0u64, 0u64);
        if let Some((ep, mps)) = out_ep {
            let dci = (ep & 0x0F) as u32 * 2;
            self.select(self.dev[i].ctl);
            let mem = self.dev[i].mem.unwrap();
            if let (Ok(ring_mem), Ok(buf_mem)) = (page(&mut self.x.pool, 1), page(&mut self.x.pool, 1)) {
                out_ring.init(ring_mem.0, ring_mem.1, 32);
                self.input_context(i, 0, 0);
                self.endpoint_context(i, dci, 3, mps & 0x7FF, 1, out_ring.dequeue_pointer(), PACKET_SIZE as u32, PACKET_SIZE as u32);
                let entries = unsafe { core::ptr::read_volatile(self.ctx(mem.out_ctx.1, 0)) } >> 27;
                self.input_flags(i, 1 | (1 << dci));
                self.slot_context(i, dci.max(entries));
                if self.x.command_ok(mem.in_ctx.0 as u32, (mem.in_ctx.0 >> 32) as u32, 0, (trb::CONFIGURE_ENDPOINT << 10) | (self.dev[i].slot << 24)).is_ok() {
                    out_dci = dci;
                    out_buf = buf_mem;
                }
            }
        }

        let mut key = FidoKey::new(i, iface, out_dci, out_ring, out_buf);
        let t = now_ms();
        let mut nonce = [0u8; INIT_NONCE_LEN];
        nonce[0..4].copy_from_slice(&(self.dev[i].slot).to_le_bytes());
        nonce[4..8].copy_from_slice(&(t as u32).to_le_bytes());
        let init_pkt = match key.codec.build_init_request(nonce) {
            Ok(p) => p,
            Err(_) => return,
        };
        self.fido = Some(key);
        self.fido_send_packet(i, iface, out_dci, &init_pkt);
        log!("[sexusb.ctap2.bound] slot={} iface={} intr_out={}", self.dev[i].slot, iface, (out_dci != 0) as u8);
    }

    fn fido_send_packet(&mut self, i: usize, iface: u8, out_dci: u32, pkt: &[u8; PACKET_SIZE]) {
        if out_dci != 0 && self.fido.as_ref().is_some_and(|f| f.out_buf.1 != 0) {
            self.select(self.dev[i].ctl);
            let slot = self.dev[i].slot;
            if let Some(f) = self.fido.as_mut() {
                unsafe {
                    core::ptr::copy_nonoverlapping(pkt.as_ptr(), f.out_buf.1 as *mut u8, PACKET_SIZE);
                }
                let phys = f.out_buf.0;
                f.out_ring.push(phys as u32, (phys >> 32) as u32, PACKET_SIZE as u32, (trb::NORMAL << 10) | trb::IOC);
            }
            self.x.doorbell(slot, out_dci);
            return;
        }
        // Fallback to HID SET_REPORT (Output report, ID 0) over EP0 when no Interrupt OUT endpoint exists.
        let buf = self.dev[i].mem.unwrap().buf;
        unsafe { core::ptr::copy_nonoverlapping(pkt.as_ptr(), buf.1 as *mut u8, PACKET_SIZE); }
        let _ = self.get(i, 0x21, 0x09, 0x0200, iface as u16, buf.0, PACKET_SIZE as u16);
    }

    fn fido_send_packets(&mut self, i: usize, iface: u8, out_dci: u32, pkts: &[[u8; PACKET_SIZE]]) {
        for pkt in pkts {
            self.fido_send_packet(i, iface, out_dci, pkt);
        }
    }

    /// Feed a 64-byte HID IN packet from a FIDO2 security key into `CtapHidCodec`.
    pub(super) fn fido_report(&mut self, i: usize, report: &[u8]) {
        let Some(f) = self.fido.as_mut() else { return };
        if f.dev != i || report.len() < PACKET_SIZE {
            return;
        }
        let mut pkt = [0u8; PACKET_SIZE];
        pkt.copy_from_slice(&report[..PACKET_SIZE]);
        let ev = match f.codec.feed_packet(&pkt, now_ms()) {
            Ok(ev) => ev,
            Err(e) => {
                log!("[sexusb.ctap2.rx_err] slot={} err={:?}", self.dev[i].slot, e);
                f.codec.reset_rx();
                return;
            }
        };
        match ev {
            CtapHidEvent::Incomplete => {}
            CtapHidEvent::Keepalive { cid, status } => {
                if status == KeepaliveStatus::UpNeeded {
                    log!("[sexusb.ctap2.up_needed] slot={} cid={:#010x} events={}",
                        self.dev[i].slot, cid, f.codec.up_needed_events());
                }
            }
            CtapHidEvent::RemoteError { cid, code } => {
                log!("[sexusb.ctap2.remote_err] slot={} cid={:#010x} code={:?}", self.dev[i].slot, cid, code);
            }
            CtapHidEvent::Message(msg) => match msg.cmd {
                CtapHidCmd::Init => {
                    if let Ok(resp) = f.codec.handle_init_response(&msg) {
                        f.supports_wink = resp.supports_wink();
                        f.supports_cbor = resp.supports_cbor();
                        log!("[sexusb.ctap2.init] slot={} cid={:#010x} proto={} ver={}.{}.{} cbor={} wink={}",
                            self.dev[i].slot, resp.channel_id, resp.protocol_version,
                            resp.major_version, resp.minor_version, resp.build_version,
                            resp.supports_cbor() as u8, resp.supports_wink() as u8);
                        if resp.supports_cbor() && !f.info_probed {
                            f.info_probed = true;
                            f.last_cmd = Some(Ctap2Command::AuthenticatorGetInfo);
                            let info_cmd = ctap2_hid::encode_get_info();
                            if let Ok(iter) = f.codec.fragment_cbor(info_cmd.as_slice()) {
                                let (iface, out_dci) = (f.iface, f.out_dci);
                                let packets: alloc::vec::Vec<[u8; PACKET_SIZE]> = iter.collect();
                                self.fido_send_packets(i, iface, out_dci, &packets);
                            }
                        }
                    }
                }
                CtapHidCmd::Cbor => {
                    if let Ok(resp) = ctap2_hid::decode_ctap2_response(msg.payload()) {
                        let Some(f) = self.fido.as_mut() else { return };
                        f.last_status = Some(resp.status);
                        if resp.status == Ctap2Status::Ok && f.last_cmd == Some(Ctap2Command::AuthenticatorGetInfo) {
                            if let Ok(summary) = ctap2_hid::parse_get_info_cbor(resp.cbor_data) {
                                f.supports_rk = summary.supports_rk.unwrap_or(false);
                                f.supports_uv = summary.supports_uv.unwrap_or(false);
                                log!("[sexusb.ctap2.info] slot={} versions={} rk={} uv={} pin_set={} max_msg={}",
                                    self.dev[i].slot, summary.versions().len(), f.supports_rk as u8,
                                    f.supports_uv as u8, summary.client_pin_set.unwrap_or(false) as u8,
                                    summary.max_msg_size.unwrap_or(0));
                            }
                        } else {
                            log!("[sexusb.ctap2.cbor] slot={} cmd={:?} status={:?} bytes={}",
                                self.dev[i].slot, f.last_cmd, resp.status, resp.cbor_data.len());
                        }
                    }
                }
                other => {
                    log!("[sexusb.ctap2.msg] slot={} cmd={:?} len={}", self.dev[i].slot, other, msg.len());
                }
            },
        }
    }

    /// Handle xHCI Interrupt OUT completion for a FIDO2 key, if any.
    pub(super) fn fido_event(&mut self, i: usize, e: xhci::Event) -> bool {
        let Some(f) = self.fido.as_mut() else { return false };
        if f.dev != i || f.out_dci == 0 || f.out_dci != e.endpoint() {
            return false;
        }
        let _ = f.out_ring.index_of(e.pointer());
        true
    }

    /// Poll CTAPHID transaction timeouts.
    pub fn fido_pump(&mut self) -> bool {
        let Some(f) = self.fido.as_mut() else { return false };
        if f.codec.has_pending_rx() && f.codec.check_timeout(now_ms()).is_err() {
            log!("[sexusb.ctap2.timeout] slot={}", self.dev[f.dev].slot);
            return true;
        }
        false
    }

    /// Send a CTAP2 request (`Wink`, `GetInfo`, `MakeCredential`, `GetAssertion`, `ClientPin`) to the attached key.
    pub fn fido_request(&mut self, op: u64, arg0: u64, arg1: u64) -> u64 {
        let Some(f) = self.fido.as_ref() else { return u64::MAX };
        let (i, iface, out_dci, supports_wink) = (f.dev, f.iface, f.out_dci, f.supports_wink);
        let Some(cid) = f.codec.bound_cid() else { return u64::MAX };
        match op {
            // Query status: bit 0 = present, bit 1 = ready, bit 2 = waiting_up, bit 3 = cbor, bit 4 = wink.
            0 => {
                let mut flags = 1u64 | (2u64) | ((f.codec.is_waiting_for_user_presence() as u64) << 2);
                if f.supports_cbor { flags |= 1 << 3; }
                if supports_wink { flags |= 1 << 4; }
                if let Some(k) = f.codec.last_keepalive() { flags |= (k as u64) << 8; }
                flags
            }
            // Wink
            1 if supports_wink => {
                if let Ok(iter) = CtapHidCodec::fragment_message(cid, CtapHidCmd::Wink, &[]) {
                    let pkts: alloc::vec::Vec<[u8; PACKET_SIZE]> = iter.collect();
                    self.fido_send_packets(i, iface, out_dci, &pkts);
                }
                0
            }
            // Stage bytes 0..16 or 16..32 of the real 32-byte SHA-256 clientDataHash.
            sex_pdx::usb_auth::FIDO_HASH_LO => {
                if let Some(f) = self.fido.as_mut() {
                    sex_pdx::usb_auth::unpack_hash_half(&mut f.staged_hash, false, arg0, arg1);
                    f.staged_mask |= 0b01;
                }
                0
            }
            sex_pdx::usb_auth::FIDO_HASH_HI => {
                if let Some(f) = self.fido.as_mut() {
                    sex_pdx::usb_auth::unpack_hash_half(&mut f.staged_hash, true, arg0, arg1);
                    f.staged_mask |= 0b10;
                }
                0
            }
            // MakeCredential consuming the staged 32-byte SHA-256 clientDataHash.
            2 => {
                let hash = {
                    let Some(f) = self.fido.as_mut() else { return u64::MAX };
                    if f.staged_mask != 0b11 {
                        return u64::MAX;
                    }
                    let h = f.staged_hash;
                    f.staged_hash = [0u8; 32];
                    f.staged_mask = 0;
                    h
                };
                let uid = arg0.to_le_bytes();
                let req = MakeCredentialRequest {
                    client_data_hash: hash,
                    rp: RelyingParty { id: "sexos.local", name: Some("SexOS") },
                    user: UserEntity { id: &uid, name: Some("user"), display_name: Some("SexOS User") },
                    pub_key_cred_algs: &[COSE_ALG_ES256, COSE_ALG_EDDSA, COSE_ALG_RS256],
                    resident_key: false,
                    user_verification: Some(false),
                    pin_uv_auth_param: None,
                    pin_uv_auth_protocol: None,
                };
                if let Ok(buf) = ctap2_hid::encode_make_credential(&req) {
                    if let Some(f) = self.fido.as_mut() { f.last_cmd = Some(Ctap2Command::MakeCredential); }
                    if let Ok(iter) = self.fido.as_ref().unwrap().codec.fragment_cbor(buf.as_slice()) {
                        let pkts: alloc::vec::Vec<[u8; PACKET_SIZE]> = iter.collect();
                        self.fido_send_packets(i, iface, out_dci, &pkts);
                        return 0;
                    }
                }
                u64::MAX
            }
            // GetAssertion consuming the staged 32-byte SHA-256 clientDataHash.
            3 => {
                let hash = {
                    let Some(f) = self.fido.as_mut() else { return u64::MAX };
                    if f.staged_mask != 0b11 {
                        return u64::MAX;
                    }
                    let h = f.staged_hash;
                    f.staged_hash = [0u8; 32];
                    f.staged_mask = 0;
                    h
                };
                let req = GetAssertionRequest {
                    rp_id: "sexos.local",
                    client_data_hash: hash,
                    allow_credential_ids: &[],
                    user_presence: Some(true),
                    user_verification: None,
                    pin_uv_auth_param: None,
                    pin_uv_auth_protocol: None,
                };
                if let Ok(buf) = ctap2_hid::encode_get_assertion(&req) {
                    if let Some(f) = self.fido.as_mut() { f.last_cmd = Some(Ctap2Command::GetAssertion); }
                    if let Ok(iter) = self.fido.as_ref().unwrap().codec.fragment_cbor(buf.as_slice()) {
                        let pkts: alloc::vec::Vec<[u8; PACKET_SIZE]> = iter.collect();
                        self.fido_send_packets(i, iface, out_dci, &pkts);
                        return 0;
                    }
                }
                u64::MAX
            }
            // ClientPin retries query
            4 => {
                let req = ClientPinRequest {
                    pin_uv_auth_protocol: 1,
                    sub_command: ClientPinSubCommand::GetPinRetries,
                    pin_hash_enc: None,
                    permissions: None,
                    rp_id: None,
                };
                if let Ok(buf) = ctap2_hid::encode_client_pin(&req) {
                    if let Some(f) = self.fido.as_mut() { f.last_cmd = Some(Ctap2Command::ClientPin); }
                    if let Ok(iter) = self.fido.as_ref().unwrap().codec.fragment_cbor(buf.as_slice()) {
                        let pkts: alloc::vec::Vec<[u8; PACKET_SIZE]> = iter.collect();
                        self.fido_send_packets(i, iface, out_dci, &pkts);
                        return 0;
                    }
                }
                u64::MAX
            }
            _ => u64::MAX,
        }
    }

    pub(super) fn fido_gone(&mut self, i: usize) {
        if self.fido.as_ref().is_some_and(|f| f.dev == i) {
            self.fido = None;
            log!("[sexusb.ctap2.gone] slot={}", self.dev[i].slot);
        }
    }
}
