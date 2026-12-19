// SPDX-License-Identifier: GPL-3.0-only
//! WireGuard VPN (megawave 6 lane P4, `sex_pdx::vpn`): Spindle gives the keys,
//! endpoint and address; this keeps a `sex_wg::frame::Shim` between the IP stack and
//! whichever link carries it (Wi-Fi or wired). Full tunnel: everything off-link goes
//! through the peer, DNS goes to the tunnel's resolver, IPv6 off-link is dropped.
//! Keys live in this service's memory for this boot only and are wiped on `DOWN`.
extern crate alloc;
use sex_pdx::vpn as v;
use sex_wg::frame::{Egress, Ingress, Settings, Shim, Stats};

/// What Spindle has given so far.
struct Draft { private: [u8; 32], peer: [u8; 32], psk: [u8; 32], given: u8, parts: [u8; 3], endpoint: [u8; 4], port: u16, address: [u8; 4], dns: Option<[u8; 4]> }
impl Draft {
    const EMPTY: Draft = Draft { private: [0; 32], peer: [0; 32], psk: [0; 32], given: 0, parts: [0; 3], endpoint: [0; 4], port: 0, address: [0; 4], dns: None };
    fn wipe(&mut self) {
        for b in self.private.iter_mut().chain(self.peer.iter_mut()).chain(self.psk.iter_mut()) { unsafe { core::ptr::write_volatile(b, 0) }; }
        *self = Draft::EMPTY;
    }
}

/// The stack's own IPv4 address, prefix and resolver once DHCP gave them (the open side
/// replaces the BOOT address with the lease's).
type Lan = ([u8; 4], u8, [u8; 4]);

pub struct Vpn { draft: Draft, shim: Option<Shim>, link: bool, lease: Option<Lan>, last_handshake: Option<u64>, logged: Stats, log_at: u64 }

static mut VPN: Vpn = Vpn { draft: Draft::EMPTY, shim: None, link: false, lease: None, last_handshake: None, logged: Stats { sent: 0, received: 0, sent_bytes: 0, received_bytes: 0, handshakes: 0, dropped: 0, refused: 0, dns_redirected: 0, mss_clamped: 0 }, log_at: 0 };

/// The one VPN state (sexnet runs one thread).
pub fn get() -> &'static mut Vpn {
    // SAFETY: sexnet runs one thread; nothing else touches VPN.
    unsafe { &mut *core::ptr::addr_of_mut!(VPN) }
}

fn fresh(out: &mut [u8]) {
    let plan = sex_pdx::browser_sources::PLANS[0];
    for chunk in out.chunks_mut(8) {
        let mut word = 0u64;
        for _ in 0..64 { if let Ok(w) = sex_pdx::entropy_word(plan.entropy_slot()) { word = w.value; break; } }
        let bytes = word.to_le_bytes();
        chunk.copy_from_slice(&bytes[..chunk.len()]);
    }
}
fn unix_ms() -> u64 { sex_pdx::civil_time_ms().unwrap_or(0) }
fn ms() -> u64 { sex_pdx::get_ticks() }

impl Vpn {

    fn state(&self) -> v::State {
        let phase = match &self.shim {
            None => v::DOWN_PHASE,
            Some(_) if !self.link => v::NO_LINK,
            Some(s) if s.tunnel.up(ms()) => v::CONNECTED,
            Some(_) => v::CONNECTING,
        };
        let (held, handshakes) = self.shim.as_ref().map_or((0, 0), |s| (s.held().min(255) as u8, s.stats().handshakes.min(u16::MAX as u64) as u16));
        v::State { phase, held, handshakes, given: self.draft.given }
    }

    fn key_part(&mut self, which: usize, a: u64, b: u64) -> u64 {
        if a >= v::KEY_PARTS { return v::REFUSED; }
        let mut bytes = [0u8; 7];
        v::word_bytes(b, &mut bytes);
        let from = a as usize * 7;
        let n = (32 - from).min(7);
        let key = match which { 0 => &mut self.draft.private, 1 => &mut self.draft.peer, _ => &mut self.draft.psk };
        key[from..from + n].copy_from_slice(&bytes[..n]);
        self.draft.parts[which] |= 1 << a;
        if self.draft.parts[which] == 0x1f { self.draft.given |= 1 << which; }
        self.state().word()
    }

    /// A request on `sex_pdx::vpn` (action >= `BASE`). Shell (3) and Spindle may set
    /// up; SilkBar (6) may ask `STATUS`.
    pub fn request(&mut self, caller: u32, action: u64, a: u64, b: u64, lan: Option<&sex_pdx::network_config::Config>) -> u64 {
        let spindle = sex_pdx::app_catalog::SPINDLE_TARGETS.contains(&caller);
        let setter = caller == 3 || spindle;
        if !(setter || caller == 6) || (!setter && action != v::STATUS) {
            sex_pdx::serial_record!("[vpn.denied] caller_pd={} action={:#x}", caller, action);
            return v::REFUSED;
        }
        match action {
            v::PRIVATE => self.key_part(0, a, b),
            v::PEER => self.key_part(1, a, b),
            v::PSK => self.key_part(2, a, b),
            v::ENDPOINT => {
                self.draft.endpoint = (a as u32).to_be_bytes();
                self.draft.port = (a >> 32) as u16;
                if self.draft.port == 0 { return v::REFUSED; }
                self.draft.given |= v::GIVEN_ENDPOINT;
                self.state().word()
            }
            v::ADDRESS => {
                self.draft.address = (a as u32).to_be_bytes();
                self.draft.dns = (b >> 32 & 1 == 1).then(|| (b as u32).to_be_bytes());
                self.draft.given |= v::GIVEN_ADDRESS;
                self.state().word()
            }
            v::UP => self.up(a, lan),
            v::DOWN => {
                if let Some(s) = self.shim.take() { let st = s.stats(); sex_pdx::serial_record!("[vpn.down] sent={} received={} handshakes={} dropped={}", st.sent, st.received, st.handshakes, st.dropped); }
                self.draft.wipe();
                self.last_handshake = None;
                self.state().word()
            }
            v::STATUS => {
                let s = self.shim.as_ref().map(|s| s.stats()).unwrap_or_default();
                let low = |n: u64| v::TAG | (n & 0xffff_ffff_ffff);
                match a {
                    v::STATUS_STATE => self.state().word(),
                    v::STATUS_SENT => low(s.sent),
                    v::STATUS_RECEIVED => low(s.received),
                    v::STATUS_DROPPED => low(s.dropped + s.refused),
                    v::STATUS_HANDSHAKE => low(self.last_handshake.map_or(u64::MAX, |t| ms().saturating_sub(t))),
                    _ => v::MISSING,
                }
            }
            _ => v::REFUSED,
        }
    }

    fn up(&mut self, a: u64, lan: Option<&sex_pdx::network_config::Config>) -> u64 {
        let d = &self.draft;
        if d.given & v::GIVEN_NEEDED != v::GIVEN_NEEDED { return v::State { phase: v::DOWN_PHASE, held: 0, handshakes: 0, given: d.given }.word(); }
        let Some(lan) = lan else { sex_pdx::serial_record!("[vpn.up] ok=0 reason=no_network_config"); return v::REFUSED };
        let psk = (d.given & v::GIVEN_PSK != 0).then_some(d.psk);
        let mut tunnel = sex_wg::Tunnel::new(d.private, d.peer, psk);
        let keepalive = (a & 0xffff) as u16;
        tunnel.set_persistent_keepalive((keepalive != 0).then_some(keepalive));
        let mut port = [0u8; 2];
        fresh(&mut port);
        let (local, prefix, dns) = self.lease.unwrap_or((lan.local, lan.prefix, lan.dns));
        let settings = Settings {
            lan: local, lan_prefix: prefix, lan_dns: dns, address: d.address, dns: d.dns,
            endpoint: d.endpoint, endpoint_port: d.port, listen_port: 49152 + (u16::from_le_bytes(port) & 0x3fff),
            mtu: ((a >> 16) & 0xffff) as u16,
        };
        let shim = Shim::new(tunnel, settings);
        let s = shim.settings();
        sex_pdx::serial_record!("[vpn.up] ok=1 endpoint={}.{}.{}.{}:{} address={}.{}.{}.{} dns={} lan={}.{}.{}.{}/{} mtu={} keepalive={} psk={} listen={}",
            s.endpoint[0], s.endpoint[1], s.endpoint[2], s.endpoint[3], s.endpoint_port, s.address[0], s.address[1], s.address[2], s.address[3],
            s.dns.is_some() as u8, s.lan[0], s.lan[1], s.lan[2], s.lan[3], s.lan_prefix, s.mtu, keepalive, psk.is_some() as u8, s.listen_port);
        self.shim = Some(shim);
        self.state().word()
    }

    /// The stack's DHCP lease (`Engine::open_lease`): the tunnel takes frames from the
    /// address the stack really sends from, and DNS to the resolver it really asks.
    pub fn set_lease(&mut self, lease: Option<sex_net::Lease>) {
        let lan = lease.map(|l| (l.address, l.prefix, l.dns.unwrap_or(l.gateway.unwrap_or(l.address))));
        if lan == self.lease || lan.is_none() { return; }
        self.lease = lan;
        let Some((local, prefix, dns)) = lan else { return };
        if let Some(s) = self.shim.as_mut() { s.set_lan(local, prefix, dns); }
        sex_pdx::serial_record!("[vpn.lan] address={}.{}.{}.{}/{} dns={}.{}.{}.{} tunnel={}", local[0], local[1], local[2], local[3], prefix, dns[0], dns[1], dns[2], dns[3], self.shim.is_some() as u8);
    }

    /// The link that carries the stack came or went.
    pub fn set_link(&mut self, up: bool) { self.link = up; }

    /// A frame the stack wants to send: true to send it as it is; false when the
    /// tunnel took it (its datagrams come from `take_out`).
    pub fn egress(&mut self, frame: &[u8]) -> bool {
        let Some(s) = self.shim.as_mut() else { return true };
        match s.egress(ms(), unix_ms(), frame, &mut fresh) { Egress::Pass => true, _ => false }
    }

    /// A frame from the link.
    pub fn ingress(&mut self, frame: &[u8]) -> Ingress {
        let Some(s) = self.shim.as_mut() else { return Ingress::Pass };
        let before = s.tunnel.up(ms());
        let r = s.ingress(ms(), unix_ms(), frame, &mut fresh);
        if !before && s.tunnel.up(ms()) {
            self.last_handshake = Some(ms());
            sex_pdx::serial_record!("[vpn.connected] handshakes={} held_flushed=1", s.stats().handshakes);
        }
        r
    }

    pub fn take_out(&mut self) -> Option<alloc::vec::Vec<u8>> { self.shim.as_mut()?.take_out() }
    pub fn put_back(&mut self, f: alloc::vec::Vec<u8>) { if let Some(s) = self.shim.as_mut() { s.put_back(f); } }

    /// Timers, and a status line now and then.
    pub fn tick(&mut self) {
        let Some(s) = self.shim.as_mut() else { return };
        let now = ms();
        s.tick(now, unix_ms(), &mut fresh);
        let st = s.stats();
        if now.saturating_sub(self.log_at) >= 10_000 && st != self.logged {
            self.log_at = now;
            self.logged = st;
            sex_pdx::serial_record!("[vpn.stats] up={} sent={} received={} sent_bytes={} received_bytes={} handshakes={} dns={} mss_clamped={} dropped={} refused={}",
                s.tunnel.up(now) as u8, st.sent, st.received, st.sent_bytes, st.received_bytes, st.handshakes, st.dns_redirected, st.mss_clamped, st.dropped, st.refused);
        }
    }
}
