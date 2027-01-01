// SPDX-License-Identifier: GPL-3.0-only
//! A WireGuard tunnel between a network stack's Ethernet frames and the link.
//!
//! The stack keeps its own LAN address and never learns about the tunnel. Frames it
//! sends to off-link IPv4 addresses are taken here: their source becomes the tunnel's
//! address, TCP SYNs have their MSS clamped to the tunnel MTU, and the IP packet goes
//! to the peer sealed in a UDP datagram, behind the same Ethernet header the stack
//! chose (so the gateway's MAC address comes from the stack's own ARP). Datagrams from
//! the peer are opened, their destination turned back into the LAN address, and given
//! to the stack as frames from the gateway. DNS questions to the LAN's resolver go to
//! the tunnel's resolver instead, and their answers come back as if from the LAN's,
//! so no name leaks outside the tunnel.
//!
//! On-link traffic (ARP, DHCP, the LAN subnet, multicast) passes untouched, as with
//! wg-quick's more specific subnet route. While the tunnel is up, IPv6 other than
//! link-local and multicast is dropped: this tunnel carries IPv4 only, and IPv6 would
//! leak around it.
//!
//! Address rewrites adjust the IP and TCP/UDP checksums incrementally (RFC 1624).
//! No I/O: the caller gives frames, wall-clock time and random bytes, and sends what
//! `take_out` returns.
use alloc::collections::VecDeque;
use alloc::vec::Vec;

use crate::{tai64n, Due, Error, Received, Tunnel, DATA_HEADER};

/// The largest Ethernet frame (without FCS) the link takes.
pub const MAX_FRAME: usize = 1514;
const ETH: usize = 14;
const OUTER: usize = ETH + 20 + 8;
/// The default tunnel MTU (wg-quick's for an IPv4 or IPv6 outer path).
pub const DEFAULT_MTU: u16 = 1420;
/// The most inner packets held while a handshake is under way.
pub const HELD_MAX: usize = 32;
/// The most frames waiting in `take_out`.
pub const OUT_MAX: usize = 64;

/// How the tunnel is set up (wg-quick's `[Interface]` and one `[Peer]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Settings {
    /// The stack's own LAN address and prefix length.
    pub lan: [u8; 4],
    pub lan_prefix: u8,
    /// The resolver the stack asks (its DNS server on the LAN).
    pub lan_dns: [u8; 4],
    /// `Address =` of the interface.
    pub address: [u8; 4],
    /// `DNS =`: where DNS questions go instead of `lan_dns`. None keeps `lan_dns`
    /// (questions to it are then on-link and pass outside the tunnel).
    pub dns: Option<[u8; 4]>,
    /// The peer's `Endpoint =`.
    pub endpoint: [u8; 4],
    pub endpoint_port: u16,
    /// Our outer UDP port.
    pub listen_port: u16,
    /// The tunnel MTU (inner IP packets).
    pub mtu: u16,
}

/// What became of a frame the stack sent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Egress {
    /// Not the tunnel's: send it as it is.
    Pass,
    /// Taken into the tunnel: what to send is in `take_out`.
    Tunnelled,
    /// Held until the handshake completes.
    Held,
    /// Dropped (IPv6 that would leak, too big, or refused by the tunnel).
    Dropped,
}

/// What became of a frame from the link.
#[derive(Debug, PartialEq, Eq)]
pub enum Ingress {
    /// Not the tunnel's: give it to the stack as it is.
    Pass,
    /// A packet from the tunnel: give this frame to the stack instead.
    Deliver(Vec<u8>),
    /// The tunnel's own traffic (handshake, keepalive, refused): nothing for the stack.
    Consumed,
}

/// Counters for status lines.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub sent: u64,
    pub received: u64,
    pub sent_bytes: u64,
    pub received_bytes: u64,
    pub handshakes: u64,
    pub dropped: u64,
    pub refused: u64,
    pub dns_redirected: u64,
    pub mss_clamped: u64,
}

pub struct Shim {
    pub tunnel: Tunnel,
    settings: Settings,
    /// The Ethernet header (gateway MAC, our MAC, IPv4) learned from the stack.
    header: Option<[u8; ETH]>,
    held: VecDeque<Vec<u8>>,
    out: VecDeque<Vec<u8>>,
    ip_id: u16,
    handshake_sent_at: Option<u64>,
    stats: Stats,
}

impl Shim {
    pub fn new(tunnel: Tunnel, settings: Settings) -> Self {
        let mut settings = settings;
        if settings.mtu == 0 || settings.mtu as usize > max_inner() {
            settings.mtu = DEFAULT_MTU.min(max_inner() as u16);
        }
        Self {
            tunnel,
            settings,
            header: None,
            held: VecDeque::new(),
            out: VecDeque::new(),
            ip_id: settings.listen_port,
            handshake_sent_at: None,
            stats: Stats::default(),
        }
    }
    pub fn settings(&self) -> &Settings {
        &self.settings
    }
    pub fn stats(&self) -> Stats {
        self.stats
    }
    pub fn held(&self) -> usize {
        self.held.len()
    }
    /// The next frame to send on the link, the tunnel's own before the stack's.
    pub fn take_out(&mut self) -> Option<Vec<u8>> {
        self.out.pop_front()
    }
    pub fn has_out(&self) -> bool {
        !self.out.is_empty()
    }
    /// A frame from `take_out` the link had no room for: it goes first next time.
    pub fn put_back(&mut self, frame: Vec<u8>) {
        self.out.push_front(frame);
    }
    /// When the last handshake was sent (ms), if one is out.
    pub fn handshake_sent_at(&self) -> Option<u64> {
        self.handshake_sent_at
    }
    /// The LAN address or resolver changed (new DHCP lease).
    pub fn set_lan(&mut self, lan: [u8; 4], prefix: u8, dns: [u8; 4]) {
        self.settings.lan = lan;
        self.settings.lan_prefix = prefix;
        self.settings.lan_dns = dns;
        self.header = None;
    }

    #[inline]
    fn on_link(&self, ip: [u8; 4]) -> bool {
        if ip == [255; 4] || ip[0] >= 224 || ip[0] == 127 || ip[..2] == [169, 254] {
            return true;
        }
        let p = self.settings.lan_prefix.min(32) as u32;
        let mask = if p == 0 { 0 } else { u32::MAX << (32 - p) };
        u32::from_be_bytes(ip) & mask == u32::from_be_bytes(self.settings.lan) & mask
    }

    /// A frame the stack wants to send. `now` is in milliseconds, `unix_ms` the wall
    /// clock (for handshake timestamps), `fresh` gives random bytes.
    pub fn egress(
        &mut self,
        now: u64,
        unix_ms: u64,
        frame: &[u8],
        fresh: &mut dyn FnMut(&mut [u8]),
    ) -> Egress {
        if frame.len() < ETH {
            return Egress::Pass;
        }
        match u16::from_be_bytes([frame[12], frame[13]]) {
            0x0800 => {}
            0x86DD => {
                // fe80::/10 and ff00::/8 stay on the link; anything else would leak.
                let dst = frame.get(ETH + 24..ETH + 26);
                return match dst {
                    Some([0xfe, b]) if b & 0xc0 == 0x80 => Egress::Pass,
                    Some([0xff, _]) => Egress::Pass,
                    _ => {
                        self.stats.dropped += 1;
                        Egress::Dropped
                    }
                };
            }
            _ => return Egress::Pass,
        }
        let ip = &frame[ETH..];
        let Some(h) = ipv4_header(ip) else {
            return Egress::Pass;
        };
        let dst: [u8; 4] = ip[16..20].try_into().unwrap();
        if dst == self.settings.endpoint {
            return Egress::Pass;
        }
        let proto = ip[9];
        let dport = l4_port(ip, h, 2);
        let dns = self
            .settings
            .dns
            .filter(|_| dst == self.settings.lan_dns && (proto == 17 || proto == 6) && dport == Some(53));
        if dns.is_none() && self.on_link(dst) {
            return Egress::Pass;
        }
        // Off-link from an address that isn't ours: never around the tunnel (no leak).
        if ip[12..16] != self.settings.lan {
            self.stats.dropped += 1;
            return Egress::Dropped;
        }
        let total = u16::from_be_bytes([ip[2], ip[3]]) as usize;
        if total < h || total > ip.len() || total > self.settings.mtu as usize {
            self.stats.dropped += 1;
            return Egress::Dropped;
        }
        let eth_hdr: [u8; ETH] = frame[..ETH].try_into().unwrap();
        self.header = Some(eth_hdr);
        let address = self.settings.address;
        let mss_limit = self.settings.mtu.saturating_sub(40);

        // Hot path: tunnel is up -> allocate ONE final Ethernet+IP+UDP+WG frame, rewrite
        // and encrypt in place with zero intermediate buffers.
        if self.tunnel.up(now) {
            if let Some(wg_len) = Tunnel::sealed_len(total) {
                let frame_len = OUTER + wg_len;
                if frame_len <= MAX_FRAME {
                    let mut out = Vec::with_capacity(frame_len);
                    out.extend_from_slice(&[0u8; OUTER + DATA_HEADER]);
                    out.extend_from_slice(&ip[..total]);
                    out.resize(frame_len, 0);
                    {
                        let inner = &mut out[OUTER + DATA_HEADER..OUTER + DATA_HEADER + total];
                        rewrite_addr(inner, 12, address);
                        if let Some(d) = dns {
                            rewrite_addr(inner, 16, d);
                            self.stats.dns_redirected += 1;
                        }
                        if proto == 6 && clamp_mss(inner, mss_limit) {
                            self.stats.mss_clamped += 1;
                        }
                    }
                    match self.tunnel.seal_in_place(now, &mut out[OUTER..], total) {
                        Ok(written) => {
                            debug_assert_eq!(written, wg_len);
                            self.stats.sent += 1;
                            self.stats.sent_bytes += total as u64;
                            self.write_outer_headers(&mut out, eth_hdr, written);
                            if self.out.len() >= OUT_MAX {
                                self.out.pop_front();
                                self.stats.dropped += 1;
                            }
                            self.out.push_back(out);
                            return Egress::Tunnelled;
                        }
                        Err(Error::NoSession) => {
                            let packet =
                                out[OUTER + DATA_HEADER..OUTER + DATA_HEADER + total].to_vec();
                            return self.hold_and_handshake(now, unix_ms, packet, fresh);
                        }
                        Err(_) => {
                            self.stats.refused += 1;
                            return Egress::Dropped;
                        }
                    }
                }
            }
        }

        // Cold path: no active session yet -> copy inner packet, rewrite, hold, handshake.
        let mut packet = ip[..total].to_vec();
        rewrite_addr(&mut packet, 12, address);
        if let Some(d) = dns {
            rewrite_addr(&mut packet, 16, d);
            self.stats.dns_redirected += 1;
        }
        if proto == 6 && clamp_mss(&mut packet, mss_limit) {
            self.stats.mss_clamped += 1;
        }
        self.seal(now, unix_ms, packet, fresh)
    }

    fn hold_and_handshake(
        &mut self,
        now: u64,
        unix_ms: u64,
        packet: Vec<u8>,
        fresh: &mut dyn FnMut(&mut [u8]),
    ) -> Egress {
        if self.held.len() >= HELD_MAX {
            self.held.pop_front();
            self.stats.dropped += 1;
        }
        self.held.push_back(packet);
        if self
            .handshake_sent_at
            .is_none_or(|at| now.saturating_sub(at) >= crate::REKEY_TIMEOUT)
        {
            self.handshake(now, unix_ms, fresh);
        }
        Egress::Held
    }

    fn seal(
        &mut self,
        now: u64,
        unix_ms: u64,
        packet: Vec<u8>,
        fresh: &mut dyn FnMut(&mut [u8]),
    ) -> Egress {
        match self.tunnel.send(now, &packet) {
            Ok(msg) => {
                self.stats.sent += 1;
                self.stats.sent_bytes += packet.len() as u64;
                self.push_udp(&msg);
                Egress::Tunnelled
            }
            Err(Error::NoSession) => self.hold_and_handshake(now, unix_ms, packet, fresh),
            Err(_) => {
                self.stats.refused += 1;
                Egress::Dropped
            }
        }
    }

    fn handshake(&mut self, now: u64, unix_ms: u64, fresh: &mut dyn FnMut(&mut [u8])) {
        if self.header.is_none() {
            return;
        }
        let mut eph = [0u8; 32];
        fresh(&mut eph);
        let mut idx = [0u8; 4];
        fresh(&mut idx);
        let msg = self.tunnel.initiate(
            now,
            eph,
            u32::from_le_bytes(idx),
            tai64n(unix_ms / 1000, ((unix_ms % 1000) * 1_000_000) as u32),
        );
        self.handshake_sent_at = Some(now);
        self.stats.handshakes += 1;
        self.push_udp(&msg);
    }

    /// Start the handshake now rather than on the first packet. Needs the gateway's
    /// Ethernet header: give it the stack's ARP-resolved gateway MAC and our own.
    pub fn connect(
        &mut self,
        now: u64,
        unix_ms: u64,
        gateway_mac: [u8; 6],
        our_mac: [u8; 6],
        fresh: &mut dyn FnMut(&mut [u8]),
    ) {
        let mut h = [0u8; ETH];
        h[..6].copy_from_slice(&gateway_mac);
        h[6..12].copy_from_slice(&our_mac);
        h[12..].copy_from_slice(&[8, 0]);
        self.header = Some(h);
        self.handshake(now, unix_ms, fresh);
    }

    #[inline]
    fn learn_header_from_ingress(&mut self, frame: &[u8]) {
        if self.header.is_none() {
            let mut hd = [0u8; ETH];
            hd[..6].copy_from_slice(&frame[6..12]);
            hd[6..12].copy_from_slice(&frame[..6]);
            hd[12..].copy_from_slice(&[8, 0]);
            self.header = Some(hd);
        }
    }

    /// A frame from the link.
    pub fn ingress(
        &mut self,
        now: u64,
        _unix_ms: u64,
        frame: &[u8],
        fresh: &mut dyn FnMut(&mut [u8]),
    ) -> Ingress {
        if frame.len() < OUTER || frame[12..14] != [8, 0] {
            return Ingress::Pass;
        }
        let ip = &frame[ETH..];
        let Some(h) = ipv4_header(ip) else {
            return Ingress::Pass;
        };
        if ip[9] != 17
            || ip[12..16] != self.settings.endpoint
            || ip[16..20] != self.settings.lan
        {
            return Ingress::Pass;
        }
        if l4_port(ip, h, 0) != Some(self.settings.endpoint_port)
            || l4_port(ip, h, 2) != Some(self.settings.listen_port)
        {
            return Ingress::Pass;
        }
        if u16::from_be_bytes([ip[6], ip[7]]) & 0x3fff != 0 {
            return Ingress::Pass;
        }
        let total = u16::from_be_bytes([ip[2], ip[3]]) as usize;
        if ip.len() < h + 8 || total < h + 8 || total > ip.len() {
            self.stats.refused += 1;
            return Ingress::Consumed;
        }
        let udp_len = u16::from_be_bytes([ip[h + 4], ip[h + 5]]) as usize;
        if udp_len < 8 || h + udp_len > total {
            self.stats.refused += 1;
            return Ingress::Consumed;
        }
        let payload = &ip[h + 8..h + udp_len];

        // Hot path: transport data packet (type 4) -> open directly into one output Ethernet frame.
        if payload.first() == Some(&4) && payload.len() >= DATA_HEADER + 16 {
            let ct_len = payload.len() - DATA_HEADER - 16;
            if ct_len == 0 {
                // Keepalive: zero heap allocations!
                if self.tunnel.open_into(now, payload, &mut []).is_err() {
                    self.stats.refused += 1;
                    return Ingress::Consumed;
                }
                self.learn_header_from_ingress(frame);
                if self.tunnel.up(now) {
                    self.flush(now);
                }
                return Ingress::Consumed;
            }
            let mut out = Vec::with_capacity(ETH + ct_len);
            out.extend_from_slice(&frame[..6]);
            out.extend_from_slice(&frame[6..12]);
            out.extend_from_slice(&[8, 0]);
            out.extend_from_slice(&payload[DATA_HEADER..DATA_HEADER + ct_len]);
            let opened = match self.tunnel.open_copied_ciphertext(now, payload, &mut out[ETH..]) {
                Ok(v) => v,
                Err(_) => {
                    self.stats.refused += 1;
                    return Ingress::Consumed;
                }
            };
            self.learn_header_from_ingress(frame);
            let Some(inner_len) = opened else {
                if self.tunnel.up(now) {
                    self.flush(now);
                }
                return Ingress::Consumed;
            };
            out.truncate(ETH + inner_len);
            self.stats.received += 1;
            self.stats.received_bytes += inner_len as u64;
            let p = &mut out[ETH..];
            let Some(ph) = ipv4_header(p) else {
                return Ingress::Consumed;
            };
            if p[16..20] != self.settings.address {
                self.stats.refused += 1;
                return Ingress::Consumed;
            }
            rewrite_addr(p, 16, self.settings.lan);
            if let Some(d) = self.settings.dns {
                if p[12..16] == d && (p[9] == 17 || p[9] == 6) && l4_port(p, ph, 0) == Some(53) {
                    let lan_dns = self.settings.lan_dns;
                    rewrite_addr(p, 12, lan_dns);
                }
            }
            return Ingress::Deliver(out);
        }

        // Control path: handshake initiation/response/cookie.
        let received = match self.tunnel.receive(now, payload, fresh) {
            Ok(r) => r,
            Err(_) => {
                self.stats.refused += 1;
                return Ingress::Consumed;
            }
        };
        self.learn_header_from_ingress(frame);
        match received {
            Received::Packet(mut p) => {
                self.stats.received += 1;
                self.stats.received_bytes += p.len() as u64;
                let Some(ph) = ipv4_header(&p) else {
                    return Ingress::Consumed;
                };
                if p[16..20] != self.settings.address {
                    self.stats.refused += 1;
                    return Ingress::Consumed;
                }
                rewrite_addr(&mut p, 16, self.settings.lan);
                if let Some(d) = self.settings.dns {
                    if p[12..16] == d && (p[9] == 17 || p[9] == 6) && l4_port(&p, ph, 0) == Some(53)
                    {
                        let lan_dns = self.settings.lan_dns;
                        rewrite_addr(&mut p, 12, lan_dns);
                    }
                }
                let mut out = Vec::with_capacity(ETH + p.len());
                out.extend_from_slice(&frame[..6]);
                out.extend_from_slice(&frame[6..12]);
                out.extend_from_slice(&[8, 0]);
                out.extend_from_slice(&p);
                Ingress::Deliver(out)
            }
            Received::Reply(msg) => {
                self.push_udp(&msg);
                if self.tunnel.up(now) {
                    self.handshake_sent_at = None;
                    self.flush(now);
                }
                Ingress::Consumed
            }
            Received::Keepalive | Received::Cookie => {
                if self.tunnel.up(now) {
                    self.flush(now);
                }
                Ingress::Consumed
            }
        }
    }

    fn flush(&mut self, now: u64) {
        while let Some(p) = self.held.pop_front() {
            if let (Some(header), Some(wg_len)) = (self.header, Tunnel::sealed_len(p.len())) {
                if OUTER + wg_len <= MAX_FRAME {
                    let mut out = Vec::with_capacity(OUTER + wg_len);
                    out.extend_from_slice(&[0u8; OUTER + DATA_HEADER]);
                    out.extend_from_slice(&p);
                    out.resize(OUTER + wg_len, 0);
                    match self.tunnel.seal_in_place(now, &mut out[OUTER..], p.len()) {
                        Ok(written) => {
                            self.stats.sent += 1;
                            self.stats.sent_bytes += p.len() as u64;
                            self.write_outer_headers(&mut out, header, written);
                            if self.out.len() >= OUT_MAX {
                                self.out.pop_front();
                                self.stats.dropped += 1;
                            }
                            self.out.push_back(out);
                            continue;
                        }
                        Err(Error::NoSession) => {
                            self.held.push_front(p);
                            break;
                        }
                        Err(_) => {
                            self.stats.refused += 1;
                            continue;
                        }
                    }
                }
            }
            match self.tunnel.send(now, &p) {
                Ok(msg) => {
                    self.stats.sent += 1;
                    self.stats.sent_bytes += p.len() as u64;
                    self.push_udp(&msg);
                }
                Err(Error::NoSession) => {
                    self.held.push_front(p);
                    break;
                }
                Err(_) => self.stats.refused += 1,
            }
        }
    }

    /// Run the timers: call every so often (a few times a second is plenty).
    pub fn tick(&mut self, now: u64, unix_ms: u64, fresh: &mut dyn FnMut(&mut [u8])) {
        match self.tunnel.tick(now) {
            Some(Due::Handshake) => self.handshake(now, unix_ms, fresh),
            Some(Due::Keepalive(msg)) => self.push_udp(&msg),
            Some(Due::GiveUp) => {
                self.stats.dropped += self.held.len() as u64;
                self.held.clear();
                self.handshake_sent_at = None;
            }
            None => {}
        }
    }

    /// Write Ethernet + IPv4 + UDP headers and checksums into `f[..OUTER]` for a WireGuard
    /// payload already placed at `f[OUTER..OUTER + msg_len]`.
    #[inline]
    fn write_outer_headers(&mut self, f: &mut [u8], header: [u8; ETH], msg_len: usize) {
        let s = &self.settings;
        f[..ETH].copy_from_slice(&header);
        let total = (20 + 8 + msg_len) as u16;
        self.ip_id = self.ip_id.wrapping_add(1);
        let mut ip = [0u8; 20];
        ip[0] = 0x45;
        ip[2..4].copy_from_slice(&total.to_be_bytes());
        ip[4..6].copy_from_slice(&self.ip_id.to_be_bytes());
        ip[6] = 0x40; // don't fragment
        ip[8] = 64;
        ip[9] = 17;
        ip[12..16].copy_from_slice(&s.lan);
        ip[16..20].copy_from_slice(&s.endpoint);
        let c = !fold_u64(sum_u64(&ip, 0));
        ip[10..12].copy_from_slice(&c.to_be_bytes());
        f[ETH..ETH + 20].copy_from_slice(&ip);

        let udp_len = (8 + msg_len) as u16;
        let mut udp = [0u8; 8];
        udp[..2].copy_from_slice(&s.listen_port.to_be_bytes());
        udp[2..4].copy_from_slice(&s.endpoint_port.to_be_bytes());
        udp[4..6].copy_from_slice(&udp_len.to_be_bytes());
        let mut acc = sum_u64(&s.lan, 0);
        acc = sum_u64(&s.endpoint, acc);
        acc += 17 + udp_len as u64;
        acc = sum_u64(&udp, acc);
        acc = sum_u64(&f[OUTER..OUTER + msg_len], acc);
        let c = match !fold_u64(acc) {
            0 => 0xffff,
            c => c,
        };
        udp[6..8].copy_from_slice(&c.to_be_bytes());
        f[ETH + 20..OUTER].copy_from_slice(&udp);
    }

    /// Wrap a WireGuard message in UDP/IPv4/Ethernet for the peer.
    fn push_udp(&mut self, msg: &[u8]) {
        let Some(header) = self.header else { return };
        if OUTER + msg.len() > MAX_FRAME {
            self.stats.dropped += 1;
            return;
        }
        if self.out.len() >= OUT_MAX {
            self.out.pop_front();
            self.stats.dropped += 1;
        }
        let mut f = Vec::with_capacity(OUTER + msg.len());
        f.extend_from_slice(&[0u8; OUTER]);
        f.extend_from_slice(msg);
        self.write_outer_headers(&mut f, header, msg.len());
        self.out.push_back(f);
    }
}

/// The largest inner packet whose sealed datagram fits one Ethernet frame.
pub const fn max_inner() -> usize {
    (MAX_FRAME - OUTER - DATA_HEADER - 16) / 16 * 16
}

#[inline]
fn ipv4_header(ip: &[u8]) -> Option<usize> {
    if ip.len() < 20 || ip[0] >> 4 != 4 {
        return None;
    }
    let h = ((ip[0] & 15) as usize) * 4;
    if h < 20 || ip.len() < h {
        return None;
    }
    Some(h)
}

/// A TCP/UDP port (`at` 0 = source, 2 = destination) of an unfragmented-first packet.
#[inline]
fn l4_port(ip: &[u8], h: usize, at: usize) -> Option<u16> {
    if u16::from_be_bytes([ip[6], ip[7]]) & 0x1fff != 0 {
        return None;
    }
    let b = ip.get(h + at..h + at + 2)?;
    Some(u16::from_be_bytes([b[0], b[1]]))
}

/// 4x-unrolled 64-bit one's-complement checksum accumulator (bit-exact with RFC 1071).
#[inline]
fn sum_u64(data: &[u8], mut acc: u64) -> u64 {
    let mut chunks16 = data.chunks_exact(16);
    for c in &mut chunks16 {
        let w0 = u32::from_be_bytes([c[0], c[1], c[2], c[3]]) as u64;
        let w1 = u32::from_be_bytes([c[4], c[5], c[6], c[7]]) as u64;
        let w2 = u32::from_be_bytes([c[8], c[9], c[10], c[11]]) as u64;
        let w3 = u32::from_be_bytes([c[12], c[13], c[14], c[15]]) as u64;
        acc += w0 + w1 + w2 + w3;
    }
    let mut chunks4 = chunks16.remainder().chunks_exact(4);
    for c in &mut chunks4 {
        acc += u32::from_be_bytes([c[0], c[1], c[2], c[3]]) as u64;
    }
    let mut chunks2 = chunks4.remainder().chunks_exact(2);
    for c in &mut chunks2 {
        acc += u16::from_be_bytes([c[0], c[1]]) as u64;
    }
    if let [b] = chunks2.remainder() {
        acc += (*b as u64) << 8;
    }
    acc
}

#[inline(always)]
fn fold_u64(acc: u64) -> u16 {
    let s = (acc & 0xffff_ffff) + (acc >> 32);
    let s = (s & 0xffff) + (s >> 16);
    let s = (s & 0xffff) + (s >> 16);
    ((s & 0xffff) + (s >> 16)) as u16
}

/// RFC 1624 eqn. 3: HC' = ~(~HC + ~m + m'), for 16-bit words `old` -> `new`.
#[inline]
fn adjust(check: u16, old: &[u8], new: &[u8]) -> u16 {
    let mut acc = !check as u64;
    for (o, n) in old.chunks_exact(2).zip(new.chunks_exact(2)) {
        acc += !u16::from_be_bytes([o[0], o[1]]) as u64;
        acc += u16::from_be_bytes([n[0], n[1]]) as u64;
    }
    !fold_u64(acc)
}

#[inline(always)]
fn read16(p: &[u8], at: usize) -> u16 {
    u16::from_be_bytes([p[at], p[at + 1]])
}
#[inline(always)]
fn write16(p: &mut [u8], at: usize, v: u16) {
    p[at..at + 2].copy_from_slice(&v.to_be_bytes());
}

/// Replace the IPv4 address at `at` (12 source, 16 destination), keeping the IP and
/// TCP/UDP checksums right.
fn rewrite_addr(p: &mut [u8], at: usize, new: [u8; 4]) {
    if p.len() < 20 || at + 4 > p.len() {
        return;
    }
    let h = ((p[0] & 15) as usize) * 4;
    if h < 20 || h > p.len() {
        return;
    }
    let old: [u8; 4] = p[at..at + 4].try_into().unwrap();
    if old == new {
        return;
    }
    p[at..at + 4].copy_from_slice(&new);
    let c = adjust(read16(p, 10), &old, &new);
    write16(p, 10, c);
    // Only the first fragment carries the L4 header (and its checksum).
    if read16(p, 6) & 0x1fff != 0 {
        return;
    }
    let at = match p[9] {
        6 => h + 16,
        17 => h + 6,
        _ => return,
    };
    if p.len() < at + 2 {
        return;
    }
    let check = read16(p, at);
    if p[9] == 17 && check == 0 {
        return;
    } // UDP without a checksum
    let mut c = adjust(check, &old, &new);
    if p[9] == 17 && c == 0 {
        c = 0xffff;
    }
    write16(p, at, c);
}

/// Lower a TCP SYN's MSS option to `mss`. True if it changed.
fn clamp_mss(p: &mut [u8], mss: u16) -> bool {
    if p.len() < 20 {
        return false;
    }
    let h = ((p[0] & 15) as usize) * 4;
    if h < 20 || read16(p, 6) & 0x1fff != 0 || p.len() < h + 20 || p[h + 13] & 0x02 == 0 {
        return false;
    }
    let off = ((p[h + 12] >> 4) as usize) * 4;
    if off < 20 || p.len() < h + off {
        return false;
    }
    let mut i = h + 20;
    while i < h + off {
        match p[i] {
            0 => break,
            1 => i += 1,
            kind => {
                if i + 1 >= h + off {
                    break;
                }
                let len = p[i + 1] as usize;
                if len < 2 || i + len > h + off {
                    break;
                }
                if kind == 2 && len == 4 {
                    let old = read16(p, i + 2);
                    if old <= mss {
                        return false;
                    }
                    let mut w = [0u8; 2];
                    w.copy_from_slice(&p[i + 2..i + 4]);
                    write16(p, i + 2, mss);
                    let c = adjust(read16(p, h + 16), &w, &mss.to_be_bytes());
                    write16(p, h + 16, c);
                    return true;
                }
                i += len;
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::public_key;
    use alloc::vec;

    const GW: [u8; 6] = [0x02, 0, 0, 0, 0, 1];
    const ME: [u8; 6] = [0x02, 0, 0, 0, 0, 2];

    fn rng(seed: u8) -> impl FnMut(&mut [u8]) {
        let mut n = seed;
        move |b: &mut [u8]| {
            for x in b.iter_mut() {
                n = n.wrapping_mul(29).wrapping_add(11);
                *x = n;
            }
        }
    }

    fn settings() -> Settings {
        Settings {
            lan: [192, 168, 1, 20],
            lan_prefix: 24,
            lan_dns: [192, 168, 1, 1],
            address: [10, 66, 0, 2],
            dns: Some([10, 66, 0, 1]),
            endpoint: [203, 0, 113, 7],
            endpoint_port: 51820,
            listen_port: 40001,
            mtu: DEFAULT_MTU,
        }
    }

    /// A full-check IPv4 packet with a TCP or UDP header.
    fn packet(
        proto: u8,
        src: [u8; 4],
        dst: [u8; 4],
        sport: u16,
        dport: u16,
        payload: &[u8],
        syn_mss: Option<u16>,
    ) -> Vec<u8> {
        let l4 = if proto == 6 {
            20 + if syn_mss.is_some() { 4 } else { 0 }
        } else {
            8
        };
        let total = 20 + l4 + payload.len();
        let mut p = vec![0u8; total];
        p[0] = 0x45;
        write16(&mut p, 2, total as u16);
        p[8] = 64;
        p[9] = proto;
        p[12..16].copy_from_slice(&src);
        p[16..20].copy_from_slice(&dst);
        write16(&mut p, 20, sport);
        write16(&mut p, 22, dport);
        if proto == 6 {
            p[32] = ((l4 / 4) as u8) << 4;
            p[33] = if syn_mss.is_some() { 0x02 } else { 0x18 };
            if let Some(m) = syn_mss {
                p[40] = 2;
                p[41] = 4;
                write16(&mut p, 42, m);
            }
        } else {
            write16(&mut p, 24, (8 + payload.len()) as u16);
        }
        p[20 + l4..].copy_from_slice(payload);
        fix(&mut p);
        p
    }
    fn fix(p: &mut [u8]) {
        write16(p, 10, 0);
        let c = !fold_u64(sum_u64(&p[..20], 0));
        write16(p, 10, c);
        let at = if p[9] == 6 { 36 } else { 26 };
        write16(p, at, 0);
        let mut acc = sum_u64(&p[12..20], 0) + p[9] as u64 + (p.len() - 20) as u64;
        acc = sum_u64(&p[20..], acc);
        let c = !fold_u64(acc);
        write16(p, at, c);
    }
    /// True when both checksums of `p` verify.
    fn valid(p: &[u8]) -> bool {
        if fold_u64(sum_u64(&p[..20], 0)) != 0xffff {
            return false;
        }
        let mut acc = sum_u64(&p[12..20], 0) + p[9] as u64 + (p.len() - 20) as u64;
        acc = sum_u64(&p[20..], acc);
        fold_u64(acc) == 0xffff
    }
    fn frame(dst_mac: [u8; 6], src_mac: [u8; 6], ether: u16, body: &[u8]) -> Vec<u8> {
        let mut f = Vec::new();
        f.extend_from_slice(&dst_mac);
        f.extend_from_slice(&src_mac);
        f.extend_from_slice(&ether.to_be_bytes());
        f.extend_from_slice(body);
        f
    }

    /// The peer: a Tunnel with the other keys, fed the UDP payloads of our frames.
    struct Peer {
        t: Tunnel,
    }
    impl Peer {
        fn take(&mut self, now: u64, f: &[u8]) -> Received {
            assert_eq!(&f[..6], &GW);
            assert_eq!(&f[6..12], &ME);
            let ip = &f[ETH..];
            assert!(fold_u64(sum_u64(&ip[..20], 0)) == 0xffff, "outer IP checksum");
            let mut acc = sum_u64(&ip[12..20], 0) + 17 + (ip.len() - 20) as u64;
            acc = sum_u64(&ip[20..], acc);
            assert_eq!(fold_u64(acc), 0xffff, "outer UDP checksum");
            assert_eq!(&ip[12..16], &settings().lan);
            assert_eq!(&ip[16..20], &settings().endpoint);
            assert_eq!(read16(ip, 20), 40001);
            assert_eq!(read16(ip, 22), 51820);
            self.t.receive(now, &ip[28..], &mut rng(5)).expect("peer refused")
        }
        /// A datagram from the peer as the link would deliver it.
        fn to_us(&self, msg: &[u8]) -> Vec<u8> {
            let s = settings();
            let mut udp = vec![0u8; 8 + msg.len()];
            write16(&mut udp, 0, 51820);
            write16(&mut udp, 2, 40001);
            write16(&mut udp, 4, (8 + msg.len()) as u16);
            udp[8..].copy_from_slice(msg);
            let mut ip = vec![0u8; 20];
            ip[0] = 0x45;
            write16(&mut ip, 2, (20 + udp.len()) as u16);
            ip[8] = 60;
            ip[9] = 17;
            ip[12..16].copy_from_slice(&s.endpoint);
            ip[16..20].copy_from_slice(&s.lan);
            ip.extend_from_slice(&udp);
            frame(ME, GW, 0x0800, &ip)
        }
    }

    fn pair() -> (Shim, Peer) {
        let ours = [7u8; 32];
        let theirs = [8u8; 32];
        let shim = Shim::new(Tunnel::new(ours, public_key(&theirs), None), settings());
        (shim, Peer { t: Tunnel::new(theirs, public_key(&ours), None) })
    }

    #[test]
    fn checksum_rewrites_match_a_full_recompute() {
        for proto in [6u8, 17] {
            let mut p = packet(
                proto,
                [192, 168, 1, 20],
                [93, 184, 216, 34],
                50000,
                443,
                b"hello tunnel",
                None,
            );
            rewrite_addr(&mut p, 12, [10, 66, 0, 2]);
            assert!(valid(&p), "proto {proto}");
            let mut q = p.clone();
            fix(&mut q);
            assert_eq!(p, q);
        }
        let mut s = packet(6, [192, 168, 1, 20], [1, 1, 1, 1], 50000, 443, &[], Some(1460));
        assert!(clamp_mss(&mut s, 1380));
        assert_eq!(read16(&s, 42), 1380);
        assert!(valid(&s));
        assert!(!clamp_mss(&mut s, 1400), "a smaller MSS stays");
    }

    #[test]
    fn traffic_goes_through_the_tunnel_both_ways() {
        let (mut shim, mut peer) = pair();
        let mut r = rng(1);
        let syn = packet(
            6,
            [192, 168, 1, 20],
            [93, 184, 216, 34],
            50000,
            443,
            &[],
            Some(1460),
        );
        assert_eq!(
            shim.egress(0, 1_700_000_000_000, &frame(GW, ME, 0x0800, &syn), &mut r),
            Egress::Held
        );
        // The handshake initiation went out; the peer answers it.
        let init = shim.take_out().unwrap();
        assert!(shim.take_out().is_none());
        let Received::Reply(resp) = peer.take(1, &init) else {
            panic!()
        };
        assert_eq!(
            shim.ingress(2, 1_700_000_000_002, &peer.to_us(&resp), &mut r),
            Ingress::Consumed
        );
        // The confirming keepalive, then the held SYN, rewritten and clamped.
        let keep = shim.take_out().unwrap();
        assert_eq!(peer.take(3, &keep), Received::Keepalive);
        let Received::Packet(inner) = peer.take(3, &shim.take_out().unwrap()) else {
            panic!()
        };
        assert_eq!(&inner[12..16], &[10, 66, 0, 2]);
        assert_eq!(read16(&inner, 42), 1380);
        assert!(valid(&inner));
        assert_eq!(shim.stats().mss_clamped, 1);
        // The answer comes back to the stack's LAN address, from the gateway's MAC.
        let reply = packet(6, [93, 184, 216, 34], [10, 66, 0, 2], 443, 50000, b"data", None);
        let sealed = peer.t.send(4, &reply).unwrap();
        let Ingress::Deliver(f) = shim.ingress(5, 0, &peer.to_us(&sealed), &mut r) else {
            panic!()
        };
        assert_eq!(&f[..6], &ME);
        assert_eq!(&f[6..12], &GW);
        assert_eq!(&f[ETH + 16..ETH + 20], &[192, 168, 1, 20]);
        assert!(valid(&f[ETH..]));
        // Next packets go straight through.
        let ack = packet(6, [192, 168, 1, 20], [93, 184, 216, 34], 50000, 443, b"more", None);
        assert_eq!(
            shim.egress(6, 0, &frame(GW, ME, 0x0800, &ack), &mut r),
            Egress::Tunnelled
        );
        let Received::Packet(inner) = peer.take(7, &shim.take_out().unwrap()) else {
            panic!()
        };
        assert!(valid(&inner));
    }

    #[test]
    fn dns_goes_to_the_tunnel_resolver_and_answers_look_local() {
        let (mut shim, mut peer) = pair();
        let mut r = rng(2);
        shim.connect(0, 1_700_000_000_000, GW, ME, &mut r);
        let Received::Reply(resp) = peer.take(1, &shim.take_out().unwrap()) else {
            panic!()
        };
        shim.ingress(2, 0, &peer.to_us(&resp), &mut r);
        assert_eq!(peer.take(3, &shim.take_out().unwrap()), Received::Keepalive);
        let q = packet(
            17,
            [192, 168, 1, 20],
            [192, 168, 1, 1],
            40500,
            53,
            b"\x12\x34question",
            None,
        );
        assert_eq!(
            shim.egress(4, 0, &frame(GW, ME, 0x0800, &q), &mut r),
            Egress::Tunnelled
        );
        let Received::Packet(inner) = peer.take(5, &shim.take_out().unwrap()) else {
            panic!()
        };
        assert_eq!(&inner[16..20], &[10, 66, 0, 1]);
        assert!(valid(&inner));
        let a = packet(
            17,
            [10, 66, 0, 1],
            [10, 66, 0, 2],
            53,
            40500,
            b"\x12\x34answer",
            None,
        );
        let sealed = peer.t.send(6, &a).unwrap();
        let Ingress::Deliver(f) = shim.ingress(6, 0, &peer.to_us(&sealed), &mut r) else {
            panic!()
        };
        assert_eq!(&f[ETH + 12..ETH + 16], &[192, 168, 1, 1]);
        assert_eq!(&f[ETH + 16..ETH + 20], &[192, 168, 1, 20]);
        assert!(valid(&f[ETH..]));
        assert_eq!(shim.stats().dns_redirected, 1);
    }

    #[test]
    fn on_link_and_leaking_traffic() {
        let (mut shim, _) = pair();
        let mut r = rng(3);
        let lan = packet(17, [192, 168, 1, 20], [192, 168, 1, 50], 1000, 2000, b"x", None);
        assert_eq!(shim.egress(0, 0, &frame(GW, ME, 0x0800, &lan), &mut r), Egress::Pass);
        let dhcp = packet(17, [192, 168, 1, 20], [255, 255, 255, 255], 68, 67, b"x", None);
        assert_eq!(shim.egress(0, 0, &frame(GW, ME, 0x0800, &dhcp), &mut r), Egress::Pass);
        assert_eq!(
            shim.egress(0, 0, &frame(GW, ME, 0x0806, &[0; 28]), &mut r),
            Egress::Pass
        );
        let mut v6 = vec![0u8; 40];
        v6[0] = 0x60;
        v6[24] = 0x26;
        v6[25] = 0x07;
        assert_eq!(
            shim.egress(0, 0, &frame(GW, ME, 0x86DD, &v6), &mut r),
            Egress::Dropped
        );
        v6[24] = 0xfe;
        v6[25] = 0x80;
        assert_eq!(
            shim.egress(0, 0, &frame(GW, ME, 0x86DD, &v6), &mut r),
            Egress::Pass
        );
        // Too big for the tunnel MTU.
        let big = packet(
            17,
            [192, 168, 1, 20],
            [8, 8, 8, 8],
            1000,
            2000,
            &[0; 1450],
            None,
        );
        assert_eq!(
            shim.egress(0, 0, &frame(GW, ME, 0x0800, &big), &mut r),
            Egress::Dropped
        );
        // A stranger's datagram is the stack's.
        let other = packet(17, [8, 8, 8, 8], [192, 168, 1, 20], 51820, 40001, b"zz", None);
        assert_eq!(
            shim.ingress(0, 0, &frame(ME, GW, 0x0800, &other), &mut r),
            Ingress::Pass
        );
        assert_eq!(max_inner(), 1440);
    }

    #[test]
    fn a_new_dhcp_address_is_the_one_tunnelled() {
        let (mut shim, _) = pair();
        let mut r = rng(4);
        let from_lease = packet(
            6,
            [172, 20, 10, 5],
            [93, 184, 215, 14],
            50000,
            80,
            &[],
            Some(1460),
        );
        // Before the lease is known the frame is not from our address: dropped, not leaked.
        assert_eq!(
            shim.egress(0, 0, &frame(GW, ME, 0x0800, &from_lease), &mut r),
            Egress::Dropped
        );
        shim.set_lan([172, 20, 10, 5], 28, [172, 20, 10, 1]);
        assert_eq!(
            shim.egress(1, 1_700_000_000_000, &frame(GW, ME, 0x0800, &from_lease), &mut r),
            Egress::Held
        );
        assert_eq!(shim.stats().handshakes, 1);
        let init = shim.take_out().unwrap();
        assert_eq!(&init[ETH + 12..ETH + 16], &[172, 20, 10, 5]);
    }

    #[test]
    fn malformed_short_and_ip_option_frames_do_not_panic_or_poison_header() {
        let (mut shim, _peer) = pair();
        let mut r = rng(9);

        // 1) Egress IPv4 with total_len = 0 (< 20): must drop cleanly without panicking in rewrite_addr.
        let mut zero_total = packet(17, [192, 168, 1, 20], [8, 8, 8, 8], 1000, 2000, b"hi", None);
        write16(&mut zero_total, 2, 0);
        assert_eq!(
            shim.egress(0, 0, &frame(GW, ME, 0x0800, &zero_total), &mut r),
            Egress::Dropped
        );

        // 2) Egress IPv4 with total_len = 10 (< IHL 20): must drop cleanly.
        let mut short_total = packet(17, [192, 168, 1, 20], [8, 8, 8, 8], 1000, 2000, b"hi", None);
        write16(&mut short_total, 2, 10);
        assert_eq!(
            shim.egress(0, 0, &frame(GW, ME, 0x0800, &short_total), &mut r),
            Egress::Dropped
        );

        // 3) Egress IPv4 with total_len > actual slice length (truncated): must drop cleanly.
        let mut trunc_total = packet(17, [192, 168, 1, 20], [8, 8, 8, 8], 1000, 2000, b"hi", None);
        write16(&mut trunc_total, 2, 500);
        assert_eq!(
            shim.egress(0, 0, &frame(GW, ME, 0x0800, &trunc_total), &mut r),
            Egress::Dropped
        );

        // 4) Ingress 42-byte Ethernet frame with IHL=6 (24-byte IP header + only 4 bytes of UDP):
        // previously panicked indexing ip[h + 4..h + 6] out of bounds!
        let s = settings();
        let mut ip_opts = vec![0u8; 28];
        ip_opts[0] = 0x46; // IHL = 6 -> 24 bytes
        write16(&mut ip_opts, 2, 28);
        ip_opts[9] = 17;
        ip_opts[12..16].copy_from_slice(&s.endpoint);
        ip_opts[16..20].copy_from_slice(&s.lan);
        write16(&mut ip_opts, 24, s.endpoint_port);
        write16(&mut ip_opts, 26, s.listen_port);
        assert_eq!(
            shim.ingress(1, 0, &frame(ME, GW, 0x0800, &ip_opts), &mut r),
            Ingress::Consumed
        );

        // 5) Ingress UDP with udp_len < 8 or exceeding IP total_len: must consume safely.
        let mut bad_udp = vec![0u8; 28];
        bad_udp[0] = 0x45;
        write16(&mut bad_udp, 2, 28);
        bad_udp[9] = 17;
        bad_udp[12..16].copy_from_slice(&s.endpoint);
        bad_udp[16..20].copy_from_slice(&s.lan);
        write16(&mut bad_udp, 20, s.endpoint_port);
        write16(&mut bad_udp, 22, s.listen_port);
        write16(&mut bad_udp, 24, 4); // udp_len < 8
        assert_eq!(
            shim.ingress(1, 0, &frame(ME, GW, 0x0800, &bad_udp), &mut r),
            Ingress::Consumed
        );
        write16(&mut bad_udp, 24, 100); // udp_len > total - h
        assert_eq!(
            shim.ingress(1, 0, &frame(ME, GW, 0x0800, &bad_udp), &mut r),
            Ingress::Consumed
        );

        // 6) Unauthenticated ingress packet MUST NOT poison `shim.header` with attacker MAC.
        let attacker_mac = [0xde, 0xad, 0xbe, 0xef, 0x00, 0x01];
        let mut bogus = vec![0u8; 20 + 8 + 32];
        bogus[0] = 0x45;
        let bogus_len = bogus.len() as u16;
        write16(&mut bogus, 2, bogus_len);
        bogus[9] = 17;
        bogus[12..16].copy_from_slice(&s.endpoint);
        bogus[16..20].copy_from_slice(&s.lan);
        write16(&mut bogus, 20, s.endpoint_port);
        write16(&mut bogus, 22, s.listen_port);
        write16(&mut bogus, 24, (8 + 32) as u16);
        bogus[28] = 4; // bogus WG data packet
        assert_eq!(
            shim.ingress(2, 0, &frame(ME, attacker_mac, 0x0800, &bogus), &mut r),
            Ingress::Consumed
        );
        assert!(
            shim.header.is_none(),
            "unauthenticated ingress must not set gateway header"
        );

        // 7) Direct helper bounds safety on short slices.
        let mut tiny = vec![0u8; 4];
        rewrite_addr(&mut tiny, 12, [10, 0, 0, 1]);
        assert!(!clamp_mss(&mut tiny, 1380));
    }
}
