// SPDX-License-Identifier: GPL-3.0-only
//! `vpn`: WireGuard through sexnet (`sex_pdx::vpn`, megawave 6 lane P4).
//!
//! `vpn up PRIVATE-KEY PEER-KEY HOST:PORT ADDRESS [DNS] [keepalive=N] [psk=KEY] [mtu=N]`
//! sets a full tunnel up (keys in wg-quick's base64; HOST is an IPv4 address);
//! `vpn down` takes it down and wipes the keys; `vpn` shows how it runs. The keys go
//! to sexnet in 7-byte parts, one request at a time, and Spindle keeps no copy; the
//! history keeps only `vpn up`.
use sex_pdx::vpn as v;

/// sexnet's PD.
const NET_PD: u32 = 13;
const RESEND_TICKS: u64 = 500;
const RESENDS: u8 = 8;
const STEPS: usize = 20;
const USAGE: &[u8] = b"Use: vpn [up PRIVATE-KEY PEER-KEY HOST:PORT ADDRESS [DNS] [keepalive=N] [psk=KEY] [mtu=N] | down]";

#[derive(Clone, Copy, PartialEq, Eq)]
enum Ending { Nothing, Up, Down, Status }

pub struct Vpn {
    steps: [(u64, u64, u64); STEPS],
    count: usize,
    next: usize,
    ending: Ending,
    asked_at: u64,
    tries: u8,
    /// Status words collected: state, sent, received, since last handshake, dropped.
    status: [u64; 5],
}
pub static mut VPN: Vpn = Vpn { steps: [(0, 0, 0); STEPS], count: 0, next: 0, ending: Ending::Nothing, asked_at: 0, tries: 0, status: [0; 5] };

/// The history keeps `vpn up` without its keys.
pub fn without_keys(line: &[u8]) -> &[u8] {
    let t = line.trim_ascii_start();
    let skip = line.len() - t.len();
    let mut words = t.split(|&b| b == b' ').filter(|w| !w.is_empty());
    if words.next() == Some(b"vpn") && words.next() == Some(b"up") {
        let at = t.windows(2).position(|w| w == b"up").map_or(t.len(), |p| p + 2);
        return &line[..skip + at];
    }
    line
}

fn put(out: &mut [u8], at: &mut usize, text: &[u8]) { for &b in text { if *at < out.len() { out[*at] = b; *at += 1; } } }
fn number(out: &mut [u8], at: &mut usize, n: u64) {
    let mut d = [0u8; 20]; let mut len = 0; let mut v = n;
    loop { d[len] = b'0' + (v % 10) as u8; len += 1; v /= 10; if v == 0 { break; } }
    for i in (0..len).rev() { put(out, at, &[d[i]]); }
}
fn ipv4(text: &[u8]) -> Option<[u8; 4]> {
    let mut out = [0u8; 4]; let mut parts = text.split(|&b| b == b'.');
    for o in out.iter_mut() { *o = core::str::from_utf8(parts.next()?).ok()?.parse().ok()?; }
    parts.next().is_none().then_some(out)
}
fn num(text: &[u8]) -> Option<u64> { core::str::from_utf8(text).ok()?.parse().ok() }

impl Vpn {
    fn push(&mut self, step: (u64, u64, u64)) { if self.count < STEPS { self.steps[self.count] = step; self.count += 1; } }
    fn key(&mut self, action: u64, key: &[u8; 32]) {
        for k in 0..v::KEY_PARTS as usize { let to = (k * 7 + 7).min(32); self.push((action, k as u64, v::bytes_word(&key[k * 7..to]))); }
    }
    fn wipe(&mut self) { self.steps = [(0, 0, 0); STEPS]; self.count = 0; self.next = 0; self.ending = Ending::Nothing; }
    fn send_next(&mut self) -> bool {
        let (action, a, b) = self.steps[self.next];
        self.asked_at = sex_pdx::get_ticks();
        sex_pdx::pdx_call(sex_pdx::SLOT_NET, v::OP, action, a, b).0 == 0
    }
    pub fn busy(&self) -> bool { self.ending != Ending::Nothing }
    pub fn next_wait_ms(&self, now: u64) -> Option<u64> {
        self.busy().then(|| self.asked_at.saturating_add(RESEND_TICKS).saturating_sub(now).clamp(1, 64))
    }

    /// Starts a `vpn` command; answers arrive through `receive`.
    pub fn start(&mut self, args: &[u8], sb: &mut crate::Scrollback) {
        self.wipe();
        let mut words = args.split(|&b| b == b' ').filter(|w| !w.is_empty());
        match words.next() {
            None | Some(b"status") => {
                self.ending = Ending::Status;
                for which in [v::STATUS_STATE, v::STATUS_SENT, v::STATUS_RECEIVED, v::STATUS_HANDSHAKE, v::STATUS_DROPPED] { self.push((v::STATUS, which, 0)); }
            }
            Some(b"down") => { self.ending = Ending::Down; self.push((v::DOWN, 0, 0)); }
            Some(b"up") => {
                let (Some(private), Some(peer), Some(endpoint), Some(address)) = (words.next(), words.next(), words.next(), words.next()) else { sb.push(USAGE); return };
                let (Some(private), Some(peer)) = (v::key_from_base64(private), v::key_from_base64(peer)) else { sb.push(b"VPN: a WireGuard key is 44 characters of base64 ending in ="); return };
                let Some(colon) = endpoint.iter().rposition(|&b| b == b':') else { sb.push(b"VPN: the endpoint is HOST:PORT (an IPv4 address and a port)."); return };
                let (Some(host), Some(port)) = (ipv4(&endpoint[..colon]), num(&endpoint[colon + 1..]).filter(|p| (1..=65535).contains(p))) else { sb.push(b"VPN: the endpoint is HOST:PORT (an IPv4 address and a port)."); return };
                let address = address.split(|&b| b == b'/').next().unwrap_or(address);
                let Some(address) = ipv4(address) else { sb.push(b"VPN: the address is the tunnel's IPv4 address, like 10.66.0.2/32."); return };
                let (mut dns, mut keepalive, mut mtu, mut psk) = (None, 0u64, 0u64, None);
                for w in words {
                    if let Some(n) = w.strip_prefix(b"keepalive=") { keepalive = num(n).unwrap_or(0).min(65535); }
                    else if let Some(n) = w.strip_prefix(b"mtu=") { mtu = num(n).unwrap_or(0).min(1440); }
                    else if let Some(k) = w.strip_prefix(b"psk=") { let Some(k) = v::key_from_base64(k) else { sb.push(b"VPN: the preshared key is 44 characters of base64."); return }; psk = Some(k); }
                    else if let Some(d) = ipv4(w) { dns = Some(d); }
                    else { sb.push(USAGE); return; }
                }
                self.key(v::PRIVATE, &private);
                self.key(v::PEER, &peer);
                if let Some(k) = psk { self.key(v::PSK, &k); }
                self.push((v::ENDPOINT, v::endpoint_word(host, port as u16), 0));
                let (a, b) = v::address_words(address, dns);
                self.push((v::ADDRESS, a, b));
                self.push((v::UP, keepalive | mtu << 16, 0));
                self.ending = Ending::Up;
            }
            _ => { sb.push(USAGE); return; }
        }
        self.tries = 0;
        if !self.send_next() { self.wipe(); sb.push(b"VPN: the network service is unreachable."); }
    }

    /// Asks again for an answer that never came (every VPN step is safe to repeat but
    /// `UP`, which would restart the handshake: that one just ends).
    pub fn step(&mut self, sb: &mut crate::Scrollback, now: u64) {
        if !self.busy() || now.saturating_sub(self.asked_at) < RESEND_TICKS { return; }
        let up = self.steps[self.next].0 == v::UP;
        if up || self.tries >= RESENDS {
            self.wipe();
            sb.push(if up { b"VPN: sent; type vpn to see whether it connected." as &[u8] } else { b"VPN: no answer from the network service." });
            return;
        }
        self.tries += 1;
        if !self.send_next() { self.wipe(); sb.push(b"VPN: the network service is unreachable."); }
    }

    pub fn receive(&mut self, caller: u32, value: u64, sb: &mut crate::Scrollback) -> bool {
        if caller != NET_PD || !self.busy() || !sex_pdx::wifi_status::is_reply(value) { return false; }
        if value == v::REFUSED || value == v::MISSING {
            self.wipe();
            sb.push(b"VPN: the network service refused that (no network settings yet, or not allowed).");
            return true;
        }
        if self.ending == Ending::Status && self.next < self.status.len() { self.status[self.next] = value & 0xffff_ffff_ffff; }
        self.next += 1;
        self.tries = 0;
        if self.next < self.count {
            if !self.send_next() { self.wipe(); sb.push(b"VPN: the network service is unreachable."); }
            return true;
        }
        let ending = self.ending;
        self.wipe();
        let mut line = [0u8; 160];
        let mut at = 0;
        let s = v::State::of(value);
        match ending {
            Ending::Up if s.phase == v::DOWN_PHASE => put(&mut line, &mut at, b"VPN: something is missing; try vpn up again."),
            Ending::Up => put(&mut line, &mut at, b"VPN: up; the handshake goes out with the first packet. Type vpn to see it connect."),
            Ending::Down => put(&mut line, &mut at, b"VPN: down; the keys are gone from memory."),
            Ending::Status => {
                let st = v::State::of(self.status[0]);
                put(&mut line, &mut at, match st.phase {
                    v::DOWN_PHASE => b"VPN: off." as &[u8],
                    v::CONNECTING => b"VPN: connecting (waiting for the peer's handshake answer)",
                    v::CONNECTED => b"VPN: connected",
                    _ => b"VPN: set up, but no network link to run over",
                });
                if st.phase != v::DOWN_PHASE {
                    put(&mut line, &mut at, b"; sent "); number(&mut line, &mut at, self.status[1]);
                    put(&mut line, &mut at, b", received "); number(&mut line, &mut at, self.status[2]);
                    put(&mut line, &mut at, b" packets, dropped "); number(&mut line, &mut at, self.status[4]);
                    put(&mut line, &mut at, b", handshakes "); number(&mut line, &mut at, st.handshakes as u64);
                    if self.status[3] != 0xffff_ffff_ffff { put(&mut line, &mut at, b", last one "); number(&mut line, &mut at, self.status[3] / 1000); put(&mut line, &mut at, b" s ago"); }
                    put(&mut line, &mut at, b".");
                }
                sex_pdx::serial_record!("[spindle.vpn.status] phase={} sent={} received={} dropped={} handshakes={}", st.phase, self.status[1], self.status[2], self.status[4], st.handshakes);
            }
            Ending::Nothing => return false,
        }
        sb.push(&line[..at]);
        true
    }
}

