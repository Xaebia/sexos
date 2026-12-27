//! Serves the open-internet flows: TCP flows (outbound, or listening for a peer) and
//! UDP sockets, over IPv4 or IPv6, each held by one caller under the caller's own
//! number for it. A client's bytes pass through its own BOOT region, and
//! each call is served in one turn.
#[cfg(test)]
#[path = "jobs.rs"]
pub mod jobs;
#[cfg(test)]
#[path = "clock_sync.rs"]
pub mod clock_sync;

use crate::jobs::Identity;
use sex_net::{dns_secure, dns_wire, Address, Answers, Engine, OpenBuffers, OpenState};
use sex_print::dnssd;
use sex_pdx::memory_region::{QUERY_VIEW, READ, WRITE};
use sex_pdx::web as w;
use sex_tls::open::{ClientCache, Session, Stage};
use sex_tls::Failure;
use sex_pdx::config::schema::keychain as kc;

extern crate alloc;
use alloc::string::String;
use alloc::vec::Vec;

// Helper modules: `dns_cache` and `doh_doq` are live in `web.rs`; the remaining
// megawave helpers are tested on the host (`scripts/tests/test_sexnet_helper_modules.py`).
#[path = "dns_cache.rs"]
pub mod dns_cache;
#[allow(dead_code)]
#[path = "loopback.rs"]
pub mod loopback;
#[allow(dead_code)]
#[path = "tcp_autotune.rs"]
pub mod tcp_autotune;
#[allow(dead_code)]
#[path = "portal.rs"]
pub mod portal;
#[allow(dead_code)]
#[path = "vpn_policy.rs"]
pub mod vpn_policy;
#[path = "doh_doq.rs"]
pub mod doh_doq;
#[allow(dead_code)]
#[path = "qos_shaper.rs"]
pub mod qos_shaper;

// Room for up to 16 concurrent names' A and AAAA questions and replies at once.
static mut DNS_RX: [u8; 16384] = [0; 16384];
static mut DNS_TX: [u8; 4096] = [0; 4096];
static mut DNS_RX_META: [sex_net::DnsMetadata; 32] = [sex_net::DnsMetadata::EMPTY; 32];
static mut DNS_TX_META: [sex_net::DnsMetadata; 32] = [sex_net::DnsMetadata::EMPTY; 32];
const _: () = assert!(sex_net::PROGRAM_PORT_MAX == w::PROGRAM_PORT_MAX);

/// Flows are made when a caller asks and none is free, and kept for the next caller.
/// This many is a ceiling against one runaway program, not a working limit: about
/// 100 KiB each, made only as needed.
const MAX_FLOWS: usize = 4096;
/// The same ceiling for UDP sockets (about 32 KiB each).
const MAX_SOCKETS: usize = 4096;
/// Program runs Shell has bound to the network, by row: the run's task.
const PROGRAM_ROWS: usize = sex_pdx::app_catalog::count(sex_pdx::app_catalog::App::Program);
/// Maximum concurrent in-flight DNS resolutions (plain and secure).
const MAX_RESOLVE_SLOTS: usize = 16;
/// Maximum concurrent client waiters sharing those 16 upstream query slots via same-name dedup.
const MAX_RESOLVE_WAITERS: usize = 32;
/// How long an unresolved slot may stay held before pruning.
const RESOLVE_HOLD_TICKS: u64 = 5_000;
/// Maximum failover rotations attempted for one secure lookup before returning NO_NAME.
const MAX_SECURE_FAILOVERS: u8 = 3;
/// Maximum buffered response bytes per in-flight secure DNS exchange.
const MAX_SECURE_RX_BYTES: usize = 16 * 1024;
/// Internal identity owning a flow used for DoT/DoH secure DNS resolution.
const SECURE_DNS_OWNER: Identity = Identity { pd: u32::MAX, task: 0xD15 };
/// Internal identity owning a UDP socket used for SNTP time synchronization.
const TIME_SOCKET_OWNER: Identity = Identity { pd: u32::MAX, task: u32::MAX };
/// Internal identity owning a UDP socket used for `.local` mDNS queries.
const MDNS_SOCKET_OWNER: Identity = Identity { pd: u32::MAX, task: 0x5353 };
const MDNS_QUERY_TIMEOUT_MS: u64 = 1_500;
const MAX_MDNS_RESOLVES: usize = 8;

struct MdnsResolve {
    waiter: Identity,
    host: [u8; 253],
    host_len: usize,
    six: bool,
    started_at: u64,
    socket: Option<usize>,
    done: Option<Option<Answers>>,
}

fn is_mdns_local_name(name: &[u8]) -> bool {
    let trimmed = if name.last() == Some(&b'.') { &name[..name.len() - 1] } else { name };
    trimmed.len() > 6 && trimmed[trimmed.len() - 6..].eq_ignore_ascii_case(b".local")
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SecurePhase { Connecting, Handshake, Exchange, Done }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SecureExchangeError {
    Transport,
    NoAddress,
}

struct SecureExchange {
    protocol: doh_doq::UpstreamProtocol,
    qname: [u8; 255],
    qname_len: usize,
    id_a: u16,
    id_aaaa: u16,
    six: bool,
    rx_buf: Vec<u8>,
    doq_parser: doh_doq::wire::DoqStreamParser,
    v4: Option<Option<[u8; 4]>>,
    v6: Option<Option<[u8; 16]>>,
    ttl: u32,
}

impl SecureExchange {
    const fn empty() -> Self {
        Self {
            protocol: doh_doq::UpstreamProtocol::DoHPost,
            qname: [0; 255],
            qname_len: 0,
            id_a: 1,
            id_aaaa: 2,
            six: false,
            rx_buf: Vec::new(),
            doq_parser: doh_doq::wire::DoqStreamParser::new(),
            v4: None,
            v6: None,
            ttl: u32::MAX,
        }
    }

    fn start(
        protocol: doh_doq::UpstreamProtocol,
        server_host: &str,
        server_path: &str,
        host: &[u8],
        six: bool,
        seq_id: u16,
    ) -> Result<(Self, Vec<u8>), ()> {
        let mut qname = [0u8; 255];
        let qname_len = dns_wire::encode_name(host, &mut qname).ok_or(())?;
        let id_a = match seq_id | 1 {
            u16::MAX => 1,
            id => id,
        };
        let id_aaaa = id_a.wrapping_add(1);
        let mut qbuf = [0u8; dns_wire::MAX_BYTES];
        let na = dns_wire::query_type(id_a, &qname[..qname_len], dns_wire::A, &mut qbuf).map_err(|_| ())?;
        let mut pkt_a = qbuf[..na].to_vec();
        let mut pkt_aaaa = if six {
            let n6 = dns_wire::query_type(id_aaaa, &qname[..qname_len], dns_wire::AAAA, &mut qbuf).map_err(|_| ())?;
            Some(qbuf[..n6].to_vec())
        } else {
            None
        };

        let mut req = Vec::new();
        match protocol {
            doh_doq::UpstreamProtocol::DoHPost => {
                let _ = doh_doq::wire::zero_dns_message_id(&mut pkt_a).map_err(|_| ())?;
                req.extend(doh_doq::wire::encode_doh_post(server_host, server_path, &pkt_a).map_err(|_| ())?);
                if let Some(p6) = pkt_aaaa.as_mut() {
                    let _ = doh_doq::wire::zero_dns_message_id(p6).map_err(|_| ())?;
                    req.extend(doh_doq::wire::encode_doh_post(server_host, server_path, p6).map_err(|_| ())?);
                }
            }
            doh_doq::UpstreamProtocol::DoHGet => {
                let _ = doh_doq::wire::zero_dns_message_id(&mut pkt_a).map_err(|_| ())?;
                req.extend(doh_doq::wire::encode_doh_get(server_host, server_path, &pkt_a).map_err(|_| ())?);
                if let Some(p6) = pkt_aaaa.as_mut() {
                    let _ = doh_doq::wire::zero_dns_message_id(p6).map_err(|_| ())?;
                    req.extend(doh_doq::wire::encode_doh_get(server_host, server_path, p6).map_err(|_| ())?);
                }
            }
            doh_doq::UpstreamProtocol::DoQ => {
                let _ = doh_doq::wire::zero_dns_message_id(&mut pkt_a).map_err(|_| ())?;
                req.extend(doh_doq::wire::encode_doq_message(&pkt_a).map_err(|_| ())?);
                if let Some(p6) = pkt_aaaa.as_mut() {
                    let _ = doh_doq::wire::zero_dns_message_id(p6).map_err(|_| ())?;
                    req.extend(doh_doq::wire::encode_doq_message(p6).map_err(|_| ())?);
                }
            }
            doh_doq::UpstreamProtocol::DoT => {
                req.extend_from_slice(&(pkt_a.len() as u16).to_be_bytes());
                req.extend_from_slice(&pkt_a);
                if let Some(p6) = pkt_aaaa.as_ref() {
                    req.extend_from_slice(&(p6.len() as u16).to_be_bytes());
                    req.extend_from_slice(p6);
                }
            }
        }

        Ok((
            Self {
                protocol,
                qname,
                qname_len,
                id_a,
                id_aaaa,
                six,
                rx_buf: Vec::new(),
                doq_parser: doh_doq::wire::DoqStreamParser::new(),
                v4: None,
                v6: if six { None } else { Some(None) },
                ttl: u32::MAX,
            },
            req,
        ))
    }

    fn apply_dns_reply(&mut self, mut msg: Vec<u8>, cache_max_age: Option<u32>) -> Result<(), SecureExchangeError> {
        if msg.len() < doh_doq::wire::MIN_DNS_MESSAGE_LEN {
            return Err(SecureExchangeError::Transport);
        }
        let (kind, want_id) = match self.protocol {
            doh_doq::UpstreamProtocol::DoT => {
                let id = u16::from_be_bytes([msg[0], msg[1]]);
                if id == self.id_a {
                    (dns_wire::A, self.id_a)
                } else if self.six && id == self.id_aaaa {
                    (dns_wire::AAAA, self.id_aaaa)
                } else {
                    return Err(SecureExchangeError::Transport);
                }
            }
            doh_doq::UpstreamProtocol::DoHPost
            | doh_doq::UpstreamProtocol::DoHGet
            | doh_doq::UpstreamProtocol::DoQ => {
                let (kind, want_id) = if self.v4.is_none() {
                    (dns_wire::A, self.id_a)
                } else if self.six && self.v6.is_none() {
                    (dns_wire::AAAA, self.id_aaaa)
                } else {
                    return Err(SecureExchangeError::Transport);
                };
                doh_doq::wire::restore_dns_message_id(&mut msg, want_id)
                    .map_err(|_| SecureExchangeError::Transport)?;
                (kind, want_id)
            }
        };

        let found = match dns_wire::parse_type_tcp(want_id, &self.qname[..self.qname_len], kind, &msg) {
            Ok(Some(f)) => {
                let mut rr_ttl = f.ttl;
                if let Some(age) = cache_max_age {
                    if age > 0 {
                        rr_ttl = rr_ttl.min(age);
                    }
                }
                self.ttl = self.ttl.min(rr_ttl);
                Some(f.address)
            }
            Ok(None) => return Err(SecureExchangeError::Transport),
            Err(dns_wire::Error::NoAnswer | dns_wire::Error::Rcode(3)) => None,
            Err(_) => return Err(SecureExchangeError::Transport),
        };
        if kind == dns_wire::A {
            self.v4 = Some(found.map(|a| [a[0], a[1], a[2], a[3]]));
        } else {
            self.v6 = Some(found);
        }
        Ok(())
    }

    fn receive(&mut self, bytes: &[u8]) -> Result<Option<(Answers, u32)>, SecureExchangeError> {
        match self.protocol {
            doh_doq::UpstreamProtocol::DoHPost | doh_doq::UpstreamProtocol::DoHGet => {
                if self.rx_buf.len().saturating_add(bytes.len()) > MAX_SECURE_RX_BYTES {
                    return Err(SecureExchangeError::Transport);
                }
                self.rx_buf.extend_from_slice(bytes);
                loop {
                    match doh_doq::wire::decode_doh_response_with_consumed(&self.rx_buf) {
                        Ok((resp, used)) => {
                            self.rx_buf.drain(..used);
                            self.apply_dns_reply(resp.dns_wire, resp.cache_max_age_secs)?;
                        }
                        Err(doh_doq::wire::DnsTransportError::Incomplete { .. }) => break,
                        Err(_) => return Err(SecureExchangeError::Transport),
                    }
                }
            }
            doh_doq::UpstreamProtocol::DoQ => {
                if self.doq_parser.buffered_len().saturating_add(bytes.len()) > MAX_SECURE_RX_BYTES {
                    return Err(SecureExchangeError::Transport);
                }
                self.doq_parser.push(bytes);
                loop {
                    match self.doq_parser.next_message() {
                        Ok(Some(msg)) => self.apply_dns_reply(msg, None)?,
                        Ok(None) => break,
                        Err(_) => return Err(SecureExchangeError::Transport),
                    }
                }
            }
            doh_doq::UpstreamProtocol::DoT => {
                if self.rx_buf.len().saturating_add(bytes.len()) > MAX_SECURE_RX_BYTES {
                    return Err(SecureExchangeError::Transport);
                }
                self.rx_buf.extend_from_slice(bytes);
                while self.rx_buf.len() >= 2 {
                    let n = u16::from_be_bytes([self.rx_buf[0], self.rx_buf[1]]) as usize;
                    if n < doh_doq::wire::MIN_DNS_MESSAGE_LEN || n > doh_doq::wire::MAX_DNS_MESSAGE_LEN {
                        return Err(SecureExchangeError::Transport);
                    }
                    if self.rx_buf.len() < 2 + n {
                        break;
                    }
                    let msg = self.rx_buf[2..2 + n].to_vec();
                    self.rx_buf.drain(..2 + n);
                    self.apply_dns_reply(msg, None)?;
                }
            }
        }

        match (self.v4, self.v6) {
            (Some(None), Some(None)) => Err(SecureExchangeError::NoAddress),
            (Some(v4), Some(v6)) => Ok(Some((
                Answers { v4, v6 },
                self.ttl.min(dns_cache::MAX_TTL_SECS),
            ))),
            _ => Ok(None),
        }
    }
}

struct PlainResolveSlot {
    who: Identity,
    host: [u8; 253],
    host_len: usize,
    query_id: u16,
    six: bool,
    started_at: u64,
}

struct SecureResolve {
    waiters: Vec<Identity>,
    host: [u8; 253],
    host_len: usize,
    six: bool,
    mode: dns_secure::Mode,
    flow: usize,
    phase: SecurePhase,
    server_host: String,
    exchange: SecureExchange,
    req: Vec<u8>,
    req_sent: usize,
    started_at: u64,
    attempt_started_at: u64,
    upstream_idx: Option<usize>,
    tried_mask: u32,
    attempts: u8,
    result: Option<Result<Answers, ()>>,
}

/// TLS wire transfer chunk (16 KiB): matches a full TLS record without consuming stack.
const TLS_PUMP_CHUNK: usize = 16 * 1024;
/// Scratch buffer for draining encrypted RX bytes from smoltcp into TLS (sexnet is single-threaded).
static mut TLS_RX_CHUNK: [u8; TLS_PUMP_CHUNK] = [0; TLS_PUMP_CHUNK];

/// One flow of the service: who holds it (and under which of their own numbers) and,
/// when encrypted, its TLS session and the wire bytes still to send. `listening` is the
/// port a listening flow listens on.
struct Slot { owner: Option<(Identity, u8)>, listening: u16, tls: Option<Session>, host: Vec<u8>, told: bool, told_closed: bool, connect_at: u64, last_active_at: Option<u64>, tls_started_at: Option<u64>, out: Vec<u8>, out_at: usize, out_len: usize }
impl Slot {
    /// A slot for a new flow. Its TLS session, when it has one, sizes its own queues.
    fn new() -> Option<Slot> { Some(Slot { owner: None, listening: 0, tls: None, host: Vec::new(), told: false, told_closed: false, connect_at: 0, last_active_at: None, tls_started_at: None, out: Vec::new(), out_at: 0, out_len: 0 }) }
    /// Moves encrypted bytes between flow `i` and its session.
    fn pump(&mut self, i: usize, engine: &mut Engine<'static>, now: u64) {
        let Some(tls) = self.tls.as_mut() else { return };
        let mut moved = false;
        // Drain encrypted RX from smoltcp up to `tls.wire_room()` in 16 KiB chunks,
        // then run `tls.poll()` once for the entire batch.
        // SAFETY: sexnet runs a single thread; `TLS_RX_CHUNK` does not escape `pump`.
        let chunk = unsafe { &mut *core::ptr::addr_of_mut!(TLS_RX_CHUNK) };
        let mut drained = false;
        loop {
            let room = tls.wire_room().min(chunk.len());
            if room == 0 { break; }
            match engine.open_receive(i, &mut chunk[..room]) {
                Ok(0) | Err(_) => { drained = true; break; }
                Ok(n) => { tls.offer_wire(&chunk[..n]); moved = true; }
            }
        }
        // Closed only once the flow holds nothing more for the session.
        if drained && matches!(engine.open_state(i), OpenState::PeerClosed | OpenState::Closed) { tls.peer_closed(); }
        tls.poll();
        for _ in 0..4 {
            if self.out_at == self.out_len {
                if tls.wire_waiting() == 0 { break; }
                if self.out.len() < TLS_PUMP_CHUNK {
                    if self.out.try_reserve_exact(TLS_PUMP_CHUNK - self.out.len()).is_err() { break; }
                    self.out.resize(TLS_PUMP_CHUNK, 0);
                }
                self.out_len = tls.take_wire(&mut self.out);
                self.out_at = 0;
                if self.out_len > 0 { moved = true; } else { break; }
            }
            if self.out_at < self.out_len {
                match engine.open_send(i, &self.out[self.out_at..self.out_len]) {
                    Ok(0) => break,
                    Ok(n) => {
                        self.out_at += n;
                        moved = true;
                    }
                    Err(_) => {
                        // Peer closed/reset while encrypted bytes remained staged: drop them
                        // so neither pump nor active() retains a dead flow forever.
                        self.out_at = 0;
                        self.out_len = 0;
                        break;
                    }
                }
            }
        }
        if moved { self.last_active_at = Some(now); }
        // What the site agreed to, once per session: the version, suite and key exchange.
        if !self.told && tls.stage() == Stage::Ready {
            self.told = true;
            let alpn = tls.alpn().and_then(|p| core::str::from_utf8(p).ok()).unwrap_or("none");
            let resumed = tls.resumed() as u8;
            if let Some((version, suite, group)) = tls.agreed() {
                sex_pdx::serial_record!("[net.tls.agreed] flow={} version={:?} suite={:?} group={:?} resumed={} alpn={}", i, version, suite, group, resumed, alpn);
            }
        }
    }
    fn free(&mut self, i: usize, engine: Option<&mut Engine<'static>>) {
        self.owner = None;
        self.listening = 0;
        self.told_closed = false;
        self.tls = None;
        self.host.clear();
        self.last_active_at = None;
        self.tls_started_at = None;
        self.out = Vec::new();
        self.out_at = 0; self.out_len = 0;
        if let Some(e) = engine { e.open_close(i); }
    }
}
pub struct Service {
    bound: [u32; PROGRAM_ROWS],
    slots: Vec<Slot>,
    sockets: Vec<Option<(Identity, u8)>>,
    /// Program UDP sends and receipts logged so far (diagnostics).
    udp_logged: u32,
    udp_got: u32,
    plain_resolves: Vec<PlainResolveSlot>,
    secure_resolves: Vec<SecureResolve>,
    mdns_resolves: Vec<MdnsResolve>,
    mdns_seq: u16,
    mdns_cache: dnssd::DiscoveryCache,
    secure_dns_seq: u16,
    dns_cache: dns_cache::DnsCache,
    upstream: Option<doh_doq::UpstreamResolverState>,
    upstream_mode: Option<dns_secure::Mode>,
    tls_cache: Option<ClientCache>,
    attached: bool,
    announced: bool,
    announced6: bool,
    tls_used: bool,
    pub time: crate::clock_sync::Sync,
    /// Leeloo keychain grants from Files: each fills one request on one flow.
    grants: Vec<kc::Grant>,
    grant_stage: kc::GrantStage,
}
fn dns_mode_code(mode: dns_secure::Mode) -> u32 {
    if mode == dns_secure::Mode::Plain { return w::DNS_MODE_PLAIN; }
    if mode == dns_secure::PRESETS[0].1 { return w::DNS_MODE_DOT_CLOUDFLARE; }
    if mode == dns_secure::PRESETS[0].2 { return w::DNS_MODE_DOH_CLOUDFLARE; }
    if mode == dns_secure::PRESETS[1].1 { return w::DNS_MODE_DOT_QUAD9; }
    if mode == dns_secure::PRESETS[1].2 { return w::DNS_MODE_DOH_QUAD9; }
    if mode == dns_secure::PRESETS[2].1 { return w::DNS_MODE_DOT_GOOGLE; }
    if mode == dns_secure::PRESETS[2].2 { return w::DNS_MODE_DOH_GOOGLE; }
    w::DNS_MODE_PLAIN
}
fn dns_mode_from_code(code: u32) -> Option<dns_secure::Mode> {
    match code {
        w::DNS_MODE_PLAIN => Some(dns_secure::Mode::Plain),
        w::DNS_MODE_DOT_CLOUDFLARE => Some(dns_secure::PRESETS[0].1),
        w::DNS_MODE_DOH_CLOUDFLARE => Some(dns_secure::PRESETS[0].2),
        w::DNS_MODE_DOT_QUAD9 => Some(dns_secure::PRESETS[1].1),
        w::DNS_MODE_DOH_QUAD9 => Some(dns_secure::PRESETS[1].2),
        w::DNS_MODE_DOT_GOOGLE => Some(dns_secure::PRESETS[2].1),
        w::DNS_MODE_DOH_GOOGLE => Some(dns_secure::PRESETS[2].2),
        _ => None,
    }
}
fn address(family: u8, bytes: &[u8]) -> Option<Address> {
    match family {
        w::FAMILY_V4 => Some(Address::V4(bytes.try_into().ok()?)),
        w::FAMILY_V6 => Some(Address::V6(bytes.try_into().ok()?)),
        _ => None,
    }
}
fn put(out: &mut [u8], a: Address) {
    match a { Address::V4(a) => w::put_address(out, w::FAMILY_V4, &a), Address::V6(a) => w::put_address(out, w::FAMILY_V6, &a) }
}
fn hex6(a: &[u8; 16]) -> [u16; 8] { core::array::from_fn(|i| u16::from_be_bytes([a[2 * i], a[2 * i + 1]])) }
fn program_index(target: u32) -> Option<usize> {
    sex_pdx::app_catalog::INCARNATIONS.iter().filter(|i| i.app == sex_pdx::app_catalog::App::Program).position(|i| i.target == target)
}
impl Service {
    /// Records once per flow why it closed, so a dropped connection (a tether, a long
    /// download) says whether the peer reset it, it timed out, or the peer finished.
    fn note_closed(&mut self, i: usize, engine: &Engine<'static>) {
        if self.slots[i].told_closed { return; }
        if let Some((why, unsent, unread, tx, cap, held)) = engine.open_close_detail(i) {
            self.slots[i].told_closed = true;
            sex_pdx::serial_record!("[net.open.closed] flow={} why={} unsent={} unread={} tx_frames={}/{} rx_held={}", i, why, unsent, unread, tx, cap, held);
        }
    }
    pub const fn new() -> Self {
        Self {
            bound: [0; PROGRAM_ROWS],
            slots: Vec::new(),
            udp_logged: 0,
            udp_got: 0,
            sockets: Vec::new(),
            plain_resolves: Vec::new(),
            secure_resolves: Vec::new(),
            mdns_resolves: Vec::new(),
            mdns_seq: 1,
            mdns_cache: dnssd::DiscoveryCache::new(),
            secure_dns_seq: 1,
            dns_cache: dns_cache::DnsCache::new(),
            upstream: None,
            upstream_mode: None,
            tls_cache: None,
            attached: false,
            announced: false,
            announced6: false,
            tls_used: false,
            time: crate::clock_sync::Sync::new(),
            grants: Vec::new(),
            grant_stage: kc::GrantStage::new(),
        }
    }
    fn tls_cache(&mut self) -> &ClientCache {
        self.tls_cache.get_or_insert_with(ClientCache::new)
    }
    /// The IP stack under the service was replaced (Wi-Fi came up or went down):
    /// flows, sockets and the lease note belonged to the old one. Run-Shell bindings stay.
    pub fn reset(&mut self) { self.reset_link() }
    /// A free flow for a new connection or listener (not `except`): one the stack is done
    /// with first, so a connection still finishing is left to finish; then a new one.
    fn free_slot(&mut self, engine: &mut Engine<'static>, except: Option<usize>) -> Option<usize> {
        let free = |i: usize, s: &Slot| s.owner.is_none() && Some(i) != except;
        self.slots.iter().enumerate().position(|(i, s)| free(i, s) && engine.open_idle(i))
            .or_else(|| self.grow(engine))
            .or_else(|| self.slots.iter().enumerate().position(|(i, s)| free(i, s)))
    }
    /// One more UDP socket.
    fn grow_sockets(&mut self, engine: &mut Engine<'static>) -> Option<usize> {
        if self.sockets.len() >= MAX_SOCKETS { return None; }
        self.sockets.try_reserve(1).ok()?;
        let i = engine.open_add_udp().ok()?;
        debug_assert_eq!(i, self.sockets.len());
        self.sockets.push(None);
        Some(i)
    }
    /// One more flow, when every flow made so far is held.
    fn grow(&mut self, engine: &mut Engine<'static>) -> Option<usize> {
        if self.slots.len() >= MAX_FLOWS { return None; }
        self.slots.try_reserve(1).ok()?;
        let slot = Slot::new()?;
        let i = engine.open_add_flow().ok()?;
        // The engine's flows and these slots are made together, one for one.
        debug_assert_eq!(i, self.slots.len());
        self.slots.push(slot);
        sex_pdx::serial_record!("[net.open.flows] made={}", self.slots.len());
        Some(i)
    }
    /// The link went away and its stack with it (a USB adapter pulled out): every flow and
    /// socket is gone. Programs keep their right to the network for the next link.
    pub fn reset_link(&mut self) {
        let bound = self.bound;
        let mut time = core::mem::replace(&mut self.time, crate::clock_sync::Sync::new());
        let tls_cache = self.tls_cache.take();
        time.reset();
        *self = Self::new();
        self.bound = bound;
        self.time = time;
        self.tls_cache = tls_cache;
    }
    pub fn busy(&self) -> bool { self.slots.iter().any(|s| s.tls.is_some()) || !self.secure_resolves.is_empty() }
    /// Whether any open-internet flow (plain HTTP or TLS) or lookup needs prompt
    /// servicing. Idle listeners, quiet keep-alive flows, and flows, handshakes,
    /// or lookups stalled past `RESOLVE_HOLD_TICKS` return `false` so Wi-Fi still
    /// enters `WIFI_IDLE_TICKS`.
    pub fn active(&self, engine: &Engine<'_>, now: u64) -> bool {
        let fresh = |at: u64| now.saturating_sub(at) < RESOLVE_HOLD_TICKS;
        if self.plain_resolves.iter().any(|r| fresh(r.started_at))
            || self.secure_resolves.iter().any(|sr| sr.phase != SecurePhase::Done && fresh(sr.started_at))
        {
            return true;
        }
        self.slots.iter().enumerate().any(|(i, s)| {
            if s.owner.is_none() { return false; }
            let recent = s.last_active_at.is_some_and(|at| fresh(at));
            let tls_handshake = s.tls.as_ref().is_some_and(|t| t.stage() == Stage::Handshake)
                && s.tls_started_at.is_some_and(|at| fresh(at));
            let tls_pending = s.out_at < s.out_len
                && matches!(engine.open_state(i), OpenState::Opening | OpenState::Open);
            tls_handshake || (recent && (tls_pending || engine.open_flow_active(i)))
        })
    }
    fn upstream_state_for(&mut self, mode: dns_secure::Mode) -> &mut doh_doq::UpstreamResolverState {
        if self.upstream.is_none() || self.upstream_mode != Some(mode) {
            let mut st = doh_doq::UpstreamResolverState::new();
            let prefer_doh = matches!(mode, dns_secure::Mode::Https { .. });
            let mut matched = false;
            let mut fallback_rank: u8 = 1;

            for (idx, &(_, tls_mode, doh_mode)) in dns_secure::PRESETS.iter().enumerate() {
                let id_base = (idx as u16) * 4;
                let is_primary = mode == tls_mode || mode == doh_mode;
                if is_primary {
                    matched = true;
                }
                let rank = if is_primary {
                    0
                } else {
                    let r = fallback_rank;
                    fallback_rank = fallback_rank.saturating_add(1);
                    r
                };
                if let dns_secure::Mode::Https { address, host, path } = doh_mode {
                    let post_prio = if prefer_doh { rank } else { 4 + rank };
                    let get_prio = 10 + rank;
                    st.add_server(
                        doh_doq::UpstreamServer::new(id_base + 1, host, path, doh_mode.port(), doh_doq::UpstreamProtocol::DoHPost, post_prio)
                            .with_addr(address),
                    );
                    st.add_server(
                        doh_doq::UpstreamServer::new(id_base + 2, host, path, doh_mode.port(), doh_doq::UpstreamProtocol::DoHGet, get_prio)
                            .with_addr(address),
                    );
                }
                if let dns_secure::Mode::Tls { address, name } = tls_mode {
                    let tls_prio = if prefer_doh { 4 + rank } else { rank };
                    st.add_server(
                        doh_doq::UpstreamServer::new(id_base, name, "", tls_mode.port(), doh_doq::UpstreamProtocol::DoT, tls_prio)
                            .with_addr(address),
                    );
                }
            }

            if !matched {
                match mode {
                    dns_secure::Mode::Tls { address, name } => {
                        st.add_server(
                            doh_doq::UpstreamServer::new(100, name, "", mode.port(), doh_doq::UpstreamProtocol::DoT, 0)
                                .with_addr(address),
                        );
                    }
                    dns_secure::Mode::Https { address, host, path } => {
                        st.add_server(
                            doh_doq::UpstreamServer::new(101, host, path, mode.port(), doh_doq::UpstreamProtocol::DoHPost, 0)
                                .with_addr(address),
                        );
                    }
                    dns_secure::Mode::Plain => {}
                }
            }

            self.upstream_mode = Some(mode);
            self.upstream = Some(st);
        }
        self.upstream.as_mut().unwrap()
    }
    fn try_start_upstream(
        &mut self,
        engine: &mut Engine<'static>,
        mode: dns_secure::Mode,
        idx: usize,
        host: &[u8],
        six: bool,
        seq_id: u16,
        mask: &mut u32,
        now: u64,
    ) -> Result<Option<(usize, usize, String, SecureExchange, Vec<u8>)>, u8> {
        if idx < 32 {
            if (*mask & (1u32 << idx)) != 0 {
                return Ok(None);
            }
            *mask |= 1u32 << idx;
        }
        let (addr, port, server_host, server_path, protocol) = {
            let st = self.upstream_state_for(mode);
            let s = &st.servers()[idx];
            (s.addr, s.port, s.host.clone(), s.path.clone(), s.protocol)
        };
        let Ok((exchange, req)) = SecureExchange::start(protocol, &server_host, &server_path, host, six, seq_id) else {
            return Err(w::NO_NAME);
        };
        let Some(flow) = self.free_slot(engine, None) else {
            return Err(w::BUSY);
        };
        if engine.open_connect(flow, Address::V4(addr), port).is_err() {
            self.slots[flow].free(flow, Some(engine));
            self.upstream_state_for(mode).record_failure(idx, now);
            return Ok(None);
        }
        self.slots[flow].owner = Some((SECURE_DNS_OWNER, 0));
        self.slots[flow].listening = 0;
        Ok(Some((flow, idx, server_host, exchange, req)))
    }
    fn start_secure_on_candidates(
        &mut self,
        engine: &mut Engine<'static>,
        mode: dns_secure::Mode,
        host: &[u8],
        six: bool,
        seq_id: u16,
        tried_mask: u32,
        now: u64,
    ) -> Result<(usize, usize, String, SecureExchange, Vec<u8>, u32), u8> {
        let mut mask = tried_mask;
        if mask == 0 {
            if let Some(primary) = self.upstream_state_for(mode).select_upstream(now) {
                if let Some((flow, idx, server_host, exchange, req)) =
                    self.try_start_upstream(engine, mode, primary, host, six, seq_id, &mut mask, now)?
                {
                    return Ok((flow, idx, server_host, exchange, req, mask));
                }
            }
        }
        let order = self.upstream_state_for(mode).failover_order(now);
        for idx in order {
            if let Some((flow, chosen, server_host, exchange, req)) =
                self.try_start_upstream(engine, mode, idx, host, six, seq_id, &mut mask, now)?
            {
                return Ok((flow, chosen, server_host, exchange, req, mask));
            }
        }
        Err(w::NO_NAME)
    }
    fn release_plain_query_if_unused(&mut self, engine: &mut Engine<'static>, query_id: u16) {
        if !self.plain_resolves.iter().any(|s| s.query_id == query_id) {
            engine.open_release_slot(query_id);
        }
    }
    fn prune_expired_resolves(&mut self, engine: &mut Engine<'static>, now: u64) {
        let mut released = Vec::new();
        self.plain_resolves.retain(|s| {
            let keep = now.saturating_sub(s.started_at) < RESOLVE_HOLD_TICKS;
            if !keep { released.push(s.query_id); }
            keep
        });
        for qid in released { self.release_plain_query_if_unused(engine, qid); }
        let slots = &mut self.slots;
        self.secure_resolves.retain(|sr| {
            let expired = now.saturating_sub(sr.started_at) >= RESOLVE_HOLD_TICKS || sr.waiters.is_empty();
            if expired && sr.phase != SecurePhase::Done {
                slots[sr.flow].free(sr.flow, Some(engine));
            }
            !expired
        });
    }
    fn fail_or_rotate_secure(&mut self, engine: &mut Engine<'static>, sr: &mut SecureResolve, now: u64) {
        self.slots[sr.flow].free(sr.flow, Some(engine));
        if let Some(u) = sr.upstream_idx {
            self.upstream_state_for(sr.mode).record_failure(u, now);
        }
        if sr.attempts < MAX_SECURE_FAILOVERS {
            self.secure_dns_seq = self.secure_dns_seq.wrapping_add(2) | 1;
            if let Ok((next_flow, next_idx, server_host, exchange, req, mask)) = self.start_secure_on_candidates(
                engine,
                sr.mode,
                &sr.host[..sr.host_len],
                sr.six,
                self.secure_dns_seq,
                sr.tried_mask,
                now,
            ) {
                sr.flow = next_flow;
                sr.phase = SecurePhase::Connecting;
                sr.server_host = server_host;
                sr.exchange = exchange;
                sr.req = req;
                sr.req_sent = 0;
                sr.attempt_started_at = now;
                sr.upstream_idx = Some(next_idx);
                sr.tried_mask = mask;
                sr.attempts += 1;
                return;
            }
        }
        sr.result = Some(Err(()));
        sr.phase = SecurePhase::Done;
    }
    fn pump_secure_resolve(&mut self, engine: &mut Engine<'static>) {
        let now = sex_pdx::get_ticks();
        let count = self.secure_resolves.len();
        for idx in 0..count {
            let mut sr = core::mem::replace(&mut self.secure_resolves[idx], SecureResolve {
                waiters: Vec::new(), host: [0; 253], host_len: 0, six: false, mode: dns_secure::Mode::Plain,
                flow: 0, phase: SecurePhase::Done, server_host: String::new(),
                exchange: SecureExchange::empty(), req: Vec::new(), req_sent: 0,
                started_at: 0, attempt_started_at: 0, upstream_idx: None, tried_mask: 0, attempts: 0, result: None,
            });
            let flow = sr.flow;
            match sr.phase {
                SecurePhase::Connecting => match engine.open_state(flow) {
                    OpenState::Open => {
                        let alpn: &[&[u8]] = match sr.exchange.protocol {
                            doh_doq::UpstreamProtocol::DoHPost | doh_doq::UpstreamProtocol::DoHGet => &[b"http/1.1"],
                            doh_doq::UpstreamProtocol::DoQ => &[doh_doq::wire::DOQ_ALPN],
                            doh_doq::UpstreamProtocol::DoT => &[b"dot"],
                        };
                        let started = Self::seed_and_time().and_then(|(mut seed, seconds)| {
                            let cache = self.tls_cache();
                            Session::start_with_cache(&sr.server_host, &mut seed, seconds, alpn, cache).ok()
                        });
                        if let Some(session) = started {
                            let slot = &mut self.slots[flow];
                            slot.tls = Some(session);
                            slot.tls_started_at = Some(now);
                            slot.last_active_at = Some(now);
                            slot.told = false;
                            self.tls_used = true;
                            sr.phase = SecurePhase::Handshake;
                        } else {
                            self.fail_or_rotate_secure(engine, &mut sr, now);
                        }
                    }
                    OpenState::Opening => {}
                    OpenState::PeerClosed | OpenState::Closed => {
                        self.fail_or_rotate_secure(engine, &mut sr, now);
                    }
                },
                SecurePhase::Handshake => {
                    let stage = self.slots[flow].tls.as_ref().map(|t| t.stage());
                    match stage {
                        Some(Stage::Ready) => { sr.phase = SecurePhase::Exchange; }
                        Some(Stage::Handshake) => {}
                        _ => {
                            self.fail_or_rotate_secure(engine, &mut sr, now);
                        }
                    }
                }
                SecurePhase::Exchange => {
                    if let Some(tls) = self.slots[flow].tls.as_mut() {
                        if sr.req_sent < sr.req.len() {
                            let n = tls.send(&sr.req[sr.req_sent..]);
                            sr.req_sent += n;
                            if sr.req_sent == sr.req.len() { tls.finish_request(); }
                        }
                        let mut buf = [0u8; 1024];
                        let n = tls.receive(&mut buf);
                        if n > 0 {
                            match sr.exchange.receive(&buf[..n]) {
                                Ok(Some((answers, ttl))) => {
                                    let _ = engine.open_cache_store(&sr.host[..sr.host_len], sr.six, answers, ttl);
                                    let _ = self.dns_cache.insert(&sr.host[..sr.host_len], sr.six, dns_cache::CachedAnswers { v4: answers.v4, v6: answers.v6 }, ttl, now);
                                    if let Some(u) = sr.upstream_idx {
                                        let rtt_us = (now.saturating_sub(sr.attempt_started_at).max(1).min(u32::MAX as u64 / 1000) * 1000) as u32;
                                        self.upstream_state_for(sr.mode).record_success(u, rtt_us);
                                    }
                                    self.slots[flow].free(flow, Some(engine));
                                    sr.result = Some(Ok(answers));
                                    sr.phase = SecurePhase::Done;
                                }
                                Ok(None) => {}
                                Err(SecureExchangeError::NoAddress) => {
                                    let _ = engine.open_cache_store(&sr.host[..sr.host_len], sr.six, Answers { v4: None, v6: None }, sex_net::CACHE_NEGATIVE_TTL);
                                    let _ = self.dns_cache.insert(&sr.host[..sr.host_len], sr.six, dns_cache::CachedAnswers::NEGATIVE, dns_cache::DEFAULT_NEGATIVE_TTL_SECS, now);
                                    if let Some(u) = sr.upstream_idx {
                                        let rtt_us = (now.saturating_sub(sr.attempt_started_at).max(1).min(u32::MAX as u64 / 1000) * 1000) as u32;
                                        self.upstream_state_for(sr.mode).record_success(u, rtt_us);
                                    }
                                    self.slots[flow].free(flow, Some(engine));
                                    sr.result = Some(Err(()));
                                    sr.phase = SecurePhase::Done;
                                }
                                Err(SecureExchangeError::Transport) => {
                                    self.fail_or_rotate_secure(engine, &mut sr, now);
                                }
                            }
                        } else if tls.drained() {
                            self.fail_or_rotate_secure(engine, &mut sr, now);
                        }
                    } else {
                        self.fail_or_rotate_secure(engine, &mut sr, now);
                    }
                }
                SecurePhase::Done => {}
            }
            self.secure_resolves[idx] = sr;
        }
    }
    /// Moves encrypted bytes between the flows and their sessions, each turn of the service.
    pub fn pump(&mut self, engine: &mut Engine<'static>, now: u64) {
        for (i, slot) in self.slots.iter_mut().enumerate() { slot.pump(i, engine, now); }
        self.pump_secure_resolve(engine);
        self.pump_mdns_resolves(engine);
        if self.attached {
            let sockets = &mut self.sockets;
            let mut take = |e: &mut Engine<'static>| -> Option<usize> {
                let k = match sockets.iter().position(|s| s.is_none()) { Some(k) => k, None => {
                    if sockets.len() >= MAX_SOCKETS || sockets.try_reserve(1).is_err() { return None; }
                    let k = e.open_add_udp().ok()?; sockets.push(None); k
                } };
                sockets[k] = Some((TIME_SOCKET_OWNER, 0));
                Some(k)
            };
            let mut give = |e: &mut Engine<'static>, k: usize| { e.open_udp_close(k); };
            self.time.turn(engine, now, &mut take, &mut give);
            // The socket given back is free again.
            if matches!(self.time.idle(), true) { for s in self.sockets.iter_mut() { if s.is_some_and(|(o, _)| o == TIME_SOCKET_OWNER) { *s = None; } } }
        }
    }
    fn alloc_internal_udp(&mut self, engine: &mut Engine<'static>, owner: Identity) -> Option<usize> {
        let k = match self.sockets.iter().position(|s| s.is_none()) {
            Some(k) => k,
            None => {
                if self.sockets.len() >= MAX_SOCKETS || self.sockets.try_reserve(1).is_err() {
                    return None;
                }
                let k = engine.open_add_udp().ok()?;
                self.sockets.push(None);
                k
            }
        };
        self.sockets[k] = Some((owner, 0));
        Some(k)
    }

    fn release_mdns_socket(&mut self, engine: Option<&mut Engine<'static>>, sock_idx: Option<usize>) {
        if let Some(k) = sock_idx {
            if let Some(slot) = self.sockets.get_mut(k) {
                if slot.is_some_and(|(o, _)| o == MDNS_SOCKET_OWNER) {
                    *slot = None;
                }
            }
            if let Some(e) = engine {
                e.open_udp_close(k);
            }
        }
    }

    fn pump_mdns_resolves(&mut self, engine: &mut Engine<'static>) {
        let now = sex_pdx::get_ticks();
        let mut buf = [0u8; 2048];
        for idx in 0..self.mdns_resolves.len() {
            if self.mdns_resolves[idx].done.is_some() {
                continue;
            }
            let Some(k) = self.mdns_resolves[idx].socket else {
                self.mdns_resolves[idx].done = Some(None);
                continue;
            };
            while let Ok(Some((_, port, n))) = engine.open_udp_receive(k, &mut buf) {
                if port == dnssd::MDNS_PORT {
                    if let Ok(pkt) = dnssd::Packet::parse(&buf[..n]) {
                        self.mdns_cache.ingest_packet(&pkt, now);
                    }
                }
            }
            let host_str = core::str::from_utf8(&self.mdns_resolves[idx].host[..self.mdns_resolves[idx].host_len]).unwrap_or("");
            let six = self.mdns_resolves[idx].six;
            if let Some((v4, v6)) = self.mdns_cache.resolve_local_host(host_str, now) {
                if v4.is_some() || (six && v6.is_some()) {
                    self.mdns_resolves[idx].done = Some(Some(Answers { v4, v6: if six { v6 } else { None } }));
                    let sock = self.mdns_resolves[idx].socket.take();
                    self.release_mdns_socket(Some(engine), sock);
                    continue;
                }
            }
            if now.saturating_sub(self.mdns_resolves[idx].started_at) >= MDNS_QUERY_TIMEOUT_MS {
                self.mdns_resolves[idx].done = Some(None);
                let sock = self.mdns_resolves[idx].socket.take();
                self.release_mdns_socket(Some(engine), sock);
            }
        }
    }

    fn seed_and_time() -> Option<([u8; 32], u32)> {
        let plan = sex_pdx::browser_sources::PLANS[0];
        let mut seed = [0u8; 32];
        for chunk in seed.chunks_exact_mut(8) {
            let mut word = None;
            for _ in 0..64 { if let Ok(w) = sex_pdx::entropy_word(plan.entropy_slot()) { word = Some(w.value); break; } }
            chunk.copy_from_slice(&word?.to_le_bytes());
        }
        let seconds = sex_pdx::clock_snapshot(plan.clock_slot()).ok()?.seconds;
        Some((seed, u32::try_from(seconds).ok()?))
    }
    /// Shell's word that this run of a program row may use the network.
    pub fn bind(&mut self, target: u32, task: u32) {
        if let Some(k) = program_index(target) { self.bound[k] = task; sex_pdx::serial_record!("[net.program.bound] target={} task={}", target, task); }
    }
    /// Narrow every retained flow for an authenticated reserved row, including
    /// stale task owners, before its complete shared region is cleared.
    pub fn quarantine(&mut self,target:u32,mut engine:Option<&mut Engine<'static>>){
        if let Some(index)=program_index(target){self.bound[index]=0;}
        for (i,slot)in self.slots.iter_mut().enumerate(){if slot.owner.is_some_and(|(owner,_)|owner.pd==target){slot.free(i,engine.as_deref_mut());}}
        for (i,socket)in self.sockets.iter_mut().enumerate(){if socket.is_some_and(|(owner,_)|owner.pd==target){*socket=None;if let Some(e)=engine.as_deref_mut(){e.open_udp_close(i);}}}
        let mut release_ids = Vec::new();
        self.plain_resolves.retain(|s| {
            let drop_it = s.who.pd == target;
            if drop_it { release_ids.push(s.query_id); }
            !drop_it
        });
        if let Some(e) = engine.as_deref_mut() {
            for qid in release_ids { self.release_plain_query_if_unused(e, qid); }
        }
        for sr in &mut self.secure_resolves { sr.waiters.retain(|w| w.pd != target); }
        let mut drop_mdns_socks = Vec::new();
        self.mdns_resolves.retain(|mr| {
            let drop_it = mr.waiter.pd == target;
            if drop_it { drop_mdns_socks.push(mr.socket); }
            !drop_it
        });
        for s in drop_mdns_socks { self.release_mdns_socket(engine.as_deref_mut(), s); }
        let slots = &mut self.slots;
        self.secure_resolves.retain(|sr| {
            if sr.waiters.is_empty() && sr.phase != SecurePhase::Done {
                slots[sr.flow].free(sr.flow, engine.as_deref_mut());
            }
            !sr.waiters.is_empty()
        });
    }
    /// A program that ended holds nothing here.
    pub fn retire(&mut self, who: Identity, mut engine: Option<&mut Engine<'static>>) {
        for (i, slot) in self.slots.iter_mut().enumerate() {
            if slot.owner.is_some_and(|(o, _)| o == who) { slot.free(i, engine.as_deref_mut()); }
        }
        for (i, socket) in self.sockets.iter_mut().enumerate() {
            if socket.is_some_and(|(o, _)| o == who) { *socket = None; if let Some(e) = engine.as_deref_mut() { e.open_udp_close(i); } }
        }
        self.grants.retain(|g| !(g.owner_pd == who.pd && g.owner_task == who.task));
        let mut release_ids = Vec::new();
        self.plain_resolves.retain(|s| {
            let drop_it = s.who == who;
            if drop_it { release_ids.push(s.query_id); }
            !drop_it
        });
        if let Some(e) = engine.as_deref_mut() {
            for qid in release_ids { self.release_plain_query_if_unused(e, qid); }
        }
        for sr in &mut self.secure_resolves { sr.waiters.retain(|w| *w != who); }
        let mut drop_mdns_socks = Vec::new();
        self.mdns_resolves.retain(|mr| {
            let drop_it = mr.waiter == who;
            if drop_it { drop_mdns_socks.push(mr.socket); }
            !drop_it
        });
        for s in drop_mdns_socks { self.release_mdns_socket(engine.as_deref_mut(), s); }
        let slots = &mut self.slots;
        self.secure_resolves.retain(|sr| {
            if sr.waiters.is_empty() && sr.phase != SecurePhase::Done {
                slots[sr.flow].free(sr.flow, engine.as_deref_mut());
            }
            !sr.waiters.is_empty()
        });
    }
    /// One grant word from Files (`sex_config::keychain::NET_OP`); none is answered.
    pub fn keychain_grant(&mut self, a0: u64, a1: u64, a2: u64) {
        let now = sex_pdx::get_ticks();
        self.grants.retain(|g| g.until > now);
        let Some(g) = self.grant_stage.take(a0, a1, a2, now) else { return };
        // A newer grant for the same flow replaces the old; a few at most per program.
        self.grants.retain(|o| !(o.owner_pd == g.owner_pd && o.owner_task == g.owner_task && o.flow == g.flow));
        if self.grants.iter().filter(|o| o.owner_pd == g.owner_pd).count() >= 8 { return; }
        sex_pdx::serial_record!("[net.keychain.grant] target={} flow={}", g.owner_pd, g.flow);
        self.grants.push(g);
    }
    pub fn handle(&mut self, who: Identity, a: u64, value: u64, engine: Option<&mut Engine<'static>>, now: u64) -> u64 {
        let seq = (a & 0xFF_FFFF) as u32;
        let kind = (a >> 32) as u8;
        let number = w::flow_of(a);
        let Some(engine) = engine else { return w::reply(seq, w::OFFLINE, 0) };
        let spindles = sex_pdx::app_catalog::SPINDLE_TARGETS;
        let program = program_index(who.pd);
        // A program reaches the network only in a run Shell bound, because the person asked.
        if program.is_some_and(|k| self.bound[k] != who.task || who.task == 0) { return w::reply(seq, w::DENIED, 0); }
        let index = spindles.iter().position(|t| *t == who.pd)
            .or_else(|| sex_pdx::browser_sources::PLANS.iter().position(|p| p.target() == who.pd).map(|i| spindles.len() + i))
            .or_else(|| program.map(|k| w::PROGRAM_INDEX_BASE + k));
        let Some(index) = index else { return w::reply(seq, w::DENIED, 0) };
        // A fresh view every call: program indexes are reused by the next program, so a
        // cached address can point at a region that no longer belongs to this caller.
        let Ok(view) = sex_pdx::memory_region_view(w::provider_slot(index), 0, w::REGION_BYTES as u64, QUERY_VIEW | READ | WRITE) else { return w::reply(seq, w::FAILED, 0) };
        let region = unsafe { core::slice::from_raw_parts_mut(view.virtual_address as *mut u8, w::REGION_BYTES) };
        if number >= w::CLIENT_FLOWS { return w::reply(seq, w::INVALID, 0); }
        if !self.attached {
            let b = unsafe { OpenBuffers {
                dns_rx_meta: &mut *core::ptr::addr_of_mut!(DNS_RX_META), dns_rx: &mut *core::ptr::addr_of_mut!(DNS_RX),
                dns_tx_meta: &mut *core::ptr::addr_of_mut!(DNS_TX_META), dns_tx: &mut *core::ptr::addr_of_mut!(DNS_TX) } };
            if engine.open_attach(b).is_err() { return w::reply(seq, w::FAILED, 0); }
            self.attached = true;
        }
        // The caller's flow by its own number. CONNECT and LISTEN take a free one when it
        // has none. UDP sockets are numbered by the caller in the same way, apart.
        let mine = self.slots.iter().position(|s| s.owner == Some((who, number)));
        let socket = self.sockets.iter().position(|s| *s == Some((who, number)));
        match kind {
            // Many flows at once, for `poll` and async runtimes: one call, not one per flow.
            w::READY => {
                let n = (value as usize).min(w::READY_MAX);
                let mut flows = [0u8; w::READY_MAX];
                flows[..n].copy_from_slice(&region[..n]);
                let mut any = 0u32;
                for (at, &f) in flows[..n].iter().enumerate() {
                    let bits = if let Some(j) = self.slots.iter().position(|s| s.owner == Some((who, f))) {
                        let slot = &self.slots[j];
                        if slot.tls.is_some() { w::READY_UNKNOWN }
                        else if slot.listening != 0 { if engine.open_connected(j) { w::READY_READABLE } else { 0 } }
                        else {
                            let (readable, writable) = engine.open_flow_ready(j);
                            let room = if writable { w::READY_WRITABLE } else { 0 };
                            match engine.open_state(j) {
                                OpenState::Opening => w::READY_OPENING,
                                OpenState::Open => room | if readable { w::READY_READABLE } else { 0 },
                                OpenState::PeerClosed => room | w::READY_READABLE | w::READY_HUP,
                                OpenState::Closed => w::READY_READABLE | w::READY_HUP,
                            }
                        }
                    } else if let Some(k) = self.sockets.iter().position(|s| *s == Some((who, f))) {
                        let (readable, writable) = engine.open_udp_ready(k);
                        (if readable { w::READY_READABLE } else { 0 }) | if writable { w::READY_WRITABLE } else { 0 }
                    } else { w::READY_READABLE | w::READY_HUP };
                    if bits & (w::READY_READABLE | w::READY_WRITABLE | w::READY_HUP) != 0 { any += 1; }
                    region[at] = bits;
                }
                return w::reply(seq, w::OK, any);
            }
            w::UDP_BIND => {
                let Some(k) = socket.or_else(|| self.sockets.iter().position(|s| s.is_none())).or_else(|| self.grow_sockets(engine)) else { return w::reply(seq, w::BUSY, 0) };
                if value > u16::MAX as u64 { return w::reply(seq, w::INVALID, 0); }
                return match engine.open_udp_bind(k, value as u16) {
                    Ok(port) => { self.sockets[k] = Some((who, number)); w::reply(seq, w::OK, port as u32) }
                    Err(e) => { self.sockets[k] = None; engine.open_udp_close(k); w::reply(seq, if e == sex_net::Error::Busy { w::IN_USE } else { w::FAILED }, 0) }
                };
            }
            w::UDP_SEND => {
                let Some(k) = socket else { return w::reply(seq, w::FAILED, 0) };
                let len = value as usize;
                if len > w::REGION_BYTES - w::ENDPOINT_BYTES { return w::reply(seq, w::INVALID, 0); }
                let Some((family, bytes, port)) = w::endpoint_of(&region[..w::ENDPOINT_BYTES]) else { return w::reply(seq, w::INVALID, 0) };
                let Some(to) = address(family, bytes) else { return w::reply(seq, w::INVALID, 0) };
                let payload = &region[w::ENDPOINT_BYTES..w::ENDPOINT_BYTES + len];
                let sent = engine.open_udp_send(k, to, port, payload);
                self.udp_logged = self.udp_logged.saturating_add(1);
                if self.udp_logged <= 24 || self.udp_logged.is_power_of_two() {
                    let l = engine.loopback_counts();
                    sex_pdx::serial_record!("[sexnet.udp.send] n={} socket={} to={:?}:{} bytes={} result={:?} local={:?} looped_arp={} looped_v4={} rx_full={} out={}", self.udp_logged, k, to, port, len, sent, engine.open_lease().map(|l| l.address), l[0], l[1], l[2], l[3]);
                }
                return match sent {
                    Ok(true) => w::reply(seq, w::OK, len as u32), Ok(false) => w::reply(seq, w::WAIT, 0),
                    Err(sex_net::Error::Length) => w::reply(seq, w::INVALID, 0), Err(_) => w::reply(seq, w::FAILED, 0),
                };
            }
            w::UDP_RECEIVE => {
                let Some(k) = socket else { return w::reply(seq, w::FAILED, 0) };
                let room = (value as usize).min(w::REGION_BYTES - w::ENDPOINT_BYTES);
                let (head, body) = region.split_at_mut(w::ENDPOINT_BYTES);
                let got = engine.open_udp_receive(k, &mut body[..room]);
                if let Ok(Some((_, port, n))) = &got {
                    if *port == dnssd::MDNS_PORT {
                        if let Ok(pkt) = dnssd::Packet::parse(&body[..*n]) {
                            if pkt.is_response() {
                                self.mdns_cache.ingest_packet(&pkt, sex_pdx::get_ticks());
                            }
                        }
                    }
                }
                if !matches!(got, Ok(None)) {
                    self.udp_got = self.udp_got.saturating_add(1);
                    if self.udp_got <= 24 || self.udp_got.is_power_of_two() { sex_pdx::serial_record!("[sexnet.udp.receive] n={} socket={} result={:?}", self.udp_got, k, got.map(|g| g.map(|(a, p, n)| (a, p, n)))); }
                }
                return match got {
                    Ok(Some((from, port, n))) => { put(head, from); head[17..19].copy_from_slice(&port.to_be_bytes()); w::reply(seq, w::OK, n as u32) }
                    Ok(None) => w::reply(seq, w::WAIT, 0),
                    Err(_) => w::reply(seq, w::FAILED, 0),
                };
            }
            w::CLOSE => if let Some(k) = socket {
                self.sockets[k] = None; engine.open_udp_close(k);
                if mine.is_none() { return w::reply(seq, w::OK, 0); }
            },
            _ => {}
        }
        let flow = match kind {
            w::CONNECT | w::CONNECT_TO | w::LISTEN => match mine.or_else(|| self.free_slot(engine, None)) {
                Some(i) => { self.slots[i].owner = Some((who, number)); self.slots[i].listening = 0; Some(i) }
                None => return w::reply(seq, w::BUSY, 0),
            },
            w::UP | w::RESOLVE | w::RESOLVE_ALL | w::ADDRESSES | w::DNS_MODE | w::DNS_STATS => None,
            // A flow that is not the caller's is closed, as far as the caller can tell.
            w::STATE if mine.is_none() => return w::reply(seq, w::OK, w::STATE_CLOSED),
            w::CLOSE if mine.is_none() => return w::reply(seq, w::OK, 0),
            _ => match mine { Some(i) => Some(i), None => return w::reply(seq, w::FAILED, 0) },
        };
        let i = flow.unwrap_or(0);
        match kind {
            w::UP => {
                if let Some(l) = engine.open_lease().filter(|_| !self.announced) {
                    self.announced = true;
                    let (g, d) = (l.gateway.unwrap_or([0; 4]), l.dns.unwrap_or([0; 4]));
                    sex_pdx::serial_record!("[net.dhcp.lease] address={}.{}.{}.{}/{} gateway={}.{}.{}.{} dns={}.{}.{}.{}", l.address[0], l.address[1], l.address[2], l.address[3], l.prefix, g[0], g[1], g[2], g[3], d[0], d[1], d[2], d[3]);
                }
                if let Some(a) = engine.open_global6().filter(|_| !self.announced6) {
                    self.announced6 = true;
                    let (a, r) = (hex6(&a), hex6(&engine.open_router6().unwrap_or([0; 16])));
                    // Every group, in hex; programs show the short form.
                    sex_pdx::serial_record!("[net.ipv6.slaac] address={:x}:{:x}:{:x}:{:x}:{:x}:{:x}:{:x}:{:x} router={:x}:{:x}:{:x}:{:x}:{:x}:{:x}:{:x}:{:x}", a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]);
                }
                // Either family is enough: a DHCP lease, or a global IPv6 address.
                if engine.open_ready() { w::reply(seq, w::OK, 0) } else { w::reply(seq, w::WAIT, 0) }
            }
            w::ADDRESSES => {
                let mut n = 0;
                for (a, prefix) in engine.open_addresses() {
                    if (n + 1) * (w::ADDRESS_BYTES + 1) > w::REGION_BYTES { break; }
                    let at = n * (w::ADDRESS_BYTES + 1);
                    put(&mut region[at..], a); region[at + w::ADDRESS_BYTES] = prefix; n += 1;
                }
                w::reply(seq, w::OK, n as u32)
            }
            w::DNS_MODE => {
                let req_code = value as u32;
                if req_code == w::DNS_MODE_QUERY {
                    return w::reply(seq, w::OK, dns_mode_code(engine.open_dns_mode()));
                }
                let Some(mode) = dns_mode_from_code(req_code) else { return w::reply(seq, w::INVALID, 0) };
                engine.set_open_dns_mode(mode);
                self.upstream = None;
                self.upstream_mode = None;
                sex_pdx::serial_record!("[net.dns.mode] code={} port={}", req_code, mode.port());
                w::reply(seq, w::OK, req_code)
            }
            w::DNS_STATS => {
                let mut stats = engine.open_cache_stats();
                let l1 = self.dns_cache.stats();
                stats.hits = stats.hits.max(l1.hits);
                stats.misses = stats.misses.max(l1.misses);
                region[0..8].copy_from_slice(&stats.hits.to_le_bytes());
                region[8..16].copy_from_slice(&stats.misses.to_le_bytes());
                region[16..24].copy_from_slice(&(stats.entries as u64).to_le_bytes());
                w::reply(seq, w::OK, stats.entries as u32)
            }
            w::RESOLVE | w::RESOLVE_ALL => {
                let mode = engine.open_dns_mode();
                if engine.open_cache_len() == 0 && !self.dns_cache.is_empty() {
                    self.dns_cache.clear();
                }
                self.prune_expired_resolves(engine, now);
                // value 0 asks for the next answer to the question already sent.
                if value != 0 {
                    let len = value as usize;
                    if len > 253 { return w::reply(seq, w::INVALID, 0); }
                    let mut name = [0u8; 253];
                    name[..len].copy_from_slice(&region[..len]);
                    // Test builds only: a name that makes the service fall over, to show it comes back.
                    if option_env!("SEXOS_NET_CRASH_PROBE").is_some() && &name[..len] == b"crash.invalid" { sex_pdx::serial_record!("[sexnet.crash.probe]"); unsafe { core::ptr::write_volatile(8 as *mut u8, 1) }; }
                    let six = kind == w::RESOLVE_ALL && engine.open_global6().is_some();
                    // `.local` hostnames resolve via the mDNS cache / multicast responder.
                    if is_mdns_local_name(&name[..len]) {
                        let Ok(host_str) = core::str::from_utf8(&name[..len]) else { return w::reply(seq, w::INVALID, 0) };
                        if let Some((v4, v6)) = self.mdns_cache.resolve_local_host(host_str, now) {
                            let found = Answers { v4, v6: if six { v6 } else { None } };
                            if kind == w::RESOLVE_ALL {
                                let mut n = 0;
                                for a in engine.open_answer_order(found) { put(&mut region[n * w::ADDRESS_BYTES..], a); n += 1; }
                                if n > 0 { return w::reply(seq, w::OK, n as u32); }
                            } else if let Some(a) = found.v4 {
                                region[..4].copy_from_slice(&a);
                                return w::reply(seq, w::OK, 0);
                            }
                        }
                        if !engine.open_ready() {
                            return w::reply(seq, w::NO_NAME, 0);
                        }
                        if let Some(pos) = self.mdns_resolves.iter().position(|mr| mr.waiter == who) {
                            let sock = self.mdns_resolves.swap_remove(pos).socket;
                            self.release_mdns_socket(Some(engine), sock);
                        }
                        if self.mdns_resolves.len() >= MAX_MDNS_RESOLVES {
                            return w::reply(seq, w::BUSY, 0);
                        }
                        let Some(k) = self.alloc_internal_udp(engine, MDNS_SOCKET_OWNER) else {
                            return w::reply(seq, w::BUSY, 0);
                        };
                        if engine.open_udp_bind(k, 0).is_err() {
                            self.release_mdns_socket(Some(engine), Some(k));
                            return w::reply(seq, w::FAILED, 0);
                        }
                        self.mdns_seq = self.mdns_seq.wrapping_add(1).max(1);
                        let pkt = if six {
                            dnssd::query(self.mdns_seq, &[(host_str, dnssd::rtype::A), (host_str, dnssd::rtype::AAAA)], true)
                        } else {
                            dnssd::query(self.mdns_seq, &[(host_str, dnssd::rtype::A)], true)
                        };
                        if !matches!(engine.open_udp_send(k, Address::V4(dnssd::MDNS_V4), dnssd::MDNS_PORT, &pkt), Ok(true)) {
                            self.release_mdns_socket(Some(engine), Some(k));
                            return w::reply(seq, w::NO_NAME, 0);
                        }
                        self.mdns_resolves.push(MdnsResolve {
                            waiter: who,
                            host: name,
                            host_len: len,
                            six,
                            started_at: now,
                            socket: Some(k),
                            done: None,
                        });
                        return w::reply(seq, w::WAIT, 0);
                    }
                    // Check fast L1 cache and shared engine cache first.
                    if let Some(l1) = self.dns_cache.lookup(&name[..len], six, now)
                        .filter(|a| six || a.v4.is_some() || a.v6.is_none())
                    {
                        let found = Answers { v4: l1.v4, v6: l1.v6 };
                        if kind == w::RESOLVE_ALL {
                            let mut n = 0;
                            for a in engine.open_answer_order(found) { put(&mut region[n * w::ADDRESS_BYTES..], a); n += 1; }
                            return if n > 0 { w::reply(seq, w::OK, n as u32) } else { w::reply(seq, w::NO_NAME, 0) };
                        }
                        return match found.v4 {
                            Some(a) => { region[..4].copy_from_slice(&a); w::reply(seq, w::OK, 0) }
                            None => w::reply(seq, w::NO_NAME, 0),
                        };
                    }
                    if let Ok(Some(found)) = engine.open_cache_lookup(&name[..len], six) {
                        if kind == w::RESOLVE_ALL {
                            let mut n = 0;
                            for a in engine.open_answer_order(found) { put(&mut region[n * w::ADDRESS_BYTES..], a); n += 1; }
                            return if n > 0 { w::reply(seq, w::OK, n as u32) } else { w::reply(seq, w::NO_NAME, 0) };
                        }
                        return match found.v4 {
                            Some(a) => { region[..4].copy_from_slice(&a); w::reply(seq, w::OK, 0) }
                            None => w::reply(seq, w::NO_NAME, 0),
                        };
                    }
                    // Replace any prior pending lookup owned by `who`.
                    if let Some(pos) = self.plain_resolves.iter().position(|s| s.who == who) {
                        let qid = self.plain_resolves.swap_remove(pos).query_id;
                        self.release_plain_query_if_unused(engine, qid);
                    }
                    for sr in &mut self.secure_resolves { sr.waiters.retain(|w| *w != who); }
                    let mut drop_mdns_socks = Vec::new();
                    self.mdns_resolves.retain(|mr| {
                        let drop_it = mr.waiter == who;
                        if drop_it { drop_mdns_socks.push(mr.socket); }
                        !drop_it
                    });
                    for s in drop_mdns_socks { self.release_mdns_socket(Some(engine), s); }
                    let slots = &mut self.slots;
                    self.secure_resolves.retain(|sr| {
                        if sr.waiters.is_empty() && sr.phase != SecurePhase::Done {
                            slots[sr.flow].free(sr.flow, Some(engine));
                        }
                        !sr.waiters.is_empty()
                    });

                    if mode != dns_secure::Mode::Plain {
                        // Deduplicate against an already in-flight secure lookup for the same name.
                        if let Some(existing) = self.secure_resolves.iter_mut().find(|sr| {
                            sr.host_len == len && sr.host[..len].eq_ignore_ascii_case(&name[..len]) && (sr.six || !six)
                        }) {
                            if !existing.waiters.contains(&who) { existing.waiters.push(who); }
                            return w::reply(seq, w::WAIT, 0);
                        }
                        if self.secure_resolves.len() >= MAX_RESOLVE_SLOTS {
                            return w::reply(seq, w::BUSY, 0);
                        }
                        self.secure_dns_seq = self.secure_dns_seq.wrapping_add(2) | 1;
                        let (flow, upstream_idx, server_host, exchange, req, tried_mask) = match self.start_secure_on_candidates(
                            engine,
                            mode,
                            &name[..len],
                            six,
                            self.secure_dns_seq,
                            0,
                            now,
                        ) {
                            Ok(v) => v,
                            Err(status) => return w::reply(seq, status, 0),
                        };
                        self.secure_resolves.push(SecureResolve {
                            waiters: alloc::vec![who], host: name, host_len: len, six, mode, flow,
                            phase: SecurePhase::Connecting, server_host, exchange, req, req_sent: 0,
                            started_at: now, attempt_started_at: now, upstream_idx: Some(upstream_idx),
                            tried_mask, attempts: 0, result: None,
                        });
                        return w::reply(seq, w::WAIT, 0);
                    }
                    if self.plain_resolves.len() >= MAX_RESOLVE_WAITERS {
                        return w::reply(seq, w::BUSY, 0);
                    }
                    return match engine.open_resolve_slot(&name[..len], six) {
                        Ok(query_id) => {
                            self.plain_resolves.push(PlainResolveSlot { who, host: name, host_len: len, query_id, six, started_at: now });
                            w::reply(seq, w::WAIT, 0)
                        }
                        Err(sex_net::Error::Busy) => w::reply(seq, w::BUSY, 0),
                        Err(_) => w::reply(seq, w::NO_NAME, 0),
                    };
                }

                // Poll completion (value == 0).
                if let Some(pos) = self.mdns_resolves.iter().position(|mr| mr.waiter == who) {
                    self.pump_mdns_resolves(engine);
                    let Some(done) = self.mdns_resolves[pos].done else {
                        return w::reply(seq, w::WAIT, 0);
                    };
                    self.mdns_resolves.swap_remove(pos);
                    return match done {
                        Some(found) => {
                            if kind == w::RESOLVE_ALL {
                                let mut n = 0;
                                for a in engine.open_answer_order(found) { put(&mut region[n * w::ADDRESS_BYTES..], a); n += 1; }
                                if n > 0 { w::reply(seq, w::OK, n as u32) } else { w::reply(seq, w::NO_NAME, 0) }
                            } else {
                                match found.v4 {
                                    Some(a) => { region[..4].copy_from_slice(&a); w::reply(seq, w::OK, 0) }
                                    None => w::reply(seq, w::NO_NAME, 0),
                                }
                            }
                        }
                        None => w::reply(seq, w::NO_NAME, 0),
                    };
                }
                if let Some(idx) = self.secure_resolves.iter().position(|sr| sr.waiters.contains(&who)) {
                    if self.secure_resolves[idx].phase != SecurePhase::Done {
                        return w::reply(seq, w::WAIT, 0);
                    }
                    self.secure_resolves[idx].waiters.retain(|w| *w != who);
                    let res = self.secure_resolves[idx].result;
                    if self.secure_resolves[idx].waiters.is_empty() {
                        self.secure_resolves.swap_remove(idx);
                    }
                    return match res {
                        Some(Ok(found)) => {
                            if kind == w::RESOLVE_ALL {
                                let mut n = 0;
                                for a in engine.open_answer_order(found) { put(&mut region[n * w::ADDRESS_BYTES..], a); n += 1; }
                                if n > 0 { w::reply(seq, w::OK, n as u32) } else { w::reply(seq, w::NO_NAME, 0) }
                            } else {
                                match found.v4 {
                                    Some(a) => { region[..4].copy_from_slice(&a); w::reply(seq, w::OK, 0) }
                                    None => w::reply(seq, w::NO_NAME, 0),
                                }
                            }
                        }
                        _ => w::reply(seq, w::NO_NAME, 0),
                    };
                }
                let Some(slot_pos) = self.plain_resolves.iter().position(|s| s.who == who) else {
                    return w::reply(seq, w::NO_NAME, 0);
                };
                let slot_qid = self.plain_resolves[slot_pos].query_id;
                let slot_six = self.plain_resolves[slot_pos].six;
                let slot_host = self.plain_resolves[slot_pos].host;
                let slot_host_len = self.plain_resolves[slot_pos].host_len;
                match engine.open_resolved_slot(slot_qid) {
                    Ok(Some(found)) => {
                        self.plain_resolves.swap_remove(slot_pos);
                        self.release_plain_query_if_unused(engine, slot_qid);
                        if found.v4.is_some() || slot_six {
                            let _ = self.dns_cache.insert(
                                &slot_host[..slot_host_len],
                                slot_six,
                                dns_cache::CachedAnswers { v4: found.v4, v6: found.v6 },
                                dns_cache::DEFAULT_POSITIVE_TTL_SECS,
                                now,
                            );
                        }
                        if kind == w::RESOLVE_ALL {
                            let mut n = 0;
                            for a in engine.open_answer_order(found) { put(&mut region[n * w::ADDRESS_BYTES..], a); n += 1; }
                            if n > 0 { w::reply(seq, w::OK, n as u32) } else { w::reply(seq, w::NO_NAME, 0) }
                        } else {
                            match found.v4 {
                                Some(a) => { region[..4].copy_from_slice(&a); w::reply(seq, w::OK, 0) }
                                None => w::reply(seq, w::NO_NAME, 0),
                            }
                        }
                    }
                    Ok(None) => w::reply(seq, w::WAIT, 0),
                    Err(_) => {
                        let _ = engine.open_cache_store(&slot_host[..slot_host_len], slot_six, Answers { v4: None, v6: None }, sex_net::CACHE_NEGATIVE_TTL);
                        let _ = self.dns_cache.insert(
                            &slot_host[..slot_host_len],
                            slot_six,
                            dns_cache::CachedAnswers::NEGATIVE,
                            dns_cache::DEFAULT_NEGATIVE_TTL_SECS,
                            now,
                        );
                        self.plain_resolves.swap_remove(slot_pos);
                        self.release_plain_query_if_unused(engine, slot_qid);
                        w::reply(seq, w::NO_NAME, 0)
                    }
                }
            }
            w::TLS_START => {
                let offer_h2 = (value & w::TLS_ALPN_H2_FLAG) != 0;
                let len = (value & 0xFFFF) as usize;
                if len == 0 || len > 253 { return w::reply(seq, w::INVALID, 0); }
                let mut name = [0u8; 253];
                name[..len].copy_from_slice(&region[..len]);
                let Ok(host) = core::str::from_utf8(&name[..len]) else { return w::reply(seq, w::INVALID, 0) };
                let Some((mut seed, seconds)) = Self::seed_and_time() else { return w::reply(seq, w::FAILED, 0) };
                let alpn: &[&[u8]] = if (value & w::TLS_ALPN_NONE_FLAG) != 0 { &[] } else if offer_h2 { &[b"h2", b"http/1.1"] } else { &[b"http/1.1"] };
                let started = {
                    let cache = self.tls_cache();
                    Session::start_with_cache(host, &mut seed, seconds, alpn, cache)
                };
                let slot = &mut self.slots[i];
                slot.tls = None; slot.host.clear();
                slot.tls_started_at = None;
                slot.out_at = 0; slot.out_len = 0;
                match started {
                    Ok(session) => { slot.tls = Some(session); slot.host = host.as_bytes().to_ascii_lowercase(); slot.tls_started_at = Some(now); slot.last_active_at = Some(now); slot.told = false; self.tls_used = true; w::reply(seq, w::OK, 0) }
                    Err(_) => w::reply(seq, w::FAILED, 0),
                }
            }
            w::TLS_ALPN => {
                let Some(tls) = self.slots[i].tls.as_ref() else { return w::reply(seq, w::FAILED, 0) };
                let proto = match tls.alpn() {
                    Some(b"h2") => w::ALPN_H2,
                    Some(b"http/1.1") => w::ALPN_HTTP11,
                    _ => w::ALPN_NONE,
                };
                let resumed = if tls.resumed() { w::TLS_RESUMED_BIT } else { 0 };
                w::reply(seq, w::OK, proto | resumed)
            }
            w::TLS_STAGE => {
                let Some(tls) = self.slots[i].tls.as_ref() else { return w::reply(seq, w::FAILED, 0) };
                let value = match tls.stage() {
                    Stage::Handshake => w::TLS_HANDSHAKE,
                    Stage::Ready | Stage::Finished => w::TLS_READY,
                    Stage::Failed(Some(Failure::Certificate)) => w::TLS_FAILED_CERTIFICATE,
                    Stage::Failed(Some(Failure::Signature)) => w::TLS_FAILED_SIGNATURE,
                    Stage::Failed(_) => w::TLS_FAILED_OTHER,
                };
                w::reply(seq, w::OK, value)
            }
            w::FINISH_REQUEST => {
                if let Some(tls) = self.slots[i].tls.as_mut() { tls.finish_request(); }
                w::reply(seq, w::OK, 0)
            }
            w::CONNECT | w::CONNECT_TO => {
                let to = if kind == w::CONNECT { Some(Address::V4(((value >> 16) as u32).to_be_bytes())) }
                    else { w::address_of(&region[..w::ADDRESS_BYTES]).and_then(|(f, b)| address(f, b)) };
                let port = if kind == w::CONNECT { value as u16 } else { u16::try_from(value).unwrap_or(0) };
                let slot = &mut self.slots[i];
                slot.tls = None; slot.host.clear();
                slot.tls_started_at = None;
                slot.out_at = 0; slot.out_len = 0;
                let Some(to) = to.filter(|_| port != 0) else { slot.free(i, Some(engine)); return w::reply(seq, w::INVALID, 0) };
                match engine.open_connect(i, to, port) { Ok(()) => {
                    self.slots[i].connect_at = sex_pdx::get_ticks().max(1);
                    self.slots[i].last_active_at = Some(now);
                    // Spindle's flows (the tether) may idle for minutes between commands.
                    if index < spindles.len() { engine.open_keep_alive(i, true); }
                    w::reply(seq, w::OK, 0)
                } Err(_) => { slot.free(i, Some(engine)); w::reply(seq, w::FAILED, 0) } }
            }
            w::LISTEN => {
                let slot = &mut self.slots[i];
                slot.tls = None; slot.host.clear();
                slot.tls_started_at = None;
                slot.out_at = 0; slot.out_len = 0;
                let port = u16::try_from(value).unwrap_or(0);
                match engine.open_listen(i, port) {
                    Ok(()) => { slot.listening = port; w::reply(seq, w::OK, 0) }
                    Err(e) => { slot.free(i, Some(engine)); w::reply(seq, if e == sex_net::Error::Busy { w::IN_USE } else { w::FAILED }, 0) }
                }
            }
            w::ACCEPT => {
                let port = self.slots[i].listening;
                let Ok(new) = u8::try_from(value) else { return w::reply(seq, w::INVALID, 0) };
                if port == 0 || new >= w::CLIENT_FLOWS || self.slots.iter().any(|s| s.owner == Some((who, new))) { return w::reply(seq, w::INVALID, 0); }
                if !engine.open_connected(i) { return w::reply(seq, w::WAIT, 0); }
                // The connection keeps its flow under the new number; another flow takes
                // over listening under the old one.
                let Some(j) = self.free_slot(engine, Some(i)) else { return w::reply(seq, w::BUSY, 0) };
                if engine.open_listen(j, port).is_err() { return w::reply(seq, w::FAILED, 0); }
                self.slots[j].owner = Some((who, number)); self.slots[j].listening = port;
                self.slots[i].owner = Some((who, new)); self.slots[i].listening = 0;
                self.slots[i].last_active_at = Some(now);
                if let Some((a, p)) = engine.open_peer(i) { put(region, a); region[17..19].copy_from_slice(&p.to_be_bytes()); }
                // A server may think for minutes before it answers (Zebra writing a reply),
                // and its client sends nothing meanwhile: keep-alives keep the 30 s
                // silence timeout for peers that are really gone.
                engine.open_keep_alive(i, true);
                w::reply(seq, w::OK, 0)
            }
            w::SHUTDOWN => { self.slots[i].last_active_at = Some(now); engine.open_shutdown(i); w::reply(seq, w::OK, 0) }
            w::STATE if self.slots[i].tls.is_some() => {
                let drained = self.slots[i].tls.as_ref().is_some_and(|t| t.drained());
                w::reply(seq, w::OK, if drained { w::STATE_PEER_CLOSED } else { w::STATE_OPEN })
            }
            w::STATE => {
                self.note_closed(i, engine);
                // A connect that took over a second says so once: the sexnet side of a
                // client's connect_ms (SYN to open, ARP included).
                if self.slots[i].connect_at != 0 && !matches!(engine.open_state(i), OpenState::Opening) {
                    let ms = sex_pdx::get_ticks().saturating_sub(self.slots[i].connect_at);
                    self.slots[i].connect_at = 0;
                    if ms >= 1000 { sex_pdx::serial_record!("[net.open.slow_connect] flow={} ms={} peer={:?} tx_queued={}", i, ms, engine.open_peer(i), engine.tx_queued()); }
                }
                let state = match engine.open_state(i) {
                    OpenState::Opening => w::STATE_OPENING, OpenState::Open => w::STATE_OPEN,
                    OpenState::PeerClosed => w::STATE_PEER_CLOSED, OpenState::Closed => w::STATE_CLOSED,
                };
                w::reply(seq, w::OK, state)
            }
            w::SEND_SECRET => {
                let len = value as usize;
                self.grants.retain(|g| g.until > now);
                let Some(k) = self.grants.iter().position(|g| g.owner_pd == who.pd && g.owner_task == who.task && g.flow == number) else {
                    // Files' grant may still be on its way.
                    return w::reply(seq, w::WAIT, 0);
                };
                let slot = &mut self.slots[i];
                let Some(tls) = slot.tls.as_mut() else { self.grants.swap_remove(k); return w::reply(seq, w::DENIED, 0) };
                // Only once the site's certificate has been checked against the host.
                if len == 0 || len > w::SECRET_SEND_MAX || tls.stage() != Stage::Ready { return w::reply(seq, w::INVALID, 0); }
                let g = &self.grants[k];
                // The value goes only to a host the entry names, on this program's own flow.
                if slot.host.is_empty() || !leeloo_keychain::host_list_matches(g.host_list(), &slot.host) {
                    sex_pdx::serial_record!("[net.keychain.denied] target={} flow={} reason=host", who.pd, number);
                    self.grants.swap_remove(k);
                    return w::reply(seq, w::DENIED, 0);
                }
                let mut filled = match leeloo_keychain::fill(&region[..len], g.name(), g.value(), w::SECRET_SEND_MAX + leeloo_keychain::VALUE_MAX * 4) {
                    Ok(f) => f,
                    Err(_) => {
                        sex_pdx::serial_record!("[net.keychain.denied] target={} flow={} reason=request", who.pd, number);
                        self.grants.swap_remove(k);
                        return w::reply(seq, w::DENIED, 0);
                    }
                };
                // All of it or nothing, so the caller never resends half a key.
                if tls.send_room() < filled.len() { leeloo_keychain::wipe(&mut filled); return w::reply(seq, w::WAIT, 0); }
                let sent = tls.send(&filled);
                if sent > 0 { slot.last_active_at = Some(now); }
                leeloo_keychain::wipe(&mut filled);
                self.grants.swap_remove(k);
                sex_pdx::serial_record!("[net.keychain.filled] target={} flow={} sent={}", who.pd, number, sent);
                w::reply(seq, w::OK, len as u32)
            }
            w::SEND => {
                // The whole request straight from the shared region (it was copied 1 KiB at
                // a time, so a 64 KiB write took 64 round trips).
                let take = (value as usize).min(w::REGION_BYTES);
                if let Some(tls) = self.slots[i].tls.as_mut() {
                    // A session whose task has ended takes nothing more (a kept connection
                    // the site closed): fail, so the caller starts over on a new one.
                    if !matches!(tls.stage(), Stage::Handshake | Stage::Ready) { return w::reply(seq, w::FAILED, 0); }
                    let n = tls.send(&region[..take]);
                    if n > 0 { self.slots[i].last_active_at = Some(now); }
                    return w::reply(seq, w::OK, n as u32);
                }
                match engine.open_send(i, &region[..take]) { Ok(n) => { if n > 0 { self.slots[i].last_active_at = Some(now); } w::reply(seq, w::OK, n as u32) }, Err(_) => { self.note_closed(i, engine); w::reply(seq, w::FAILED, 0) } }
            }
            w::RECEIVE => {
                let len = (value as usize).min(w::REGION_BYTES);
                if let Some(tls) = self.slots[i].tls.as_mut() {
                    let n = tls.receive(&mut region[..len]);
                    if n > 0 { self.slots[i].last_active_at = Some(now); }
                    return w::reply(seq, w::OK, n as u32);
                }
                match engine.open_receive(i, &mut region[..len]) { Ok(n) => { if n > 0 { self.slots[i].last_active_at = Some(now); } w::reply(seq, w::OK, n as u32) }, Err(_) => w::reply(seq, w::FAILED, 0) }
            }
            w::CLOSE => { self.slots[i].free(i, Some(engine)); w::reply(seq, w::OK, 0) }
            _ => w::reply(seq, w::INVALID, 0),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::boxed::Box;
    use alloc::format;

    const OUR_MAC: [u8; 6] = [0x52, 0x54, 0x00, 0x12, 0x34, 0x56];
    const PEER_MAC: [u8; 6] = [0x02, 0x00, 0x00, 0x00, 0x00, 0x01];
    const LOCAL_IP: [u8; 4] = [10, 0, 2, 15];
    const GW_IP: [u8; 4] = [10, 0, 2, 2];
    const DNS_IP: [u8; 4] = [10, 0, 2, 3];

    fn ip_checksum(bytes: &[u8]) -> u16 {
        let mut s = 0u32;
        for c in bytes.chunks(2) {
            s += u16::from_be_bytes([c[0], *c.get(1).unwrap_or(&0)]) as u32;
        }
        while s >> 16 != 0 {
            s = (s & 0xffff) + (s >> 16);
        }
        !(s as u16)
    }

    fn udp_frame(
        dst_mac: [u8; 6],
        src_ip: [u8; 4],
        dst_ip: [u8; 4],
        sport: u16,
        dport: u16,
        body: &[u8],
    ) -> Vec<u8> {
        let mut v = alloc::vec![0u8; 42 + body.len()];
        v[..6].copy_from_slice(&dst_mac);
        v[6..12].copy_from_slice(&PEER_MAC);
        v[12..14].copy_from_slice(&[8, 0]);
        v[14] = 0x45;
        v[16..18].copy_from_slice(&((28 + body.len()) as u16).to_be_bytes());
        v[20] = 0x40;
        v[22] = 64;
        v[23] = 17;
        v[26..30].copy_from_slice(&src_ip);
        v[30..34].copy_from_slice(&dst_ip);
        let csum = ip_checksum(&v[14..34]);
        v[24..26].copy_from_slice(&csum.to_be_bytes());
        v[34..36].copy_from_slice(&sport.to_be_bytes());
        v[36..38].copy_from_slice(&dport.to_be_bytes());
        v[38..40].copy_from_slice(&((8 + body.len()) as u16).to_be_bytes());
        v[42..].copy_from_slice(body);
        let mut pseudo = Vec::from(&v[26..34]);
        pseudo.extend_from_slice(&[0, 17]);
        pseudo.extend_from_slice(&((8 + body.len()) as u16).to_be_bytes());
        pseudo.extend_from_slice(&v[34..]);
        let ucsum = match ip_checksum(&pseudo) {
            0 => 0xFFFF,
            n => n,
        };
        v[40..42].copy_from_slice(&ucsum.to_be_bytes());
        v
    }

    fn arp_reply_for(peer: [u8; 4]) -> Vec<u8> {
        let mut p = alloc::vec![0u8; 60];
        p[..6].copy_from_slice(&OUR_MAC);
        p[6..12].copy_from_slice(&PEER_MAC);
        p[12..22].copy_from_slice(&[8, 6, 0, 1, 8, 0, 6, 4, 0, 2]);
        p[22..28].copy_from_slice(&PEER_MAC);
        p[28..32].copy_from_slice(&peer);
        p[32..38].copy_from_slice(&OUR_MAC);
        p[38..42].copy_from_slice(&LOCAL_IP);
        p
    }

    fn dhcp_reply(xid: &[u8], msg_type: u8) -> Vec<u8> {
        let mut b = alloc::vec![0u8; 240];
        b[0] = 2; // BOOTREPLY
        b[1] = 1; // Ethernet
        b[2] = 6; // HLEN
        b[4..8].copy_from_slice(xid);
        b[16..20].copy_from_slice(&LOCAL_IP); // yiaddr
        b[20..24].copy_from_slice(&GW_IP); // siaddr
        b[28..34].copy_from_slice(&OUR_MAC);
        b[236..240].copy_from_slice(&[99, 130, 83, 99]); // magic cookie
        b.extend_from_slice(&[53, 1, msg_type]); // DHCP Message Type (2=OFFER, 5=ACK)
        b.extend_from_slice(&[54, 4]);
        b.extend_from_slice(&GW_IP); // Server ID
        b.extend_from_slice(&[51, 4]);
        b.extend_from_slice(&3600u32.to_be_bytes()); // Lease time
        b.extend_from_slice(&[1, 4, 255, 255, 255, 0]); // Subnet mask
        b.extend_from_slice(&[3, 4]);
        b.extend_from_slice(&GW_IP); // Router
        b.extend_from_slice(&[6, 4]);
        b.extend_from_slice(&DNS_IP); // DNS
        b.push(255); // End
        udp_frame([0xff; 6], GW_IP, [255; 4], 67, 68, &b)
    }

    fn new_engine_with_lease() -> (Service, Engine<'static>, u64) {
        let cfg = sex_pdx::network_config::Config::CONTROLLED;
        let mut engine = Engine::new(
            cfg,
            OUR_MAC,
            1,
            0x7365_786f_735f_3736,
            Box::leak(Box::new([0; sex_net::FLOW_BYTES])),
            Box::leak(Box::new([0; sex_net::FLOW_BYTES])),
            Box::leak(Box::new([0; sex_net::FLOW_BYTES])),
            Box::leak(Box::new([0; sex_net::FLOW_BYTES])),
            Box::leak(Box::new([sex_net::DnsMetadata::EMPTY])),
            Box::leak(Box::new([0; sex_net::DNS_BYTES])),
            Box::leak(Box::new([sex_net::DnsMetadata::EMPTY])),
            Box::leak(Box::new([0; sex_net::DNS_BYTES])),
        )
        .unwrap();
        let mut svc = Service::new();
        let mut now = 10u64;
        sex_pdx::set_ticks(now);
        // Attach open side via a Spindle caller (PD 12).
        let spindle = Identity { pd: 12, task: 12 };
        let rep = svc.handle(spindle, w::request(1, w::UP), 0, Some(&mut engine), sex_pdx::get_ticks());
        assert_eq!(w::decode_reply(rep), Some((1, w::WAIT, 0)));

        // Complete DHCPDISCOVER -> DHCPOFFER -> DHCPREQUEST -> DHCPACK.
        let mut stage = 0u8;
        for _ in 0..32 {
            now += 10;
            sex_pdx::set_ticks(now);
            engine.advance(now);
            while let Some(f) = engine.take_frame() {
                let bytes = &f.bytes[..f.length];
                if bytes.len() >= 42 + 240 && bytes[12..14] == [8, 0] && bytes[23] == 17 {
                    let sport = u16::from_be_bytes([bytes[34], bytes[35]]);
                    let dport = u16::from_be_bytes([bytes[36], bytes[37]]);
                    if sport == 68 && dport == 67 {
                        let xid = &bytes[42 + 4..42 + 8];
                        let msg = if stage == 0 {
                            stage = 1;
                            2
                        } else {
                            stage = 2;
                            5
                        };
                        let _ = engine.submit_frame(&dhcp_reply(xid, msg));
                    }
                }
            }
            if engine.open_lease().is_some() {
                break;
            }
        }
        assert!(engine.open_lease().is_some(), "DHCP lease must be acquired");
        // Seed ARP for gateway & DNS server so TCP/UDP frames transmit immediately.
        let _ = engine.submit_frame(&arp_reply_for(GW_IP));
        let _ = engine.submit_frame(&arp_reply_for(DNS_IP));
        now += 1;
        sex_pdx::set_ticks(now);
        engine.advance(now);
        (svc, engine, now)
    }

    fn caller_id(idx: usize) -> Identity {
        let spindles = sex_pdx::app_catalog::SPINDLE_TARGETS;
        if idx < spindles.len() {
            let pd = spindles[idx];
            return Identity { pd, task: pd };
        }
        let b_idx = idx - spindles.len();
        let plans = sex_pdx::browser_sources::PLANS;
        if b_idx < plans.len() {
            let pd = plans[b_idx].target();
            return Identity { pd, task: pd };
        }
        let p_idx = b_idx - plans.len();
        let prog = sex_pdx::app_catalog::INCARNATIONS
            .iter()
            .filter(|i| i.app == sex_pdx::app_catalog::App::Program)
            .nth(p_idx)
            .expect("enough catalog callers");
        Identity { pd: prog.target, task: 100 + p_idx as u32 }
    }

    fn provider_region_mut(who: Identity) -> &'static mut [u8] {
        let spindles = sex_pdx::app_catalog::SPINDLE_TARGETS;
        let idx = spindles
            .iter()
            .position(|t| *t == who.pd)
            .or_else(|| {
                sex_pdx::browser_sources::PLANS
                    .iter()
                    .position(|p| p.target() == who.pd)
                    .map(|i| spindles.len() + i)
            })
            .or_else(|| program_index(who.pd).map(|k| w::PROGRAM_INDEX_BASE + k))
            .unwrap();
        let v = sex_pdx::memory_region_view(
            w::provider_slot(idx),
            0,
            w::REGION_BYTES as u64,
            QUERY_VIEW | READ | WRITE,
        )
        .unwrap();
        unsafe { core::slice::from_raw_parts_mut(v.virtual_address as *mut u8, w::REGION_BYTES) }
    }

    fn bind_all_programs(svc: &mut Service) {
        for (k, inc) in sex_pdx::app_catalog::INCARNATIONS
            .iter()
            .filter(|i| i.app == sex_pdx::app_catalog::App::Program)
            .enumerate()
        {
            svc.bind(inc.target, 100 + k as u32);
        }
    }

    fn write_host(who: Identity, host: &[u8]) -> u64 {
        let reg = provider_region_mut(who);
        reg[..host.len()].copy_from_slice(host);
        host.len() as u64
    }

    fn make_dns_a_reply(question: &[u8], ip: [u8; 4], ttl: u32) -> Vec<u8> {
        let mut r = question.to_vec();
        r[2] = 0x81;
        r[3] = 0x80;
        r[7] = 1; // ANCOUNT=1
        r.extend_from_slice(&[0xc0, 0x0c, 0, 1, 0, 1]);
        r.extend_from_slice(&ttl.to_be_bytes());
        r.extend_from_slice(&4u16.to_be_bytes());
        r.extend_from_slice(&ip);
        r
    }

    fn make_dns_nxdomain(question: &[u8]) -> Vec<u8> {
        let mut r = question.to_vec();
        r[2] = 0x81;
        r[3] = 0x83; // RCODE=3 NXDOMAIN
        r[7] = 0;
        r
    }

    #[test]
    fn sixteen_slot_plain_resolves_and_same_name_dedup() {
        let (mut svc, mut engine, _now) = new_engine_with_lease();
        bind_all_programs(&mut svc);

        // 16 distinct hostnames occupy all 16 concurrent plain engine slots.
        for k in 0..16usize {
            let who = caller_id(k);
            let name = format!("p{}.example.test", k);
            let len = write_host(who, name.as_bytes());
            let rep = svc.handle(who, w::request(10 + k as u32, w::RESOLVE), len, Some(&mut engine), sex_pdx::get_ticks());
            assert_eq!(w::decode_reply(rep), Some((10 + k as u32, w::WAIT, 0)));
        }
        assert_eq!(svc.plain_resolves.len(), 16);

        // 17th distinct hostname hits BUSY (16-slot engine cap).
        let c16 = caller_id(16);
        let len16 = write_host(c16, b"p16.example.test");
        let rep16 = svc.handle(c16, w::request(26, w::RESOLVE), len16, Some(&mut engine), sex_pdx::get_ticks());
        assert_eq!(w::decode_reply(rep16), Some((26, w::BUSY, 0)));

        // Deduplicating on an already in-flight hostname succeeds (WAIT) and shares the slot.
        for k in 16..32usize {
            let who = caller_id(k);
            let len = write_host(who, b"p0.example.test");
            let rep = svc.handle(who, w::request(50 + k as u32, w::RESOLVE), len, Some(&mut engine), sex_pdx::get_ticks());
            assert_eq!(w::decode_reply(rep), Some((50 + k as u32, w::WAIT, 0)));
        }
        assert_eq!(svc.plain_resolves.len(), MAX_RESOLVE_WAITERS);
        let first_qid = svc.plain_resolves[0].query_id;
        assert_eq!(
            svc.plain_resolves.iter().filter(|s| s.query_id == first_qid).count(),
            17
        );

        // 33rd waiter hits MAX_RESOLVE_WAITERS cap.
        let c32 = caller_id(32);
        let len32 = write_host(c32, b"p0.example.test");
        let rep32 = svc.handle(c32, w::request(99, w::RESOLVE), len32, Some(&mut engine), sex_pdx::get_ticks());
        assert_eq!(w::decode_reply(rep32), Some((99, w::BUSY, 0)));
    }

    #[test]
    fn sixteen_slot_secure_resolves_and_same_name_dedup() {
        let (mut svc, mut engine, _now) = new_engine_with_lease();
        bind_all_programs(&mut svc);

        let c0 = caller_id(0);
        let rep = svc.handle(
            c0,
            w::request(1, w::DNS_MODE),
            w::DNS_MODE_DOH_CLOUDFLARE as u64,
            Some(&mut engine),
            sex_pdx::get_ticks(),
        );
        assert_eq!(w::decode_reply(rep), Some((1, w::OK, w::DNS_MODE_DOH_CLOUDFLARE)));

        // 16 distinct hostnames occupy all 16 secure_resolves slots.
        for k in 0..16usize {
            let who = caller_id(k);
            let name = format!("s{}.example.test", k);
            let len = write_host(who, name.as_bytes());
            let rep = svc.handle(who, w::request(10 + k as u32, w::RESOLVE), len, Some(&mut engine), sex_pdx::get_ticks());
            assert_eq!(w::decode_reply(rep), Some((10 + k as u32, w::WAIT, 0)));
        }
        assert_eq!(svc.secure_resolves.len(), MAX_RESOLVE_SLOTS);
        for sr in &svc.secure_resolves {
            assert_eq!(sr.upstream_idx, Some(0));
            assert_eq!(sr.server_host, "cloudflare-dns.com");
            assert_eq!(sr.exchange.protocol, doh_doq::UpstreamProtocol::DoHPost);
        }

        // 17th distinct name returns BUSY.
        let c16 = caller_id(16);
        let len16 = write_host(c16, b"s16.example.test");
        let rep16 = svc.handle(c16, w::request(30, w::RESOLVE), len16, Some(&mut engine), sex_pdx::get_ticks());
        assert_eq!(w::decode_reply(rep16), Some((30, w::BUSY, 0)));

        // Same-name dedup (case-insensitive) joins existing SecureResolve waiter list!
        let c17 = caller_id(17);
        let len17 = write_host(c17, b"S0.EXAMPLE.TEST");
        let rep17 = svc.handle(c17, w::request(31, w::RESOLVE), len17, Some(&mut engine), sex_pdx::get_ticks());
        assert_eq!(w::decode_reply(rep17), Some((31, w::WAIT, 0)));
        assert_eq!(svc.secure_resolves.len(), MAX_RESOLVE_SLOTS);
        assert_eq!(svc.secure_resolves[0].waiters, alloc::vec![c0, c17]);
    }

    #[test]
    fn quarantine_and_retire_cleanup_slots_sockets_and_resolves() {
        let (mut svc, mut engine, _now) = new_engine_with_lease();
        let prog_pd = sex_pdx::app_catalog::INCARNATIONS
            .iter()
            .find(|i| i.app == sex_pdx::app_catalog::App::Program)
            .unwrap()
            .target;
        let who = Identity { pd: prog_pd, task: 77 };
        svc.bind(prog_pd, 77);

        // Open TCP flow, UDP socket, and a plain resolve for `who`.
        let r_conn = svc.handle(
            who,
            w::request_on(1, w::CONNECT, 0),
            w::address_port([93, 184, 216, 34], 80),
            Some(&mut engine),
            sex_pdx::get_ticks(),
        );
        assert_eq!(w::decode_reply(r_conn), Some((1, w::OK, 0)));
        let r_udp = svc.handle(who, w::request_on(2, w::UDP_BIND, 1), 0, Some(&mut engine), sex_pdx::get_ticks());
        assert_eq!(w::decode_reply(r_udp).map(|(s, st, _)| (s, st)), Some((2, w::OK)));
        let len = write_host(who, b"retire.example.test");
        let r_res = svc.handle(who, w::request(3, w::RESOLVE), len, Some(&mut engine), sex_pdx::get_ticks());
        assert_eq!(w::decode_reply(r_res), Some((3, w::WAIT, 0)));
        assert_eq!(svc.plain_resolves.len(), 1);

        // Retire `who`: releases flow, UDP socket, and plain_resolve slot.
        svc.retire(who, Some(&mut engine));
        assert!(svc.slots.iter().all(|s| s.owner.is_none()));
        assert!(svc.sockets.iter().all(|s| s.is_none()));
        assert!(svc.plain_resolves.is_empty());

        // Re-bind under new task, open flow + UDP + secure resolve, then quarantine `prog_pd`.
        let who2 = Identity { pd: prog_pd, task: 88 };
        svc.bind(prog_pd, 88);
        assert_eq!(
            w::decode_reply(svc.handle(
                who2,
                w::request_on(4, w::CONNECT, 0),
                w::address_port([93, 184, 216, 34], 443),
                Some(&mut engine),
                sex_pdx::get_ticks(),
            )),
            Some((4, w::OK, 0))
        );
        assert_eq!(
            w::decode_reply(svc.handle(
                who2,
                w::request(5, w::DNS_MODE),
                w::DNS_MODE_DOH_QUAD9 as u64,
                Some(&mut engine),
                sex_pdx::get_ticks(),
            )),
            Some((5, w::OK, w::DNS_MODE_DOH_QUAD9))
        );
        let len2 = write_host(who2, b"quarantine.example.test");
        assert_eq!(
            w::decode_reply(svc.handle(who2, w::request(6, w::RESOLVE), len2, Some(&mut engine), sex_pdx::get_ticks())),
            Some((6, w::WAIT, 0))
        );
        assert_eq!(svc.secure_resolves.len(), 1);

        svc.quarantine(prog_pd, Some(&mut engine));
        assert!(svc.slots.iter().all(|s| s.owner.is_none()));
        assert!(svc.secure_resolves.is_empty());
        // Bound task cleared -> further calls from `who2` are DENIED.
        assert_eq!(
            w::decode_reply(svc.handle(who2, w::request(7, w::UP), 0, Some(&mut engine), sex_pdx::get_ticks())),
            Some((7, w::DENIED, 0))
        );
    }

    #[test]
    fn dns_cache_ttl_and_negative_cache_hits() {
        let (mut svc, mut engine, mut now) = new_engine_with_lease();
        let c0 = caller_id(0);

        // Positive cache entry with 5s TTL.
        let ans = Answers { v4: Some([203, 0, 113, 42]), v6: None };
        engine.open_cache_store(b"cached.example.test", false, ans, 5).unwrap();
        svc.dns_cache.insert(
            b"cached.example.test",
            false,
            dns_cache::CachedAnswers { v4: ans.v4, v6: None },
            5,
            now,
        );

        let len = write_host(c0, b"CACHED.EXAMPLE.TEST.");
        let rep = svc.handle(c0, w::request(1, w::RESOLVE), len, Some(&mut engine), sex_pdx::get_ticks());
        assert_eq!(w::decode_reply(rep), Some((1, w::OK, 0)));
        assert_eq!(&provider_region_mut(c0)[..4], &[203, 0, 113, 42]);

        // Negative cache entry returns NO_NAME immediately without launching a wire query.
        engine
            .open_cache_store(
                b"neg.example.test",
                false,
                Answers { v4: None, v6: None },
                sex_net::CACHE_NEGATIVE_TTL,
            )
            .unwrap();
        svc.dns_cache.insert(
            b"neg.example.test",
            false,
            dns_cache::CachedAnswers::NEGATIVE,
            dns_cache::DEFAULT_NEGATIVE_TTL_SECS,
            now,
        );
        let nlen = write_host(c0, b"neg.example.test");
        let nrep = svc.handle(c0, w::request(2, w::RESOLVE), nlen, Some(&mut engine), sex_pdx::get_ticks());
        assert_eq!(w::decode_reply(nrep), Some((2, w::NO_NAME, 0)));
        assert!(svc.plain_resolves.is_empty());

        // DNS_STATS reflects cache hits.
        let srep = svc.handle(c0, w::request(3, w::DNS_STATS), 0, Some(&mut engine), sex_pdx::get_ticks());
        assert_eq!(w::decode_reply(srep).map(|(s, st, _)| (s, st)), Some((3, w::OK)));
        let hits = u64::from_le_bytes(provider_region_mut(c0)[0..8].try_into().unwrap());
        assert!(hits >= 2);

        // Advance past 5s positive TTL -> L1 cache misses and engine cache expires.
        now += 5_001;
        sex_pdx::set_ticks(now);
        engine.advance(now);
        let mlen = write_host(c0, b"cached.example.test");
        let mrep = svc.handle(c0, w::request(4, w::RESOLVE), mlen, Some(&mut engine), sex_pdx::get_ticks());
        assert_eq!(w::decode_reply(mrep), Some((4, w::WAIT, 0)));
        assert_eq!(svc.plain_resolves.len(), 1);
    }

    #[test]
    fn upstream_selection_failover_circuit_breaker_and_doh_doq_wire() {
        let (mut svc, mut engine, mut now) = new_engine_with_lease();
        let c0 = caller_id(0);
        let c1 = caller_id(1);

        // Configure DoH Cloudflare (primary idx 0 -> 1.1.1.1:443).
        let rep = svc.handle(
            c0,
            w::request(1, w::DNS_MODE),
            w::DNS_MODE_DOH_CLOUDFLARE as u64,
            Some(&mut engine),
            sex_pdx::get_ticks(),
        );
        assert_eq!(w::decode_reply(rep), Some((1, w::OK, w::DNS_MODE_DOH_CLOUDFLARE)));

        let len = write_host(c0, b"failover.example.test");
        assert_eq!(
            w::decode_reply(svc.handle(c0, w::request(2, w::RESOLVE), len, Some(&mut engine), sex_pdx::get_ticks())),
            Some((2, w::WAIT, 0))
        );
        assert_eq!(svc.secure_resolves.len(), 1);
        let sr = &svc.secure_resolves[0];
        assert_eq!(sr.upstream_idx, Some(0));
        assert_eq!(sr.server_host, "cloudflare-dns.com");
        assert_eq!(
            engine.open_peer(sr.flow),
            Some((Address::V4([1, 1, 1, 1]), 443))
        );
        // Outbound DoH POST frame decodes cleanly with msg_id == 0 per RFC 8484.
        let dec_req = doh_doq::wire::decode_doh_request(&sr.req).unwrap();
        assert_eq!(dec_req.method, doh_doq::wire::DohMethod::Post);
        assert_eq!(dec_req.host, "cloudflare-dns.com");
        assert_eq!(&dec_req.dns_wire[..2], &[0, 0]);

        // Force failure on primary upstream 0 (close TCP flow while Connecting) ->
        // pump_secure_resolve records failure and rotates sr directly to Quad9 DoH (9.9.9.9:443)!
        let failed_flow = sr.flow;
        engine.open_close(failed_flow);
        now += 10;
        sex_pdx::set_ticks(now);
        svc.pump(&mut engine, now);

        assert_eq!(svc.secure_resolves.len(), 1);
        let sr = &svc.secure_resolves[0];
        assert_eq!(sr.attempts, 1);
        assert_eq!(sr.upstream_idx, Some(3));
        assert_eq!(sr.server_host, "dns.quad9.net");
        assert_eq!(
            engine.open_peer(sr.flow),
            Some((Address::V4([9, 9, 9, 9]), 443))
        );
        assert_eq!(
            svc.upstream.as_ref().unwrap().servers()[0].health,
            doh_doq::UpstreamHealth::Degraded
        );

        // Next lookup selects healthy Quad9 (idx 3) directly instead of degraded Cloudflare (idx 0)!
        let len2 = write_host(c1, b"second.example.test");
        assert_eq!(
            w::decode_reply(svc.handle(c1, w::request(3, w::RESOLVE), len2, Some(&mut engine), sex_pdx::get_ticks())),
            Some((3, w::WAIT, 0))
        );
        assert_eq!(svc.secure_resolves[1].upstream_idx, Some(3));

        // Feed chunked DoH response with Cache-Control: max-age=45 into SecureExchange -> succeeds and caps TTL!
        let dec_req2 = doh_doq::wire::decode_doh_request(&svc.secure_resolves[0].req).unwrap();
        let dns_ans = make_dns_a_reply(&dec_req2.dns_wire, [93, 184, 216, 34], 300);
        let split = dns_ans.len() / 2;
        let mut chunked_http = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/dns-message\r\nCache-Control: max-age=45\r\nTransfer-Encoding: chunked\r\n\r\n{:x}\r\n",
            split
        )
        .into_bytes();
        chunked_http.extend_from_slice(&dns_ans[..split]);
        chunked_http.extend_from_slice(format!("\r\n{:x}\r\n", dns_ans.len() - split).as_bytes());
        chunked_http.extend_from_slice(&dns_ans[split..]);
        chunked_http.extend_from_slice(b"\r\n0\r\n\r\n");

        let (answers, ttl) = svc.secure_resolves[0].exchange.receive(&chunked_http).unwrap().unwrap();
        assert_eq!(answers, Answers { v4: Some([93, 184, 216, 34]), v6: None });
        assert_eq!(ttl, 45);

        // Verify DoHGet + DoQ framing + NXDOMAIN negative distinction in SecureExchange.
        let (mut get_ex, get_req) = SecureExchange::start(
            doh_doq::UpstreamProtocol::DoHGet,
            "dns.google",
            "/dns-query",
            b"get.example.test",
            false,
            0x21,
        )
        .unwrap();
        let dec_get = doh_doq::wire::decode_doh_request(&get_req).unwrap();
        assert_eq!(dec_get.method, doh_doq::wire::DohMethod::Get);
        let nx = make_dns_nxdomain(&dec_get.dns_wire);
        let nx_http = doh_doq::wire::encode_doh_response(200, &nx, Some(30)).unwrap();
        assert_eq!(get_ex.receive(&nx_http), Err(SecureExchangeError::NoAddress));

        let (mut doq_ex, doq_req) = SecureExchange::start(
            doh_doq::UpstreamProtocol::DoQ,
            "dns.adguard-dns.com",
            "",
            b"doq.example.test",
            false,
            0x33,
        )
        .unwrap();
        let (doq_q, _) = doh_doq::wire::decode_doq_message(&doq_req).unwrap();
        assert_eq!(&doq_q[..2], &[0, 0]);
        let doq_a = make_dns_a_reply(&doq_q, [198, 51, 100, 77], 120);
        let doq_wire = doh_doq::wire::encode_doq_message(&doq_a).unwrap();
        assert_eq!(
            doq_ex.receive(&doq_wire),
            Ok(Some((Answers { v4: Some([198, 51, 100, 77]), v6: None }, 120)))
        );

        // Trip circuit breaker on upstream 0 (2 more failures -> CircuitOpen) and verify backoff recovery.
        let st = svc.upstream.as_mut().unwrap();
        st.record_failure(0, now);
        st.record_failure(0, now + 10);
        assert_eq!(st.servers()[0].health, doh_doq::UpstreamHealth::CircuitOpen);
        assert!(!st.failover_order(now + 100).contains(&0));
        let until = st.servers()[0].backoff_until_ms;
        assert!(st.failover_order(until).contains(&0));
        st.record_success(0, 5_000);
        assert_eq!(st.select_upstream(until + 1), Some(0));
    }

    #[test]
    fn mdns_discovery_cache_ttl_and_local_resolve() {
        let (mut svc, mut engine, mut now) = new_engine_with_lease();
        sex_pdx::set_ticks(now);
        let c1 = Identity { pd: 12, task: 1 };

        // Ingest an IPP printer advertisement via mDNS cache and resolve its `.local` name.
        let pkt_bytes = dnssd::advertise_service(
            0x4e64,
            dnssd::IPP,
            "Hallway Printer",
            "hallway.local",
            631,
            5,
            Some([192, 168, 1, 55]),
            None,
            &[("rp", "ipp/print"), ("pdl", "application/pdf,image/pwg-raster"), ("Color", "T"), ("Duplex", "T")],
        );
        let pkt = dnssd::Packet::parse(&pkt_bytes).unwrap();
        svc.mdns_cache.ingest_packet(&pkt, now);
        assert_eq!(svc.mdns_cache.printers(now).len(), 1);

        let r1 = w::provider_slot(0);
        let write_host = |slot: u64, host: &[u8]| -> u64 {
            let v = sex_pdx::memory_region_view(slot, 0, w::REGION_BYTES as u64, QUERY_VIEW | READ | WRITE).unwrap();
            let buf = unsafe { core::slice::from_raw_parts_mut(v.virtual_address as *mut u8, w::REGION_BYTES) };
            buf[..host.len()].copy_from_slice(host);
            host.len() as u64
        };
        let len = write_host(r1, b"hallway.local");
        assert_eq!(w::decode_reply(svc.handle(c1, w::request(1, w::RESOLVE), len, Some(&mut engine), sex_pdx::get_ticks())), Some((1, w::OK, 0)));
        let v = sex_pdx::memory_region_view(r1, 0, w::REGION_BYTES as u64, QUERY_VIEW | READ | WRITE).unwrap();
        let buf = unsafe { core::slice::from_raw_parts(v.virtual_address as *const u8, w::REGION_BYTES) };
        assert_eq!(&buf[..4], &[192, 168, 1, 55]);

        // After 5s TTL expires, cached entry and `.local` resolution expire cleanly.
        now += 5_000;
        sex_pdx::set_ticks(now);
        assert_eq!(svc.mdns_cache.printers(now).len(), 0);
        let len2 = write_host(r1, b"hallway.local");
        // Starts an async multicast mDNS lookup (WAIT) since cache expired.
        assert_eq!(w::decode_reply(svc.handle(c1, w::request(2, w::RESOLVE), len2, Some(&mut engine), sex_pdx::get_ticks())), Some((2, w::WAIT, 0)));
        assert_eq!(svc.mdns_resolves.len(), 1);
        svc.retire(c1, Some(&mut engine));
        assert_eq!(svc.mdns_resolves.len(), 0);

        // Unauthorized callers (unknown PD or unbound program row) are denied before `.local` resolution.
        let unknown = Identity { pd: 9999, task: 1 };
        assert_eq!(w::decode_reply(svc.handle(unknown, w::request(3, w::RESOLVE), len2, Some(&mut engine), sex_pdx::get_ticks())), Some((3, w::DENIED, 0)));
        let prog_target = sex_pdx::app_catalog::INCARNATIONS
            .iter()
            .find(|i| i.app == sex_pdx::app_catalog::App::Program)
            .unwrap()
            .target;
        let unbound = Identity { pd: prog_target, task: 1 };
        assert_eq!(w::decode_reply(svc.handle(unbound, w::request(4, w::RESOLVE), len2, Some(&mut engine), sex_pdx::get_ticks())), Some((4, w::DENIED, 0)));

        // Public/cloud IP mDNS advertisements are rejected by sexnet's cache and never resolved.
        let cloud_pkt = dnssd::Packet::parse(&dnssd::advertise_service(
            0x4e65,
            dnssd::IPP,
            "Cloud Spoof",
            "cloud.local",
            631,
            120,
            Some([8, 8, 8, 8]),
            None,
            &[("rp", "ipp/print")],
        )).unwrap();
        svc.mdns_cache.ingest_packet(&cloud_pkt, now);
        assert_eq!(svc.mdns_cache.printers(now).len(), 0);
        assert!(svc.mdns_cache.resolve_local_host("cloud.local", now).is_none());
    }
}
