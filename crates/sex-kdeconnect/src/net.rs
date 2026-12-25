// SPDX-License-Identifier: GPL-3.0-only
//! The device runtime over std::net: it announces itself by UDP, takes links on its
//! TCP port, opens links to devices it hears, runs the pairing, and moves files on
//! payload connections. Events come out of a channel; the person's actions are
//! [`Daemon`]'s methods. Hookup runs it in the guest; the host tests run the same code
//! against a Python peer.
//!
//! Links are plain TCP for now (see the crate's note on encryption): every
//! [`Event::Linked`] says `encrypted: false`. Because peer identity is unverified on
//! plaintext links, a plaintext peer never auto-inherits persisted `trusted.txt`
//! pairing state and never evicts or shuts down an active link for the same device id.
use crate::plugins::{self, Action, Media, Notification, Share};
use crate::{
    discovered, pair_packet, safe_file_name, Discovery, Framer, Identity, Packet, PairOutcome,
    Pairing, Trusted, PAIR, PING,
};
use std::collections::hash_map::Entry;
use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::{ErrorKind, Read, Write};
use std::net::{IpAddr, Ipv4Addr, Shutdown, SocketAddr, TcpListener, TcpStream, UdpSocket};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{sync_channel, Receiver, SyncSender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Standard KDE Connect TCP discovery port range (1714..=1764, default 1716).
const UDP_DISCOVERY_MIN_PORT: u16 = 1714;
const UDP_DISCOVERY_MAX_PORT: u16 = 1764;
/// Minimum non-privileged port permitted for paired payload transfers.
const MIN_PAYLOAD_PORT: u16 = 1024;
/// Maximum UDP identity datagram bytes parsed before dropping.
const MAX_UDP_IDENTITY_BYTES: usize = 16 * 1024;
/// Fixed chunk size used to stream payload files in bounded memory.
const STREAM_CHUNK_BYTES: usize = 32 * 1024;
/// Bounded event queue depth so network floods cannot exhaust memory.
const EVENT_CHANNEL_CAPACITY: usize = 1024;
/// Maximum numeric suffix tried for duplicate received filenames (`name (2)` .. `name (999)`).
const MAX_UNIQUE_NAME_SUFFIX: u32 = 999;
/// Consecutive malformed lines allowed on a link before closing it.
const MAX_MALFORMED_PACKETS: u32 = 8;
/// Maximum unexpected-IP accepts tolerated before aborting an offered file transfer.
const MAX_WRONG_PEER_ACCEPTS: usize = 32;
/// Maximum bytes drained from peer while waiting for payload close after `send_file`.
const MAX_SEND_DRAIN_BYTES: usize = 4096;
/// Bounded cooldown tracking capacity in `UdpDialGuard`.
const UDP_GUARD_MAX_ENTRIES: usize = 128;
const UDP_PER_IP_BURST: usize = 3;
const UDP_GLOBAL_BURST: usize = 16;

// Hard safety ceilings so `Limits` can tune or tighten bounds, never disable them.
const MAX_LINKS_CEILING: usize = 64;
const MAX_DIALS_CEILING: usize = 16;
const MAX_TRANSFERS_CEILING: usize = 16;
const MAX_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(30);
const MAX_IO_TIMEOUT: Duration = Duration::from_secs(30);
const MAX_UNPAIRED_IDLE_TIMEOUT: Duration = Duration::from_secs(120);
const MAX_PAIRED_IDLE_TIMEOUT: Duration = Duration::from_secs(600);
const MAX_TRANSFER_TIMEOUT: Duration = Duration::from_secs(600);
const MAX_SHARE_BYTES_CEILING: u64 = 1024 * 1024 * 1024;

pub struct Config {
    pub device_id: String,
    pub name: String,
    /// Where identity datagrams and links are taken (1716 normally).
    pub port: u16,
    /// Where to send identity datagrams besides the broadcast address.
    pub announce: Vec<SocketAddr>,
    /// Also announce to 255.255.255.255.
    pub broadcast: bool,
    /// The folder: `trusted.txt` and `received/` live here.
    pub folder: PathBuf,
    /// The first port tried when offering a file.
    pub payload_port: u16,
}

/// Concurrency, timeout, and payload bounds enforced by [`Daemon`].
/// Values passed to [`Daemon::start_with_limits`] are clamped within hard safety ceilings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Limits {
    pub max_links: usize,
    pub max_outgoing_dials: usize,
    pub max_transfers: usize,
    pub handshake_timeout: Duration,
    pub io_timeout: Duration,
    pub unpaired_idle_timeout: Duration,
    pub paired_idle_timeout: Duration,
    pub transfer_timeout: Duration,
    pub udp_dial_cooldown: Duration,
    pub max_share_bytes: u64,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            max_links: 32,
            max_outgoing_dials: 8,
            max_transfers: 8,
            handshake_timeout: Duration::from_secs(10),
            io_timeout: Duration::from_secs(10),
            unpaired_idle_timeout: Duration::from_secs(60),
            paired_idle_timeout: Duration::from_secs(300),
            transfer_timeout: Duration::from_secs(120),
            udp_dial_cooldown: Duration::from_secs(10),
            max_share_bytes: 512 * 1024 * 1024,
        }
    }
}

impl Limits {
    fn sanitized(self) -> Self {
        let min_dur = Duration::from_millis(50);
        let handshake_timeout = self.handshake_timeout.clamp(min_dur, MAX_HANDSHAKE_TIMEOUT);
        let io_timeout = self.io_timeout.clamp(min_dur, MAX_IO_TIMEOUT);
        let unpaired_idle_timeout = self
            .unpaired_idle_timeout
            .clamp(min_dur, MAX_UNPAIRED_IDLE_TIMEOUT);
        let paired_idle_timeout = self
            .paired_idle_timeout
            .clamp(unpaired_idle_timeout, MAX_PAIRED_IDLE_TIMEOUT);
        Self {
            max_links: self.max_links.clamp(1, MAX_LINKS_CEILING),
            max_outgoing_dials: self.max_outgoing_dials.clamp(1, MAX_DIALS_CEILING),
            max_transfers: self.max_transfers.clamp(1, MAX_TRANSFERS_CEILING),
            handshake_timeout,
            io_timeout,
            unpaired_idle_timeout,
            paired_idle_timeout,
            transfer_timeout: self.transfer_timeout.clamp(min_dur, MAX_TRANSFER_TIMEOUT),
            udp_dial_cooldown: self
                .udp_dial_cooldown
                .clamp(min_dur, Duration::from_secs(300)),
            max_share_bytes: self.max_share_bytes.min(MAX_SHARE_BYTES_CEILING),
        }
    }
}

#[derive(Debug, Clone)]
pub enum Event {
    Listening { port: u16 },
    Announced { to: SocketAddr, ok: bool },
    Linked { device: Identity, addr: SocketAddr, incoming: bool, encrypted: bool, paired: bool },
    Unlinked { device_id: String },
    PairAsked { device_id: String, name: String },
    Paired { device_id: String, name: String },
    Unpaired { device_id: String, reason: &'static str },
    Notification { device_id: String, notification: Notification },
    Clipboard { device_id: String, text: String },
    Media { device_id: String, media: Media },
    Ping { device_id: String },
    SharedText { device_id: String, text: String },
    /// A file arrived and is in the folder at `path`.
    Received { device_id: String, name: String, path: PathBuf, bytes: u64 },
    ReceiveFailed { device_id: String, name: String, reason: String },
    /// A file offered was fetched by the peer.
    Sent { device_id: String, name: String, bytes: u64 },
    SendFailed { device_id: String, name: String, reason: String },
    /// A packet from a device that is not paired, left unanswered.
    Ignored { device_id: String, kind: String },
    Problem(String),
}

/// Cryptographic authentication level of a link.
///
/// Plain TCP links carry only a self-asserted `device_id`: they must never inherit
/// saved `trusted.txt` pairing state and must never evict or shut down an active link.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PeerAuth {
    PlaintextUnverified,
}

impl PeerAuth {
    fn is_encrypted(self) -> bool {
        match self {
            PeerAuth::PlaintextUnverified => false,
        }
    }

    fn may_inherit_trust(self, saved_trusted: bool) -> bool {
        match self {
            PeerAuth::PlaintextUnverified => {
                let _ = saved_trusted;
                false
            }
        }
    }

    fn may_replace_active_link(self) -> bool {
        match self {
            PeerAuth::PlaintextUnverified => false,
        }
    }
}

/// Lock-free bounded concurrency limiter backed by an `AtomicUsize`.
struct Limiter {
    active: AtomicUsize,
    max: usize,
}

/// RAII concurrency permit that releases its slot on drop.
struct Permit {
    limiter: Arc<Limiter>,
}

impl Limiter {
    fn new(max: usize) -> Arc<Self> {
        Arc::new(Self { active: AtomicUsize::new(0), max })
    }

    fn try_acquire(self: &Arc<Self>) -> Option<Permit> {
        let mut cur = self.active.load(Ordering::Relaxed);
        loop {
            if cur >= self.max {
                return None;
            }
            match self.active.compare_exchange_weak(
                cur,
                cur + 1,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => return Some(Permit { limiter: Arc::clone(self) }),
                Err(next) => cur = next,
            }
        }
    }
}

impl Drop for Permit {
    fn drop(&mut self) {
        self.limiter.active.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Bounded per-target, per-device, per-IP, and global rate/cooldown guard for
/// UDP-triggered outbound dials. Owned exclusively by the `listen_udp` thread.
struct UdpDialGuard {
    cooldown: Duration,
    target_last: HashMap<(IpAddr, u16), Instant>,
    device_last: HashMap<String, Instant>,
    ip_window: HashMap<IpAddr, Vec<Instant>>,
    global_window: Vec<Instant>,
}

impl UdpDialGuard {
    fn new(cooldown: Duration) -> Self {
        Self {
            cooldown,
            target_last: HashMap::new(),
            device_last: HashMap::new(),
            ip_window: HashMap::new(),
            global_window: Vec::new(),
        }
    }

    fn prune(&mut self, now: Instant) {
        let cd = self.cooldown;
        self.target_last.retain(|_, t| now.saturating_duration_since(*t) < cd);
        self.device_last.retain(|_, t| now.saturating_duration_since(*t) < cd);
        self.ip_window.retain(|_, times| {
            times.retain(|t| now.saturating_duration_since(*t) < cd);
            !times.is_empty()
        });
        self.global_window.retain(|t| now.saturating_duration_since(*t) < cd);
    }

    fn can_allow(&mut self, ip: IpAddr, port: u16, device_id: &str, now: Instant) -> bool {
        self.prune(now);
        if self.global_window.len() >= UDP_GLOBAL_BURST {
            return false;
        }
        if self.target_last.contains_key(&(ip, port)) || self.device_last.contains_key(device_id) {
            return false;
        }
        if self.ip_window.get(&ip).is_some_and(|v| v.len() >= UDP_PER_IP_BURST) {
            return false;
        }
        if self.target_last.len() >= UDP_GUARD_MAX_ENTRIES
            || self.device_last.len() >= UDP_GUARD_MAX_ENTRIES
            || (!self.ip_window.contains_key(&ip) && self.ip_window.len() >= UDP_GUARD_MAX_ENTRIES)
        {
            return false;
        }
        true
    }

    fn record(&mut self, ip: IpAddr, port: u16, device_id: &str, now: Instant) {
        self.target_last.insert((ip, port), now);
        self.device_last.insert(device_id.to_string(), now);
        self.ip_window.entry(ip).or_default().push(now);
        self.global_window.push(now);
    }
}

fn canonical_ip(ip: IpAddr) -> IpAddr {
    match ip {
        IpAddr::V6(v6) => match v6.to_ipv4_mapped() {
            Some(v4) => IpAddr::V4(v4),
            None => IpAddr::V6(v6),
        },
        IpAddr::V4(v4) => IpAddr::V4(v4),
    }
}

/// Only RFC 1918 private IPv4 and RFC 4193 ULA IPv6 peers are eligible for
/// unauthenticated UDP-triggered outbound TCP dials (blocks loopback, link-local,
/// cloud metadata, multicast, broadcast, unspecified, and public internet SSRF).
fn is_lan_peer_ip(ip: IpAddr) -> bool {
    match canonical_ip(ip) {
        IpAddr::V4(v4) => v4.is_private(),
        IpAddr::V6(v6) => (v6.segments()[0] & 0xfe00) == 0xfc00,
    }
}

/// Validates a `tcpPort` advertised in an unauthenticated UDP identity datagram.
fn is_valid_udp_tcp_port(port: u16) -> bool {
    (UDP_DISCOVERY_MIN_PORT..=UDP_DISCOVERY_MAX_PORT).contains(&port)
}

/// Validates a payload transfer port advertised by a paired peer.
fn is_valid_payload_port(peer_ip: IpAddr, port: u16, own_port: u16) -> bool {
    if port < MIN_PAYLOAD_PORT {
        return false;
    }
    if canonical_ip(peer_ip).is_loopback() && port == own_port {
        return false;
    }
    true
}

fn spawn_named(name: &str, f: impl FnOnce() + Send + 'static) -> std::io::Result<()> {
    std::thread::Builder::new()
        .name(name.to_string())
        .spawn(f)
        .map(|_| ())
}

struct Link {
    identity: Identity,
    peer_ip: IpAddr,
    writer: Arc<Mutex<TcpStream>>,
    pairing: Pairing,
    serial: u64,
}

struct Shared {
    own: Identity,
    config: Config,
    limits: Limits,
    links: Mutex<HashMap<String, Link>>,
    trusted: Mutex<Trusted>,
    events: Mutex<SyncSender<Event>>,
    started: Instant,
    serial: AtomicU64,
    link_limiter: Arc<Limiter>,
    dial_limiter: Arc<Limiter>,
    transfer_limiter: Arc<Limiter>,
}

/// The running device. Cloning it shares the same one.
#[derive(Clone)]
pub struct Daemon {
    shared: Arc<Shared>,
}

fn packet_id() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

impl Shared {
    fn emit(&self, e: Event) {
        let _ = self
            .events
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .try_send(e);
    }

    fn now(&self) -> u64 {
        self.started.elapsed().as_millis() as u64
    }

    fn trusted_path(&self) -> PathBuf {
        self.config.folder.join("trusted.txt")
    }

    fn save_trusted(&self, t: &Trusted) {
        if let Err(e) = std::fs::write(self.trusted_path(), t.serialize()) {
            self.emit(Event::Problem(format!("could not keep trusted.txt: {e}")));
        }
    }

    fn send(&self, device_id: &str, p: &Packet) -> Result<(), String> {
        let writer = {
            let links = self.links.lock().unwrap_or_else(|e| e.into_inner());
            links.get(device_id).map(|l| l.writer.clone())
        };
        let Some(w) = writer else { return Err("not linked".into()) };
        let mut w = w.lock().unwrap_or_else(|e| e.into_inner());
        w.write_all(p.to_line().as_bytes()).map_err(|e| e.to_string())
    }

    /// Carries out pairing outcomes for a device.
    fn outcomes(&self, device_id: &str, name: &str, out: Vec<PairOutcome>) {
        for o in out {
            match o {
                PairOutcome::Send(b) => {
                    if let Err(e) = self.send(device_id, &pair_packet(b, packet_id())) {
                        self.emit(Event::Problem(format!("pair answer not sent: {e}")));
                    }
                }
                PairOutcome::Ask => self.emit(Event::PairAsked {
                    device_id: device_id.into(),
                    name: name.into(),
                }),
                PairOutcome::NowPaired => {
                    let mut t = self.trusted.lock().unwrap_or_else(|e| e.into_inner());
                    t.add(device_id, name);
                    self.save_trusted(&t);
                    drop(t);
                    self.emit(Event::Paired {
                        device_id: device_id.into(),
                        name: name.into(),
                    });
                }
                PairOutcome::NowUnpaired(reason) => {
                    let mut t = self.trusted.lock().unwrap_or_else(|e| e.into_inner());
                    if t.contains(device_id) {
                        t.remove(device_id);
                        self.save_trusted(&t);
                    }
                    drop(t);
                    self.emit(Event::Unpaired {
                        device_id: device_id.into(),
                        reason,
                    });
                }
            }
        }
    }

    fn with_pairing(&self, device_id: &str, f: impl FnOnce(&mut Pairing, u64) -> Vec<PairOutcome>) {
        let now = self.now();
        let (name, out) = {
            let mut links = self.links.lock().unwrap_or_else(|e| e.into_inner());
            let Some(l) = links.get_mut(device_id) else { return };
            (l.identity.device_name.clone(), f(&mut l.pairing, now))
        };
        self.outcomes(device_id, &name, out);
    }

    fn paired(&self, device_id: &str) -> bool {
        self.links
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(device_id)
            .is_some_and(|l| l.pairing.paired())
    }

    fn paired_peer_ip(&self, device_id: &str) -> Option<IpAddr> {
        self.links
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(device_id)
            .filter(|l| l.pairing.paired())
            .map(|l| l.peer_ip)
    }
}

impl Daemon {
    /// Starts the device: its UDP and TCP listeners, and one announcement.
    pub fn start(config: Config) -> std::io::Result<(Daemon, Receiver<Event>)> {
        Self::start_with_limits(config, Limits::default())
    }

    /// Starts the device with custom security [`Limits`] (clamped to hard ceilings).
    pub fn start_with_limits(
        config: Config,
        limits: Limits,
    ) -> std::io::Result<(Daemon, Receiver<Event>)> {
        let limits = limits.sanitized();
        let (tx, rx) = sync_channel(EVENT_CHANNEL_CAPACITY);
        let _ = std::fs::create_dir_all(config.folder.join("received"));
        let trusted = Trusted::parse(
            &std::fs::read_to_string(config.folder.join("trusted.txt")).unwrap_or_default(),
        );
        let own = Identity::hookup(&config.device_id, &config.name, Some(config.port));
        let listener = TcpListener::bind((Ipv4Addr::UNSPECIFIED, config.port))?;
        let udp = UdpSocket::bind((Ipv4Addr::UNSPECIFIED, config.port))?;
        let shared = Arc::new(Shared {
            own,
            config,
            limits,
            links: Mutex::new(HashMap::new()),
            trusted: Mutex::new(trusted),
            events: Mutex::new(tx),
            started: Instant::now(),
            serial: AtomicU64::new(0),
            link_limiter: Limiter::new(limits.max_links),
            dial_limiter: Limiter::new(limits.max_outgoing_dials),
            transfer_limiter: Limiter::new(limits.max_transfers),
        });
        let d = Daemon { shared };
        d.shared.emit(Event::Listening { port: d.shared.config.port });

        let me = d.clone();
        spawn_named("kdeconnect-accept", move || {
            let mut last_limit_notice: Option<Instant> = None;
            loop {
                match listener.accept() {
                    Ok((s, addr)) => {
                        let Some(permit) = me.shared.link_limiter.try_acquire() else {
                            let _ = s.shutdown(Shutdown::Both);
                            let now = Instant::now();
                            if last_limit_notice
                                .is_none_or(|t| now.saturating_duration_since(t) >= Duration::from_secs(1))
                            {
                                last_limit_notice = Some(now);
                                me.shared.emit(Event::Problem(format!(
                                    "connection limit ({}) reached; rejected {addr}",
                                    me.shared.limits.max_links
                                )));
                            }
                            continue;
                        };
                        let me_link = me.clone();
                        if let Err(e) = spawn_named("kdeconnect-link", move || {
                            me_link.incoming(s, addr, permit);
                        }) {
                            me.shared.emit(Event::Problem(format!("spawn link thread: {e}")));
                        }
                    }
                    Err(e) => {
                        me.shared.emit(Event::Problem(format!("accept: {e}")));
                        std::thread::sleep(Duration::from_millis(500));
                    }
                }
            }
        })?;

        let me = d.clone();
        let udp2 = udp.try_clone()?;
        spawn_named("kdeconnect-udp", move || me.listen_udp(udp2))?;
        d.announce_on(&udp);
        Ok((d, rx))
    }

    pub fn identity(&self) -> &Identity {
        &self.shared.own
    }

    fn announce_on(&self, udp: &UdpSocket) {
        let _ = udp.set_write_timeout(Some(self.shared.limits.io_timeout));
        let line = self.shared.own.packet(packet_id()).to_line();
        let mut to = self.shared.config.announce.clone();
        if self.shared.config.broadcast {
            let _ = udp.set_broadcast(true);
            to.push(SocketAddr::new(
                IpAddr::V4(Ipv4Addr::BROADCAST),
                self.shared.config.port,
            ));
        }
        for addr in to {
            let ok = udp.send_to(line.as_bytes(), addr).is_ok();
            self.shared.emit(Event::Announced { to: addr, ok });
        }
    }

    /// Sends the identity datagram again.
    pub fn announce(&self) {
        match UdpSocket::bind((Ipv4Addr::UNSPECIFIED, 0)) {
            Ok(u) => self.announce_on(&u),
            Err(e) => self.shared.emit(Event::Problem(format!("announce: {e}"))),
        }
    }

    fn listen_udp(&self, udp: UdpSocket) {
        let mut buf = vec![0u8; MAX_UDP_IDENTITY_BYTES + 1];
        let mut dial_guard = UdpDialGuard::new(self.shared.limits.udp_dial_cooldown);
        loop {
            let (n, from) = match udp.recv_from(&mut buf) {
                Ok(x) => x,
                Err(_) => {
                    std::thread::sleep(Duration::from_millis(200));
                    continue;
                }
            };
            if n == 0 || n > MAX_UDP_IDENTITY_BYTES {
                continue;
            }
            let src_ip = canonical_ip(from.ip());
            if !is_lan_peer_ip(src_ip) {
                continue;
            }
            let Ok(p) = Packet::parse(&buf[..n]) else { continue };
            let Ok(peer) = Identity::from_packet(&p) else { continue };
            // Reject explicitly malformed/out-of-range tcpPort rather than falling back to PORT.
            if p.body.contains_key("tcpPort") && peer.tcp_port.is_none() {
                continue;
            }
            let linked = self
                .shared
                .links
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .contains_key(&peer.device_id);
            let Discovery::Connect(port) = discovered(&self.shared.own.device_id, &peer, linked) else {
                continue;
            };
            if !is_valid_udp_tcp_port(port) {
                continue;
            }
            let now = Instant::now();
            if !dial_guard.can_allow(src_ip, port, &peer.device_id, now) {
                continue;
            }
            let Some(dial_permit) = self.shared.dial_limiter.try_acquire() else {
                continue;
            };
            dial_guard.record(src_ip, port, &peer.device_id, now);
            let me = self.clone();
            let addr = SocketAddr::new(src_ip, port);
            let expected_id = peer.device_id;
            if let Err(e) = spawn_named("kdeconnect-dial", move || {
                me.outgoing(addr, expected_id, dial_permit);
            }) {
                self.shared.emit(Event::Problem(format!("spawn dial thread: {e}")));
            }
        }
    }

    /// A link we open to a device we heard: we speak first.
    fn outgoing(&self, addr: SocketAddr, expected_id: String, dial_permit: Permit) {
        if self.shared.link_limiter.active.load(Ordering::Acquire) >= self.shared.limits.max_links {
            return;
        }
        let mut s = match TcpStream::connect_timeout(&addr, self.shared.limits.handshake_timeout) {
            Ok(s) => s,
            Err(e) => {
                self.shared.emit(Event::Problem(format!("link to {addr}: {e}")));
                return;
            }
        };
        if s.set_write_timeout(Some(self.shared.limits.io_timeout)).is_err() {
            let _ = s.shutdown(Shutdown::Both);
            return;
        }
        let Some(link_permit) = self.shared.link_limiter.try_acquire() else {
            let _ = s.shutdown(Shutdown::Both);
            return;
        };
        drop(dial_permit);
        if s.write_all(self.shared.own.packet(packet_id()).to_line().as_bytes())
            .is_err()
        {
            let _ = s.shutdown(Shutdown::Both);
            return;
        }
        // Their identity is the first thing they say back over the link.
        self.run_link(s, addr, false, Some(expected_id), link_permit);
    }

    /// A link a device opened to us after hearing our announcement.
    fn incoming(&self, s: TcpStream, addr: SocketAddr, permit: Permit) {
        self.run_link(s, addr, true, None, permit);
    }

    fn run_link(
        &self,
        mut s: TcpStream,
        addr: SocketAddr,
        incoming: bool,
        expected_id: Option<String>,
        _permit: Permit,
    ) {
        let limits = self.shared.limits;
        if s.set_write_timeout(Some(limits.io_timeout)).is_err() {
            let _ = s.shutdown(Shutdown::Both);
            return;
        }
        let mut framer = Framer::new();
        let mut buf = vec![0u8; 16384];
        let mut pending: Vec<Vec<u8>> = Vec::new();
        let handshake_deadline = Instant::now() + limits.handshake_timeout;

        // The first line names the device (bounded by total handshake deadline).
        let identity = loop {
            if !pending.is_empty() {
                let line = pending.remove(0);
                match Packet::parse(&line).ok().and_then(|p| Identity::from_packet(&p).ok()) {
                    Some(i) => break i,
                    None => {
                        let _ = s.shutdown(Shutdown::Both);
                        self.shared.emit(Event::Problem(format!(
                            "link from {addr} did not start with an identity"
                        )));
                        return;
                    }
                }
            }
            let Some(rem) = handshake_deadline.checked_duration_since(Instant::now()) else {
                let _ = s.shutdown(Shutdown::Both);
                return;
            };
            if s.set_read_timeout(Some(rem.min(limits.io_timeout))).is_err() {
                let _ = s.shutdown(Shutdown::Both);
                return;
            }
            match s.read(&mut buf) {
                Ok(0) => {
                    let _ = s.shutdown(Shutdown::Both);
                    return;
                }
                Ok(n) => match framer.push(&buf[..n]) {
                    Ok(lines) => pending.extend(lines),
                    Err(_) => {
                        let _ = s.shutdown(Shutdown::Both);
                        return;
                    }
                },
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(_) => {
                    let _ = s.shutdown(Shutdown::Both);
                    return;
                }
            }
        };

        if identity.device_id == self.shared.own.device_id {
            let _ = s.shutdown(Shutdown::Both);
            return;
        }
        if let Some(ref exp) = expected_id {
            if exp != &identity.device_id {
                let _ = s.shutdown(Shutdown::Both);
                self.shared.emit(Event::Problem(format!(
                    "outgoing link to {addr} answered with mismatched device id"
                )));
                return;
            }
        }

        let auth = PeerAuth::PlaintextUnverified;
        let id = identity.device_id.clone();

        // Reject duplicate unverified link BEFORE replying with our own identity.
        if !auth.may_replace_active_link()
            && self
                .shared
                .links
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .contains_key(&id)
        {
            let _ = s.shutdown(Shutdown::Both);
            self.shared.emit(Event::Problem(format!(
                "rejected unverified duplicate link for active device {id} from {addr}"
            )));
            return;
        }

        if incoming
            && s.write_all(self.shared.own.packet(packet_id()).to_line().as_bytes())
                .is_err()
        {
            let _ = s.shutdown(Shutdown::Both);
            return;
        }

        // Enforce explicit finite read timeout (never `set_read_timeout(None)`).
        let read_poll = limits
            .io_timeout
            .min(limits.unpaired_idle_timeout)
            .max(Duration::from_millis(50));
        if s.set_read_timeout(Some(read_poll)).is_err() {
            let _ = s.shutdown(Shutdown::Both);
            return;
        }

        let Ok(writer) = s.try_clone() else {
            let _ = s.shutdown(Shutdown::Both);
            return;
        };
        let saved_trusted = self
            .shared
            .trusted
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains(&id);
        let paired = auth.may_inherit_trust(saved_trusted);
        let serial = self.shared.serial.fetch_add(1, Ordering::Relaxed) + 1;
        let name = identity.device_name.clone();
        let peer_ip = canonical_ip(addr.ip());

        {
            let mut links = self.shared.links.lock().unwrap_or_else(|e| e.into_inner());
            match links.entry(id.clone()) {
                Entry::Occupied(_) if !auth.may_replace_active_link() => {
                    drop(links);
                    let _ = s.shutdown(Shutdown::Both);
                    self.shared.emit(Event::Problem(format!(
                        "rejected unverified duplicate link for active device {id} from {addr}"
                    )));
                    return;
                }
                Entry::Occupied(mut occ) => {
                    let old = occ.insert(Link {
                        identity: identity.clone(),
                        peer_ip,
                        writer: Arc::new(Mutex::new(writer)),
                        pairing: Pairing::new(paired),
                        serial,
                    });
                    let _ = old.writer.lock().map(|w| w.shutdown(Shutdown::Both));
                }
                Entry::Vacant(vac) => {
                    vac.insert(Link {
                        identity: identity.clone(),
                        peer_ip,
                        writer: Arc::new(Mutex::new(writer)),
                        pairing: Pairing::new(paired),
                        serial,
                    });
                }
            }
        }

        self.shared.emit(Event::Linked {
            device: identity,
            addr,
            incoming,
            encrypted: auth.is_encrypted(),
            paired,
        });

        let mut last_activity = Instant::now();
        let mut unpaired_since = Instant::now();
        let mut was_paired = paired;
        let mut malformed_count = 0u32;

        'link: loop {
            for line in std::mem::take(&mut pending) {
                match Packet::parse(&line) {
                    Ok(p) => {
                        malformed_count = 0;
                        if self.shared.paired(&id) {
                            last_activity = Instant::now();
                        }
                        self.packet(&id, &name, addr, p);
                    }
                    Err(_) => {
                        malformed_count += 1;
                        self.shared.emit(Event::Problem(format!(
                            "{name} sent a line that is not a packet"
                        )));
                        if malformed_count >= MAX_MALFORMED_PACKETS {
                            break 'link;
                        }
                    }
                }
            }

            let now_paired = self.shared.paired(&id);
            if now_paired != was_paired {
                was_paired = now_paired;
                if now_paired {
                    last_activity = Instant::now();
                } else {
                    unpaired_since = Instant::now();
                }
            }
            let timed_out = if now_paired {
                last_activity.elapsed() >= limits.paired_idle_timeout
            } else {
                unpaired_since.elapsed() >= limits.unpaired_idle_timeout
            };
            if timed_out {
                break 'link;
            }

            match s.read(&mut buf) {
                Ok(0) => break 'link,
                Ok(n) => match framer.push(&buf[..n]) {
                    Ok(lines) => pending = lines,
                    Err(_) => break 'link,
                },
                Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {
                    continue 'link;
                }
                Err(e) if e.kind() == ErrorKind::Interrupted => continue 'link,
                Err(_) => break 'link,
            }
        }

        let _ = s.shutdown(Shutdown::Both);
        let mut links = self.shared.links.lock().unwrap_or_else(|e| e.into_inner());
        if links.get(&id).is_some_and(|l| l.serial == serial) {
            links.remove(&id);
            drop(links);
            self.shared.emit(Event::Unlinked { device_id: id });
        }
    }

    fn packet(&self, id: &str, name: &str, addr: SocketAddr, p: Packet) {
        let sh = &self.shared;
        if p.kind == PAIR {
            let pair = p.bool("pair").unwrap_or(false);
            sh.with_pairing(id, |pg, now| pg.received(pair, now));
            return;
        }
        if !sh.paired(id) {
            sh.emit(Event::Ignored { device_id: id.into(), kind: p.kind.clone() });
            return;
        }
        let dev = || id.to_string();
        if p.kind == PING {
            sh.emit(Event::Ping { device_id: dev() });
            return;
        }
        if let Some(n) = plugins::notification(&p) {
            sh.emit(Event::Notification { device_id: dev(), notification: n });
            return;
        }
        if let Some(t) = plugins::clipboard(&p) {
            sh.emit(Event::Clipboard { device_id: dev(), text: t });
            return;
        }
        if let Some(m) = plugins::media(&p) {
            sh.emit(Event::Media { device_id: dev(), media: m });
            return;
        }
        match plugins::share(&p) {
            Some(Share::File { name: file, size, port: Some(port) }) => {
                if !is_valid_payload_port(addr.ip(), port, sh.config.port) {
                    sh.emit(Event::ReceiveFailed {
                        device_id: dev(),
                        name: file,
                        reason: format!("rejected payload port {port}"),
                    });
                    return;
                }
                if size > sh.limits.max_share_bytes {
                    sh.emit(Event::ReceiveFailed {
                        device_id: dev(),
                        name: file,
                        reason: format!(
                            "payload size {size} exceeds limit {}",
                            sh.limits.max_share_bytes
                        ),
                    });
                    return;
                }
                let Some(permit) = sh.transfer_limiter.try_acquire() else {
                    sh.emit(Event::ReceiveFailed {
                        device_id: dev(),
                        name: file,
                        reason: "too many active transfers".into(),
                    });
                    return;
                };
                let me = self.clone();
                let from = SocketAddr::new(canonical_ip(addr.ip()), port);
                let device_id = dev();
                let file_err = file.clone();
                let dev_err = device_id.clone();
                if let Err(e) = spawn_named("kdeconnect-fetch", move || {
                    me.fetch(&device_id, &file, size, from, permit);
                }) {
                    sh.emit(Event::ReceiveFailed {
                        device_id: dev_err,
                        name: file_err,
                        reason: format!("spawn transfer thread: {e}"),
                    });
                }
            }
            Some(Share::File { name: file, .. }) => sh.emit(Event::ReceiveFailed {
                device_id: dev(),
                name: file,
                reason: "no payload port given".into(),
            }),
            Some(Share::Text(t)) | Some(Share::Url(t)) => {
                sh.emit(Event::SharedText { device_id: dev(), text: t })
            }
            None => sh.emit(Event::Ignored {
                device_id: dev(),
                kind: format!("{} (from {name})", p.kind),
            }),
        }
    }

    /// Streams a file's bytes from the peer's payload port into `received/` in fixed-size chunks.
    fn fetch(&self, device_id: &str, name: &str, size: u64, from: SocketAddr, _permit: Permit) {
        let limits = self.shared.limits;
        let fail = |reason: String| {
            self.shared.emit(Event::ReceiveFailed {
                device_id: device_id.into(),
                name: name.into(),
                reason,
            });
        };
        let mut s = match TcpStream::connect_timeout(&from, limits.io_timeout) {
            Ok(s) => s,
            Err(e) => return fail(format!("payload {from}: {e}")),
        };
        if let Err(e) = s.set_read_timeout(Some(limits.io_timeout)) {
            let _ = s.shutdown(Shutdown::Both);
            return fail(format!("payload timeout: {e}"));
        }

        let dir = self.shared.config.folder.join("received");
        let (mut file, path) = match create_unique_file(&dir, &safe_file_name(name)) {
            Ok(pair) => pair,
            Err(e) => {
                let _ = s.shutdown(Shutdown::Both);
                return fail(format!("could not create unique file in {}: {e}", dir.display()));
            }
        };

        let mut buf = vec![0u8; STREAM_CHUNK_BYTES];
        let mut received = 0u64;
        let deadline = Instant::now() + limits.transfer_timeout;

        let transfer_err: Option<String> = loop {
            if received >= size {
                break None;
            }
            let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                break Some("payload transfer timed out".into());
            };
            if let Err(e) = s.set_read_timeout(Some(rem.min(limits.io_timeout))) {
                break Some(format!("payload timeout: {e}"));
            }
            let want = buf.len().min((size - received) as usize);
            match s.read(&mut buf[..want]) {
                Ok(0) => {
                    break Some(format!("payload ended after {received} of {size} bytes"));
                }
                Ok(n) => {
                    if let Err(e) = file.write_all(&buf[..n]) {
                        break Some(format!("could not write {}: {e}", path.display()));
                    }
                    received += n as u64;
                }
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) => break Some(format!("payload read: {e}")),
            }
        };

        let _ = s.shutdown(Shutdown::Both);
        if let Some(reason) = transfer_err {
            drop(file);
            let _ = std::fs::remove_file(&path);
            return fail(reason);
        }
        if let Err(e) = file.flush() {
            drop(file);
            let _ = std::fs::remove_file(&path);
            return fail(format!("could not flush {}: {e}", path.display()));
        }
        drop(file);

        let shown = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        self.shared.emit(Event::Received {
            device_id: device_id.into(),
            name: shown,
            path,
            bytes: size,
        });
    }

    // ---- What the person does ----

    pub fn pair(&self, device_id: &str) {
        self.shared.with_pairing(device_id, |p, now| p.request(now));
    }

    pub fn accept(&self, device_id: &str) {
        self.shared.with_pairing(device_id, |p, _| p.accept());
    }

    pub fn reject(&self, device_id: &str) {
        self.shared.with_pairing(device_id, |p, _| p.reject());
    }

    pub fn unpair(&self, device_id: &str) {
        self.shared.with_pairing(device_id, |p, _| p.unpair());
    }

    /// Lets unanswered pair requests lapse; call now and then.
    pub fn tick(&self) {
        let ids: Vec<String> = self
            .shared
            .links
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .keys()
            .cloned()
            .collect();
        for id in ids {
            self.shared.with_pairing(&id, |p, now| p.tick(now));
        }
    }

    pub fn linked(&self) -> Vec<(Identity, bool)> {
        self.shared
            .links
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .map(|l| (l.identity.clone(), l.pairing.paired()))
            .collect()
    }

    fn send_paired(&self, device_id: &str, p: &Packet) -> Result<(), String> {
        if !self.shared.paired(device_id) {
            return Err("not paired".into());
        }
        self.shared.send(device_id, p)
    }

    pub fn ping(&self, device_id: &str) -> Result<(), String> {
        self.send_paired(device_id, &Packet::new(PING, crate::json!({}), packet_id()))
    }

    pub fn send_clipboard(&self, device_id: &str, text: &str) -> Result<(), String> {
        self.send_paired(device_id, &plugins::clipboard_packet(text, packet_id()))
    }

    pub fn request_notifications(&self, device_id: &str) -> Result<(), String> {
        self.send_paired(device_id, &plugins::request_notifications(packet_id()))
    }

    pub fn request_players(&self, device_id: &str) -> Result<(), String> {
        self.send_paired(device_id, &plugins::request_players(packet_id()))
    }

    pub fn media(&self, device_id: &str, player: &str, action: Action) -> Result<(), String> {
        self.send_paired(device_id, &plugins::media_action(player, action, packet_id()))
    }

    /// Offers the file at `path` to the device; streams its bytes in bounded chunks when
    /// the paired peer connects to the payload port.
    pub fn send_file(&self, device_id: &str, path: &Path) -> Result<(), String> {
        let Some(expected_ip) = self.shared.paired_peer_ip(device_id) else {
            return Err("not paired".into());
        };
        let mut file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let meta = file
            .metadata()
            .map_err(|e| format!("{}: {e}", path.display()))?;
        if !meta.is_file() {
            return Err(format!("{}: not a regular file", path.display()));
        }
        let total_size = meta.len();
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| "file".into());
        let permit = self
            .shared
            .transfer_limiter
            .try_acquire()
            .ok_or_else(|| "too many active transfers".to_string())?;
        let first = self.shared.config.payload_port;
        let (listener, port) = (first..=first.saturating_add(25))
            .find_map(|p| {
                let l = TcpListener::bind((Ipv4Addr::UNSPECIFIED, p)).ok()?;
                let bound_port = l.local_addr().ok()?.port();
                Some((l, bound_port))
            })
            .ok_or("no free payload port")?;
        self.shared.send(
            device_id,
            &plugins::share_file(&name, total_size, port, packet_id()),
        )?;

        let me = self.clone();
        let device_id = device_id.to_string();
        spawn_named("kdeconnect-send", move || {
            let _permit = permit;
            let limits = me.shared.limits;
            let fail = |reason: String| {
                me.shared.emit(Event::SendFailed {
                    device_id: device_id.clone(),
                    name: name.clone(),
                    reason,
                });
            };
            if let Err(e) = listener.set_nonblocking(true) {
                return fail(format!("payload listener: {e}"));
            }
            let accept_deadline = Instant::now() + limits.transfer_timeout.min(Duration::from_secs(60));
            let mut wrong_ip_count = 0usize;
            let mut s = loop {
                match listener.accept() {
                    Ok((s, peer_addr)) => {
                        if canonical_ip(peer_addr.ip()) == expected_ip {
                            break s;
                        }
                        let _ = s.shutdown(Shutdown::Both);
                        wrong_ip_count += 1;
                        if wrong_ip_count >= MAX_WRONG_PEER_ACCEPTS {
                            return fail(format!(
                                "too many payload connections from unexpected peer {}",
                                peer_addr.ip()
                            ));
                        }
                    }
                    Err(e) if e.kind() == ErrorKind::WouldBlock && Instant::now() < accept_deadline => {
                        std::thread::sleep(Duration::from_millis(50));
                    }
                    Err(e) => return fail(format!("nobody fetched it: {e}")),
                }
            };
            if let Err(e) = s.set_nonblocking(false) {
                let _ = s.shutdown(Shutdown::Both);
                return fail(format!("payload socket: {e}"));
            }
            if let Err(e) = s.set_write_timeout(Some(limits.io_timeout)) {
                let _ = s.shutdown(Shutdown::Both);
                return fail(format!("payload write timeout: {e}"));
            }

            let mut buf = vec![0u8; STREAM_CHUNK_BYTES];
            let mut remaining = total_size;
            let transfer_deadline = Instant::now() + limits.transfer_timeout;
            while remaining > 0 {
                let Some(rem_time) = transfer_deadline.checked_duration_since(Instant::now()) else {
                    let _ = s.shutdown(Shutdown::Both);
                    return fail("payload send timed out".into());
                };
                if let Err(e) = s.set_write_timeout(Some(rem_time.min(limits.io_timeout))) {
                    let _ = s.shutdown(Shutdown::Both);
                    return fail(format!("payload write timeout: {e}"));
                }
                let want = buf.len().min(remaining as usize);
                match file.read(&mut buf[..want]) {
                    Ok(0) => {
                        let _ = s.shutdown(Shutdown::Both);
                        return fail("source file truncated while sending".into());
                    }
                    Ok(n) => {
                        if let Err(e) = s.write_all(&buf[..n]) {
                            let _ = s.shutdown(Shutdown::Both);
                            return fail(format!("payload write: {e}"));
                        }
                        remaining -= n as u64;
                    }
                    Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                    Err(e) => {
                        let _ = s.shutdown(Shutdown::Both);
                        return fail(format!("source file read: {e}"));
                    }
                }
            }
            if let Err(e) = s.flush() {
                let _ = s.shutdown(Shutdown::Both);
                return fail(format!("payload flush: {e}"));
            }
            let _ = s.shutdown(Shutdown::Write);

            // Wait briefly for the peer to close (bounded by both time and bytes drained).
            let drain_deadline = Instant::now() + limits.io_timeout.min(Duration::from_secs(10));
            let mut drained = 0usize;
            let mut sink = [0u8; 64];
            while drained < MAX_SEND_DRAIN_BYTES {
                let Some(rem_time) = drain_deadline.checked_duration_since(Instant::now()) else {
                    break;
                };
                if s.set_read_timeout(Some(rem_time)).is_err() {
                    break;
                }
                match s.read(&mut sink) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => drained += n,
                }
            }
            let _ = s.shutdown(Shutdown::Both);
            me.shared.emit(Event::Sent {
                device_id: device_id.clone(),
                name: name.clone(),
                bytes: total_size,
            });
        })
        .map_err(|e| format!("spawn send thread: {e}"))?;
        Ok(())
    }
}

/// Atomically creates `name`, or `name (2)`, ... in `dir` via `O_CREAT | O_EXCL`.
/// Never overwrites an existing file; fails with `AlreadyExists` if all suffixes are taken.
fn create_unique_file(dir: &Path, name: &str) -> std::io::Result<(File, PathBuf)> {
    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);

    let first = dir.join(name);
    match opts.open(&first) {
        Ok(f) => return Ok((f, first)),
        Err(e) if e.kind() == ErrorKind::AlreadyExists => {}
        Err(e) => return Err(e),
    }

    let (stem, ext) = match name.rfind('.') {
        Some(i) if i > 0 => (&name[..i], &name[i..]),
        _ => (name, ""),
    };
    for n in 2..=MAX_UNIQUE_NAME_SUFFIX {
        let candidate = dir.join(format!("{stem} ({n}){ext}"));
        match opts.open(&candidate) {
            Ok(f) => return Ok((f, candidate)),
            Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    }
    Err(std::io::Error::new(
        ErrorKind::AlreadyExists,
        format!("no free filename available for {name}"),
    ))
}

#[cfg(test)]
mod unit_tests {
    use super::*;
    use std::net::Ipv6Addr;

    #[test]
    fn lan_ip_filter_rejects_loopback_link_local_and_public_ips() {
        // Allowed private LAN addresses
        assert!(is_lan_peer_ip(IpAddr::V4(Ipv4Addr::new(10, 0, 2, 2))));
        assert!(is_lan_peer_ip(IpAddr::V4(Ipv4Addr::new(172, 16, 0, 1))));
        assert!(is_lan_peer_ip(IpAddr::V4(Ipv4Addr::new(172, 31, 255, 254))));
        assert!(is_lan_peer_ip(IpAddr::V4(Ipv4Addr::new(192, 168, 1, 42))));
        assert!(is_lan_peer_ip(IpAddr::V6("fd12:3456:789a::1".parse::<Ipv6Addr>().unwrap())));
        assert!(is_lan_peer_ip(IpAddr::V6("::ffff:192.168.1.42".parse::<Ipv6Addr>().unwrap())));

        // Rejected SSRF targets: loopback, link-local / cloud metadata, public, multicast, unspecified
        assert!(!is_lan_peer_ip(IpAddr::V4(Ipv4Addr::LOCALHOST)));
        assert!(!is_lan_peer_ip(IpAddr::V4(Ipv4Addr::new(127, 42, 0, 1))));
        assert!(!is_lan_peer_ip(IpAddr::V6(Ipv6Addr::LOCALHOST)));
        assert!(!is_lan_peer_ip(IpAddr::V6("::ffff:127.0.0.1".parse::<Ipv6Addr>().unwrap())));
        assert!(!is_lan_peer_ip(IpAddr::V4(Ipv4Addr::new(169, 254, 169, 254))));
        assert!(!is_lan_peer_ip(IpAddr::V6("fe80::1".parse::<Ipv6Addr>().unwrap())));
        assert!(!is_lan_peer_ip(IpAddr::V6("::ffff:169.254.169.254".parse::<Ipv6Addr>().unwrap())));
        assert!(!is_lan_peer_ip(IpAddr::V4(Ipv4Addr::UNSPECIFIED)));
        assert!(!is_lan_peer_ip(IpAddr::V4(Ipv4Addr::BROADCAST)));
        assert!(!is_lan_peer_ip(IpAddr::V4(Ipv4Addr::new(224, 0, 0, 1))));
        assert!(!is_lan_peer_ip(IpAddr::V4(Ipv4Addr::new(100, 64, 0, 1))));
        assert!(!is_lan_peer_ip(IpAddr::V4(Ipv4Addr::new(8, 8, 8, 8))));
        assert!(!is_lan_peer_ip(IpAddr::V6("2001:4860:4860::8888".parse::<Ipv6Addr>().unwrap())));
    }

    #[test]
    fn udp_and_payload_port_validation_blocks_ssrf() {
        assert!(!is_valid_udp_tcp_port(0));
        assert!(!is_valid_udp_tcp_port(22));
        assert!(!is_valid_udp_tcp_port(80));
        assert!(!is_valid_udp_tcp_port(443));
        assert!(!is_valid_udp_tcp_port(1023));
        assert!(!is_valid_udp_tcp_port(1713));
        assert!(!is_valid_udp_tcp_port(1765));
        assert!(!is_valid_udp_tcp_port(6379));
        assert!(!is_valid_udp_tcp_port(8080));
        assert!(is_valid_udp_tcp_port(1714));
        assert!(is_valid_udp_tcp_port(1716));
        assert!(is_valid_udp_tcp_port(1739));
        assert!(is_valid_udp_tcp_port(1764));

        assert!(!is_valid_payload_port(IpAddr::V4(Ipv4Addr::LOCALHOST), 0, 1716));
        assert!(!is_valid_payload_port(IpAddr::V4(Ipv4Addr::LOCALHOST), 22, 1716));
        assert!(!is_valid_payload_port(IpAddr::V4(Ipv4Addr::LOCALHOST), 1023, 1716));
        assert!(!is_valid_payload_port(IpAddr::V4(Ipv4Addr::LOCALHOST), 1716, 1716));
        assert!(is_valid_payload_port(IpAddr::V4(Ipv4Addr::LOCALHOST), 1739, 1716));
        assert!(is_valid_payload_port(IpAddr::V4(Ipv4Addr::new(192, 168, 1, 5)), 1716, 1716));
    }

    #[test]
    fn udp_dial_guard_enforces_cooldown_per_ip_and_global_caps() {
        let mut guard = UdpDialGuard::new(Duration::from_secs(10));
        let t0 = Instant::now();
        let ip1 = IpAddr::V4(Ipv4Addr::new(192, 168, 1, 10));

        // First dial allowed, immediate duplicate target or device rejected.
        assert!(guard.can_allow(ip1, 1716, "dev0000000000000001", t0));
        guard.record(ip1, 1716, "dev0000000000000001", t0);
        assert!(!guard.can_allow(ip1, 1716, "dev0000000000000002", t0));
        assert!(!guard.can_allow(ip1, 1717, "dev0000000000000001", t0));

        // Per-IP burst capped at UDP_PER_IP_BURST (3).
        assert!(guard.can_allow(ip1, 1717, "dev0000000000000002", t0));
        guard.record(ip1, 1717, "dev0000000000000002", t0);
        assert!(guard.can_allow(ip1, 1718, "dev0000000000000003", t0));
        guard.record(ip1, 1718, "dev0000000000000003", t0);
        assert!(!guard.can_allow(ip1, 1719, "dev0000000000000004", t0));

        // Global burst capped at UDP_GLOBAL_BURST (16).
        for i in 4..=UDP_GLOBAL_BURST {
            let ip = IpAddr::V4(Ipv4Addr::new(10, 0, 0, i as u8));
            let dev = format!("globaldev000000{:04}", i);
            assert!(guard.can_allow(ip, 1716, &dev, t0));
            guard.record(ip, 1716, &dev, t0);
        }
        assert!(!guard.can_allow(
            IpAddr::V4(Ipv4Addr::new(10, 0, 1, 1)),
            1716,
            "globaldev0000009999",
            t0
        ));

        // After cooldown elapses, entries prune and dials succeed again.
        let t1 = t0 + Duration::from_secs(11);
        assert!(guard.can_allow(ip1, 1716, "dev0000000000000001", t1));
    }

    #[test]
    fn limiter_enforces_exact_cap_and_raii_release() {
        let lim = Limiter::new(2);
        let p1 = lim.try_acquire().expect("first permit");
        let p2 = lim.try_acquire().expect("second permit");
        assert!(lim.try_acquire().is_none());
        drop(p1);
        let p3 = lim.try_acquire().expect("released permit");
        assert!(lim.try_acquire().is_none());
        drop(p2);
        drop(p3);
        assert_eq!(lim.active.load(Ordering::Acquire), 0);
    }

    #[test]
    fn create_unique_file_never_overwrites_first() {
        let dir = std::env::temp_dir().join(format!(
            "sex-kdeconnect-unique-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let (mut f1, p1) = create_unique_file(&dir, "note.txt").unwrap();
        f1.write_all(b"first").unwrap();
        drop(f1);
        assert_eq!(p1, dir.join("note.txt"));

        let (mut f2, p2) = create_unique_file(&dir, "note.txt").unwrap();
        f2.write_all(b"second").unwrap();
        drop(f2);
        assert_eq!(p2, dir.join("note (2).txt"));

        for n in 3..=MAX_UNIQUE_NAME_SUFFIX {
            std::fs::write(dir.join(format!("note ({n}).txt")), b"").unwrap();
        }
        let err = create_unique_file(&dir, "note.txt").unwrap_err();
        assert_eq!(err.kind(), ErrorKind::AlreadyExists);
        assert_eq!(std::fs::read(&p1).unwrap(), b"first");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
