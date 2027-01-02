// SPDX-License-Identifier: GPL-3.0-only
//! Answers SexOS's "where are you?" (`FIND`) on UDP `DISCOVERY_PORT` with where this
//! bridge listens (`HERE`), so the Tether app finds this computer again when its address
//! changed. Shares the port and `~/.sexos-tether-id` with `scripts/tether_host.py`.

use std::collections::HashSet;
use std::io;
use std::net::{IpAddr, Ipv4Addr, SocketAddr, UdpSocket};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use tether_proto::discovery as disc;

/// Upper bound on distinct peer IPs remembered for one-time log deduplication.
const MAX_TOLD_PEERS: usize = 256;

fn id_file() -> PathBuf {
    if let Some(p) = std::env::var_os("SEXOS_TETHER_ID_FILE") {
        return PathBuf::from(p);
    }
    let home = std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    home.join(".sexos-tether-id")
}

/// This computer's tether id, made once (16 hex digits) and kept.
pub fn mac_id() -> String {
    let path = id_file();
    if let Ok(text) = std::fs::read_to_string(&path) {
        let t = text.trim();
        if disc::id_ok(t.as_bytes()) {
            return t.to_string();
        }
    }
    let mut b = [0u8; 8];
    let ok = std::fs::File::open("/dev/urandom")
        .and_then(|mut f| io::Read::read_exact(&mut f, &mut b))
        .is_ok();
    if !ok {
        let t = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        b = ((t as u64) ^ (std::process::id() as u64).rotate_left(32)).to_le_bytes();
    }
    let id: String = b.iter().map(|x| format!("{:02x}", x)).collect();
    let _ = std::fs::write(&path, format!("{}\n", id));
    id
}

/// Normalizes a raw host name into a safe ASCII discovery name (no `.local`/`.lan`/`.home`,
/// `[A-Za-z0-9._-]` only, bounded to `NAME_MAX`). Panic-free on arbitrary UTF-8 / C1 bytes.
pub(crate) fn sanitize_hostname(raw: &str) -> String {
    let mut s = raw.trim().as_bytes();
    for end in [&b".local"[..], b".lan", b".home"] {
        if s.len() >= end.len() && s[s.len() - end.len()..].eq_ignore_ascii_case(end) {
            s = &s[..s.len() - end.len()];
        }
    }
    let mut out = String::with_capacity(s.len().min(disc::NAME_MAX));
    for &b in s {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.') {
            out.push(b as char);
            if out.len() == disc::NAME_MAX {
                break;
            }
        }
    }
    out
}

/// This computer's short name (no `.local`), letters, digits and `-_.` only.
pub fn mac_name() -> String {
    let raw = std::process::Command::new("hostname")
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .or_else(|| std::env::var("HOSTNAME").ok())
        .unwrap_or_default();
    sanitize_hostname(&raw)
}

/// Fast-path hardened predicate for incoming UDP `FIND svc=app` datagrams.
/// Rejects empty, oversized (`> LINE_MAX`), C1/DEL (`b >= 0x7F`), illegal C0 control bytes,
/// and non-`FIND` noise before delegating to `tether_proto::discovery::parse_find`.
#[inline]
pub(crate) fn is_valid_app_find(pkt: &[u8]) -> bool {
    if pkt.len() < disc::FIND.len() || pkt.len() > disc::LINE_MAX {
        return false;
    }
    if !pkt.starts_with(disc::FIND) {
        return false;
    }
    if pkt
        .iter()
        .any(|&b| b >= 0x7F || (b < 0x20 && !matches!(b, b'\r' | b'\n' | 0)))
    {
        return false;
    }
    disc::parse_find(pkt) == Some(disc::SVC_APP)
}

/// UDP socket with `SO_REUSEADDR`/`SO_REUSEPORT` on Unix so `tether_host.py` can hold
/// `DISCOVERY_PORT` at the same time. Only used when `shared` binding on a fixed port.
#[cfg(unix)]
fn shared_socket(bind_addr: SocketAddr) -> io::Result<UdpSocket> {
    use std::os::fd::FromRawFd;

    let ip_v4 = match bind_addr.ip() {
        IpAddr::V4(v4) => v4,
        IpAddr::V6(_) => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "shared discovery socket requires IPv4 bind address",
            ));
        }
    };
    let port = bind_addr.port();

    // SAFETY: `libc::socket` creates an owned datagram FD; on error we return immediately
    // without constructing `UdpSocket`. On success, `UdpSocket::from_raw_fd` takes sole
    // ownership so any subsequent error closes the FD automatically on drop.
    let sock = unsafe {
        let fd = libc::socket(libc::AF_INET, libc::SOCK_DGRAM, 0);
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        let sock = UdpSocket::from_raw_fd(fd);
        let one: libc::c_int = 1;
        for opt in [libc::SO_REUSEADDR, libc::SO_REUSEPORT] {
            if libc::setsockopt(
                fd,
                libc::SOL_SOCKET,
                opt,
                (&one as *const libc::c_int).cast::<libc::c_void>(),
                core::mem::size_of::<libc::c_int>() as libc::socklen_t,
            ) != 0
            {
                return Err(io::Error::last_os_error());
            }
        }
        let mut addr: libc::sockaddr_in = core::mem::zeroed();
        addr.sin_family = libc::AF_INET as libc::sa_family_t;
        addr.sin_port = port.to_be();
        addr.sin_addr = libc::in_addr {
            s_addr: u32::from_ne_bytes(ip_v4.octets()),
        };
        #[cfg(any(target_os = "macos", target_os = "ios", target_os = "freebsd"))]
        {
            addr.sin_len = core::mem::size_of::<libc::sockaddr_in>() as u8;
        }
        if libc::bind(
            fd,
            (&addr as *const libc::sockaddr_in).cast::<libc::sockaddr>(),
            core::mem::size_of::<libc::sockaddr_in>() as libc::socklen_t,
        ) != 0
        {
            return Err(io::Error::last_os_error());
        }
        sock
    };
    let _ = sock.set_broadcast(true);
    Ok(sock)
}

#[cfg(not(unix))]
fn shared_socket(bind_addr: SocketAddr) -> io::Result<UdpSocket> {
    let sock = UdpSocket::bind(bind_addr)?;
    let _ = sock.set_broadcast(true);
    Ok(sock)
}

/// Running UDP discovery responder with deterministic shutdown on drop.
pub struct DiscoveryHandle {
    addr: SocketAddr,
    stop: Arc<AtomicBool>,
    join: Option<JoinHandle<()>>,
}

impl DiscoveryHandle {
    /// Actual bound UDP port (resolves OS-assigned ephemeral port when bound to port `0`).
    #[allow(dead_code)]
    pub fn port(&self) -> u16 {
        self.addr.port()
    }

    /// Actual bound socket address.
    #[allow(dead_code)]
    pub fn local_addr(&self) -> SocketAddr {
        self.addr
    }

    /// Detaches the responder thread so it runs for the lifetime of the process.
    fn detach(mut self) {
        self.join.take();
    }
}

impl Drop for DiscoveryHandle {
    fn drop(&mut self) {
        if let Some(handle) = self.join.take() {
            self.stop.store(true, Ordering::Release);
            let wake_ip = match self.addr.ip() {
                IpAddr::V4(v4) if v4.is_unspecified() => IpAddr::V4(Ipv4Addr::LOCALHOST),
                other => other,
            };
            if let Ok(waker) = UdpSocket::bind((wake_ip, 0)) {
                let _ = waker.send_to(&[0u8], (wake_ip, self.addr.port()));
            }
            let _ = handle.join();
        }
    }
}

/// Starts a discovery responder bound to `bind_addr` (pass port `0` for an OS-assigned
/// ephemeral port). When `shared` is true and `bind_addr.port() != 0`, enables
/// `SO_REUSEADDR`/`SO_REUSEPORT` for coexistence with `scripts/tether_host.py`.
pub fn start_bound(
    bind_addr: SocketAddr,
    shared: bool,
    tcp_port: u16,
    id: &str,
    name: &str,
) -> io::Result<DiscoveryHandle> {
    if tcp_port == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "tcp_port must be non-zero",
        ));
    }
    if !disc::id_ok(id.as_bytes()) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "invalid discovery id",
        ));
    }
    let sock = if shared && bind_addr.port() != 0 {
        shared_socket(bind_addr)?
    } else {
        UdpSocket::bind(bind_addr)?
    };
    let local_addr = sock.local_addr()?;

    let clean_name = sanitize_hostname(name);
    let mut reply_buf = [0u8; disc::LINE_MAX];
    let reply_len = disc::write_here(
        disc::SVC_APP,
        tcp_port,
        id.as_bytes(),
        clean_name.as_bytes(),
        &mut reply_buf,
    );

    let stop = Arc::new(AtomicBool::new(false));
    let stop_worker = Arc::clone(&stop);
    let join = thread::spawn(move || {
        let reply = &reply_buf[..reply_len];
        let mut buf = [0u8; 512];
        let mut told: HashSet<IpAddr> = HashSet::new();
        while !stop_worker.load(Ordering::Acquire) {
            match sock.recv_from(&mut buf) {
                Ok((n, peer)) => {
                    if stop_worker.load(Ordering::Acquire) {
                        break;
                    }
                    if !is_valid_app_find(&buf[..n]) {
                        continue;
                    }
                    if sock.send_to(reply, peer).is_ok()
                        && told.len() < MAX_TOLD_PEERS
                        && told.insert(peer.ip())
                    {
                        eprintln!(
                            "tether-bridge: {} asked where this computer is; told it port {}",
                            peer.ip(),
                            tcp_port
                        );
                    }
                }
                Err(e)
                    if matches!(
                        e.kind(),
                        io::ErrorKind::WouldBlock
                            | io::ErrorKind::TimedOut
                            | io::ErrorKind::Interrupted
                    ) =>
                {
                    continue;
                }
                Err(_) => break,
            }
        }
    });

    Ok(DiscoveryHandle {
        addr: local_addr,
        stop,
        join: Some(join),
    })
}

/// Starts answering `FIND svc=app` with `HERE svc=app port=TCP_PORT` on production
/// UDP `DISCOVERY_PORT`. Off with `SEXOS_TETHER_NO_DISCOVERY=1`.
pub fn start(tcp_port: u16, id: &str) {
    if std::env::var_os("SEXOS_TETHER_NO_DISCOVERY").is_some() {
        return;
    }
    let name = mac_name();
    let bind_addr = SocketAddr::from((Ipv4Addr::UNSPECIFIED, disc::DISCOVERY_PORT));
    match start_bound(bind_addr, true, tcp_port, id, &name) {
        Ok(handle) => {
            eprintln!(
                "  discovery    : answering on UDP {} as {} (id {})",
                handle.port(),
                if name.is_empty() { "this computer" } else { &name },
                id
            );
            handle.detach();
        }
        Err(e) => {
            eprintln!(
                "  discovery    : off (UDP {}: {})",
                disc::DISCOVERY_PORT,
                e
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn start_ephemeral(tcp_port: u16, id: &str) -> DiscoveryHandle {
        let bind_addr = SocketAddr::from((Ipv4Addr::LOCALHOST, 0));
        start_bound(bind_addr, false, tcp_port, id, "test-host").unwrap()
    }

    #[test]
    fn answers_find_for_app_only() {
        let srv = start_ephemeral(7178, "ab12cd34");
        let target = srv.local_addr();

        let u = UdpSocket::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        // 1. Non-app service MUST be ignored (no reply).
        u.set_read_timeout(Some(Duration::from_millis(60))).unwrap();
        u.send_to(b"SEXOS-TETHER-FIND 1 svc=spindle\n", target)
            .unwrap();
        let mut buf = [0u8; 256];
        assert!(
            u.recv(&mut buf).is_err(),
            "discovery must not answer svc=spindle"
        );

        // 2. App service MUST be answered deterministically on the first try.
        u.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        u.send_to(b"SEXOS-TETHER-FIND 1 svc=app\n", target).unwrap();
        let n = u.recv(&mut buf).unwrap();
        let h = disc::parse_here(&buf[..n]).expect("valid HERE reply");
        assert_eq!(h.svc, disc::SVC_APP);
        assert_eq!(h.port, 7178);
        assert_eq!(h.id, b"ab12cd34");
        assert_eq!(h.name, b"test-host");
    }

    #[test]
    fn rejects_malformed_c1_and_truncated_find_packets() {
        let srv = start_ephemeral(7180, "deadbeef");
        let target = srv.local_addr();

        let bad_packets: &[&[u8]] = &[
            b"",
            b"SEXOS-TETHER",
            b"SEXOS-TETHER-FIND",
            b"SEXOS-TETHER-FIND 2 svc=app\n",
            b"SEXOS-TETHER-HERE 1 svc=app port=7180 id=deadbeef\n",
            b"SEXOS-TETHER-FIND 1 svc=app \x7f\n",
            b"SEXOS-TETHER-FIND 1 \x80\x9f svc=app\n",
            b"SEXOS-TETHER-FIND 1 \x1b[31m svc=app\n",
            b"SEXOS-TETHER-FIND 1 svc=app\xff\n",
            &[b'A'; 300],
        ];
        for &pkt in bad_packets {
            assert!(!is_valid_app_find(pkt), "should reject {pkt:?}");
        }
        assert!(is_valid_app_find(b"SEXOS-TETHER-FIND 1 svc=app\n"));
        assert!(is_valid_app_find(b"SEXOS-TETHER-FIND 1 svc=app\r\n\0"));

        let u = UdpSocket::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        for &pkt in bad_packets {
            u.send_to(pkt, target).unwrap();
        }
        // Valid packet sent right after all malformed packets is answered cleanly.
        u.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        u.send_to(b"SEXOS-TETHER-FIND 1 svc=app\n", target).unwrap();
        let mut buf = [0u8; 256];
        let n = u.recv(&mut buf).unwrap();
        let h = disc::parse_here(&buf[..n]).unwrap();
        assert_eq!(h.port, 7180);
        assert_eq!(h.id, b"deadbeef");
    }

    #[test]
    fn parallel_ephemeral_servers_never_collide() {
        let servers: Vec<(u16, String, DiscoveryHandle)> = (0..8u16)
            .map(|i| {
                let tcp_port = 7200 + i;
                let id = format!("node-{:02x}", i);
                let h = start_ephemeral(tcp_port, &id);
                (tcp_port, id, h)
            })
            .collect();

        for (tcp_port, id, srv) in &servers {
            let u = UdpSocket::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
            u.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
            u.send_to(b"SEXOS-TETHER-FIND 1 svc=app\n", srv.local_addr())
                .unwrap();
            let mut buf = [0u8; 256];
            let n = u.recv(&mut buf).unwrap();
            let h = disc::parse_here(&buf[..n]).unwrap();
            assert_eq!(h.port, *tcp_port);
            assert_eq!(h.id, id.as_bytes());
        }
        // Dropping `servers` shuts down all 8 responder threads deterministically.
    }

    #[test]
    fn sanitize_hostname_handles_utf8_c1_and_suffixes() {
        assert_eq!(sanitize_hostname("XMacBookM5.LOCAL\n"), "XMacBookM5");
        assert_eq!(sanitize_hostname("dev-box.lan"), "dev-box");
        assert_eq!(sanitize_hostname("lab_1.home"), "lab_1");
        // Multibyte UTF-8 where `len - ".home".len()` would split a char if sliced as &str:
        assert_eq!(sanitize_hostname("ééé"), "");
        assert_eq!(sanitize_hostname("hosté\x7f\u{0085}ok.local"), "hostok");
        let long = "a".repeat(100);
        assert_eq!(sanitize_hostname(&long).len(), disc::NAME_MAX);
    }

    #[test]
    fn rejects_invalid_discovery_id_and_zero_tcp_port() {
        let addr = SocketAddr::from((Ipv4Addr::LOCALHOST, 0));
        assert!(start_bound(addr, false, 7178, "BAD_ID!", "h").is_err());
        assert!(start_bound(addr, false, 7178, "id\x7f", "h").is_err());
        assert!(start_bound(addr, false, 7178, "", "h").is_err());
        assert!(start_bound(addr, false, 0, "ab12", "h").is_err());
    }
}
