// SPDX-License-Identifier: GPL-3.0-only
//! Answers SexOS's "where are you?" (`FIND`) on UDP `DISCOVERY_PORT` with where this
//! bridge listens (`HERE`), so the Tether app finds this computer again when its address
//! changed. Shares the port and `~/.sexos-tether-id` with `scripts/tether_host.py`.

use std::net::UdpSocket;
use std::path::PathBuf;
use std::thread;
use tether_proto::discovery as disc;

fn id_file() -> PathBuf {
    if let Some(p) = std::env::var_os("SEXOS_TETHER_ID_FILE") { return PathBuf::from(p); }
    let home = std::env::var_os("HOME").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("."));
    home.join(".sexos-tether-id")
}

/// This computer's tether id, made once (16 hex digits) and kept.
pub fn mac_id() -> String {
    let path = id_file();
    if let Ok(text) = std::fs::read_to_string(&path) {
        let t = text.trim();
        if disc::id_ok(t.as_bytes()) { return t.to_string(); }
    }
    let mut b = [0u8; 8];
    let ok = std::fs::File::open("/dev/urandom").and_then(|mut f| std::io::Read::read_exact(&mut f, &mut b)).is_ok();
    if !ok {
        let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
        b = ((t as u64) ^ (std::process::id() as u64).rotate_left(32)).to_le_bytes();
    }
    let id: String = b.iter().map(|x| format!("{:02x}", x)).collect();
    let _ = std::fs::write(&path, format!("{}\n", id));
    id
}

/// This computer's short name (no `.local`), letters, digits and `-_.` only.
pub fn mac_name() -> String {
    let raw = std::process::Command::new("hostname").output().ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .or_else(|| std::env::var("HOSTNAME").ok())
        .unwrap_or_default();
    let mut name = raw.trim().to_string();
    for end in [".local", ".lan", ".home"] {
        if name.to_ascii_lowercase().ends_with(end) { name.truncate(name.len() - end.len()); }
    }
    name.chars().filter(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.')).take(disc::NAME_MAX).collect()
}

/// UDP `DISCOVERY_PORT` with SO_REUSEADDR/SO_REUSEPORT, so `tether_host.py` can hold it too.
#[cfg(unix)]
fn shared_socket(port: u16) -> std::io::Result<UdpSocket> {
    use std::os::fd::FromRawFd;
    unsafe {
        let fd = libc::socket(libc::AF_INET, libc::SOCK_DGRAM, 0);
        if fd < 0 { return Err(std::io::Error::last_os_error()); }
        let sock = UdpSocket::from_raw_fd(fd);
        let one: libc::c_int = 1;
        for opt in [libc::SO_REUSEADDR, libc::SO_REUSEPORT, libc::SO_BROADCAST] {
            libc::setsockopt(fd, libc::SOL_SOCKET, opt, &one as *const _ as *const libc::c_void, core::mem::size_of::<libc::c_int>() as libc::socklen_t);
        }
        let mut addr: libc::sockaddr_in = core::mem::zeroed();
        addr.sin_family = libc::AF_INET as libc::sa_family_t;
        addr.sin_port = port.to_be();
        addr.sin_addr = libc::in_addr { s_addr: 0 };
        #[cfg(any(target_os = "macos", target_os = "ios", target_os = "freebsd"))]
        { addr.sin_len = core::mem::size_of::<libc::sockaddr_in>() as u8; }
        if libc::bind(fd, &addr as *const _ as *const libc::sockaddr, core::mem::size_of::<libc::sockaddr_in>() as libc::socklen_t) != 0 {
            return Err(std::io::Error::last_os_error());
        }
        Ok(sock)
    }
}

#[cfg(not(unix))]
fn shared_socket(port: u16) -> std::io::Result<UdpSocket> { UdpSocket::bind(("0.0.0.0", port)) }

/// Starts answering `FIND svc=app` with `HERE svc=app port=TCP_PORT`. Off with
/// `SEXOS_TETHER_NO_DISCOVERY=1`.
pub fn start(tcp_port: u16, id: &str) {
    if std::env::var_os("SEXOS_TETHER_NO_DISCOVERY").is_some() { return; }
    let sock = match shared_socket(disc::DISCOVERY_PORT) {
        Ok(s) => s,
        Err(e) => { eprintln!("  discovery    : off (UDP {}: {})", disc::DISCOVERY_PORT, e); return; }
    };
    let name = mac_name();
    let mut reply = [0u8; disc::LINE_MAX];
    let n = disc::write_here(disc::SVC_APP, tcp_port, id.as_bytes(), name.as_bytes(), &mut reply);
    let reply = reply[..n].to_vec();
    eprintln!("  discovery    : answering on UDP {} as {} (id {})", disc::DISCOVERY_PORT, if name.is_empty() { "this computer" } else { &name }, id);
    thread::spawn(move || {
        let mut buf = [0u8; 512];
        let mut told = std::collections::HashSet::new();
        loop {
            let Ok((n, peer)) = sock.recv_from(&mut buf) else { continue };
            if disc::parse_find(&buf[..n]) != Some(disc::SVC_APP) { continue; }
            if sock.send_to(&reply, peer).is_ok() && told.insert(peer.ip()) {
                eprintln!("tether-bridge: {} asked where this computer is; told it port {}", peer.ip(), tcp_port);
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn answers_find_for_app_only() {
        start(7178, "ab12cd34");
        let mut buf = [0u8; 256];
        let mut got = None;
        for _ in 0..50 {
            // A new source port each try: on Linux a unicast datagram to a shared port
            // reaches one of its sockets, picked by the sender's address and port.
            let u = UdpSocket::bind("127.0.0.1:0").unwrap();
            u.set_read_timeout(Some(std::time::Duration::from_millis(100))).unwrap();
            u.send_to(b"SEXOS-TETHER-FIND 1 svc=spindle\n", ("127.0.0.1", disc::DISCOVERY_PORT)).unwrap();
            u.send_to(b"SEXOS-TETHER-FIND 1 svc=app\n", ("127.0.0.1", disc::DISCOVERY_PORT)).unwrap();
            if let Ok(n) = u.recv(&mut buf) {
                // tether_host.py may run on this machine too: only the app's answer counts.
                if let Some(h) = disc::parse_here(&buf[..n]) { if h.svc == disc::SVC_APP && h.id == b"ab12cd34" { got = Some(h.port); break; } }
            }
        }
        assert_eq!(got, Some(7178));
    }
}
