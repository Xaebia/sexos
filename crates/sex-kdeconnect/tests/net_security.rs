// SPDX-License-Identifier: GPL-3.0-only
//! Security regression suite for `sex_kdeconnect::net::Daemon`.
//! Every test reproduces a concrete vulnerability in `net.rs` (fail-before / pass-after):
//! 1. Pre-auth plaintext `device_id` hijack & active-link eviction
//! 2. Pre-auth plaintext `trusted.txt` inheritance bypass
//! 3. Spoofed UDP `tcpPort` SSRF (loopback / privileged / non-LAN)
//! 4. Unbounded incoming TCP connection / thread spawn DoS + RAII permit release
//! 5. Share receive: privileged port, oversize header, 64 MiB OOM avoidance, concurrency cap, partial cleanup
//! 6. `free_name` exhaustion silent overwrite + same-name collision safety
//! 7. Streaming `send_file` + regular-file check + transfer concurrency cap

use sex_kdeconnect::net::{Config, Daemon, Event, Limits};
use sex_kdeconnect::{json, pair_packet, plugins, Identity, Packet, PING};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{Ipv4Addr, SocketAddr, TcpListener, TcpStream, UdpSocket};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::Receiver;
use std::time::{Duration, Instant};

static TEST_SEQ: AtomicU64 = AtomicU64::new(1);

fn temp_dir(label: &str) -> PathBuf {
    let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "sex-kdeconnect-sec-{}-{}-{}",
        std::process::id(),
        seq,
        label
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn free_port() -> u16 {
    loop {
        let t = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let p = t.local_addr().unwrap().port();
        if UdpSocket::bind((Ipv4Addr::UNSPECIFIED, p)).is_ok() {
            return p;
        }
    }
}

fn test_config(label: &str, folder: PathBuf) -> Config {
    let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
    Config {
        device_id: format!("host0sec0test0device0{:011}", seq),
        name: format!("Host-{label}"),
        port: free_port(),
        announce: Vec::new(),
        broadcast: false,
        folder,
        payload_port: free_port(),
    }
}

fn identity_line(device_id: &str, name: &str, tcp_port: Option<u16>) -> String {
    Identity::hookup(device_id, name, tcp_port)
        .packet(1)
        .to_line()
}

fn connect_peer(port: u16, device_id: &str, name: &str) -> (TcpStream, Option<Packet>) {
    let mut s = TcpStream::connect_timeout(
        &SocketAddr::from((Ipv4Addr::LOCALHOST, port)),
        Duration::from_secs(3),
    )
    .unwrap();
    s.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
    s.set_write_timeout(Some(Duration::from_secs(3))).unwrap();
    s.write_all(identity_line(device_id, name, None).as_bytes())
        .unwrap();
    let mut reader = BufReader::new(s.try_clone().unwrap());
    let mut line = String::new();
    let pkt = match reader.read_line(&mut line) {
        Ok(n) if n > 0 => Packet::parse(line.as_bytes()).ok(),
        _ => None,
    };
    (s, pkt)
}

fn wait_event(
    rx: &Receiver<Event>,
    timeout: Duration,
    mut pred: impl FnMut(&Event) -> bool,
) -> Option<Event> {
    let deadline = Instant::now() + timeout;
    loop {
        let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
            return None;
        };
        match rx.recv_timeout(rem) {
            Ok(ev) => {
                if pred(&ev) {
                    return Some(ev);
                }
            }
            Err(_) => return None,
        }
    }
}

fn pair_incoming_peer(daemon: &Daemon, rx: &Receiver<Event>, stream: &mut TcpStream, peer_id: &str) {
    let linked = wait_event(rx, Duration::from_secs(3), |e| {
        matches!(e, Event::Linked { device, .. } if device.device_id == peer_id)
    })
    .expect("peer should link");
    assert!(matches!(linked, Event::Linked { paired: false, encrypted: false, .. }));
    stream
        .write_all(pair_packet(true, 2).to_line().as_bytes())
        .unwrap();
    wait_event(rx, Duration::from_secs(3), |e| {
        matches!(e, Event::PairAsked { device_id, .. } if device_id == peer_id)
    })
    .expect("PairAsked expected");
    daemon.accept(peer_id);
    wait_event(rx, Duration::from_secs(3), |e| {
        matches!(e, Event::Paired { device_id, .. } if device_id == peer_id)
    })
    .expect("Paired expected");
    // Drain the peer's pair acceptance reply line so subsequent reads see fresh packets.
    let mut reader = BufReader::new(stream.try_clone().unwrap());
    let mut line = String::new();
    let n = reader.read_line(&mut line).unwrap();
    assert!(n > 0);
    let reply = Packet::parse(line.as_bytes()).unwrap();
    assert_eq!(reply.kind, sex_kdeconnect::PAIR);
    assert_eq!(reply.bool("pair"), Some(true));
}

#[test]
fn plaintext_duplicate_device_id_cannot_evict_active_link() {
    let dir = temp_dir("hijack");
    let cfg = test_config("hijack", dir.clone());
    let port = cfg.port;
    let (daemon, rx) = Daemon::start(cfg).unwrap();

    let victim_id = "victim0peer0device0id00000000001";
    let (mut victim_sock, host_id) = connect_peer(port, victim_id, "Real Phone");
    assert!(host_id.is_some(), "legitimate peer must receive host identity");
    pair_incoming_peer(&daemon, &rx, &mut victim_sock, victim_id);

    // Attacker connects on a second socket asserting the exact same device_id.
    let (mut attacker_sock, attacker_reply) = connect_peer(port, victim_id, "Evil Impostor");
    assert!(
        attacker_reply.is_none(),
        "duplicate unverified peer must be rejected before receiving host identity, got {attacker_reply:?}"
    );
    let mut probe = [0u8; 32];
    let _ = attacker_sock.set_read_timeout(Some(Duration::from_millis(500)));
    let n = attacker_sock.read(&mut probe).unwrap_or(0);
    assert_eq!(n, 0, "attacker connection must be closed");

    // A rejection problem should be surfaced and the victim must NOT be unlinked.
    let mut saw_problem = false;
    let mut saw_unlink = false;
    let deadline = Instant::now() + Duration::from_millis(500);
    while Instant::now() < deadline {
        match rx.recv_timeout(Duration::from_millis(50)) {
            Ok(Event::Problem(msg)) if msg.contains(victim_id) => saw_problem = true,
            Ok(Event::Unlinked { device_id }) if device_id == victim_id => saw_unlink = true,
            Ok(_) => {}
            Err(_) => {
                if saw_problem {
                    break;
                }
            }
        }
    }
    assert!(saw_problem, "expected Event::Problem reporting rejected duplicate link");
    assert!(!saw_unlink, "active victim link must NOT be unlinked by attacker");

    // Victim's original link must still be alive, paired, and receive packets.
    daemon.ping(victim_id).expect("victim link must remain paired and active");
    let mut reader = BufReader::new(victim_sock.try_clone().unwrap());
    let mut line = String::new();
    let got = reader.read_line(&mut line).expect("victim must still receive ping");
    assert!(got > 0, "victim socket must not have been shut down");
    let pkt = Packet::parse(line.as_bytes()).unwrap();
    assert_eq!(pkt.kind, PING);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn plaintext_link_never_inherits_saved_trusted_pairing() {
    let dir = temp_dir("trust-bypass");
    let trusted_id = "trusted0peer0device0id0000000001";
    std::fs::write(dir.join("trusted.txt"), format!("{trusted_id}\tSaved Phone\n")).unwrap();

    let cfg = test_config("trust", dir.clone());
    let port = cfg.port;
    let (_daemon, rx) = Daemon::start(cfg).unwrap();

    let (mut sock, host_id) = connect_peer(port, trusted_id, "Spoofed Phone");
    assert!(host_id.is_some());

    let ev = wait_event(&rx, Duration::from_secs(3), |e| {
        matches!(e, Event::Linked { device, .. } if device.device_id == trusted_id)
    })
    .expect("expected Linked event");
    match ev {
        Event::Linked { encrypted, paired, .. } => {
            assert!(!encrypted);
            assert!(
                !paired,
                "plaintext encrypted=false peer must NEVER auto-inherit paired=true from trusted.txt"
            );
        }
        _ => unreachable!(),
    }

    // Attempting to send paired-only packets or unpair must NOT work or wipe trusted.txt.
    sock.write_all(Packet::new(PING, json!({}), 10).to_line().as_bytes())
        .unwrap();
    sock.write_all(
        plugins::clipboard_packet("evil clipboard", 11)
            .to_line()
            .as_bytes(),
    )
    .unwrap();
    sock.write_all(pair_packet(false, 12).to_line().as_bytes())
        .unwrap();

    let mut ignored = 0usize;
    let deadline = Instant::now() + Duration::from_secs(2);
    while Instant::now() < deadline && ignored < 2 {
        match rx.recv_timeout(Duration::from_millis(100)) {
            Ok(Event::Ignored { device_id, .. }) if device_id == trusted_id => ignored += 1,
            Ok(Event::Ping { .. }) => panic!("unverified plaintext peer must not trigger Ping"),
            Ok(Event::Clipboard { .. }) => {
                panic!("unverified plaintext peer must not trigger Clipboard")
            }
            Ok(Event::Unpaired { .. }) => {
                panic!("unpaired plaintext peer must not unpair saved trusted record")
            }
            Ok(_) => {}
            Err(_) => {}
        }
    }
    assert_eq!(ignored, 2, "both ping and clipboard must be ignored");
    let saved = std::fs::read_to_string(dir.join("trusted.txt")).unwrap();
    assert!(
        saved.contains(trusted_id),
        "unauthenticated peer must not erase trusted.txt entry"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn spoofed_udp_identity_cannot_ssrf_loopback_or_bad_ports() {
    let dir = temp_dir("udp-ssrf");
    let cfg = test_config("udp-ssrf", dir.clone());
    let daemon_port = cfg.port;
    let (daemon, _rx) = Daemon::start(cfg).unwrap();

    // Real TCP listener on localhost that MUST NOT receive an outbound dial from Daemon.
    let probe_listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
    probe_listener.set_nonblocking(true).unwrap();
    let probe_port = probe_listener.local_addr().unwrap().port();

    let udp = UdpSocket::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
    let target = SocketAddr::from((Ipv4Addr::LOCALHOST, daemon_port));

    // Send spoofed identity datagrams targeting probe_port, port 0, port 22, and port 1716.
    for (idx, bad_port) in [probe_port, 0, 22, 80, 1716].into_iter().enumerate() {
        let id = format!("spoof0udp0ssrf0device0{:010}", idx);
        let pkt = identity_line(&id, "SSRF Peer", Some(bad_port));
        udp.send_to(pkt.as_bytes(), target).unwrap();
    }

    let deadline = Instant::now() + Duration::from_millis(400);
    while Instant::now() < deadline {
        match probe_listener.accept() {
            Ok((_s, from)) => {
                panic!("SSRF! Daemon dialed loopback TCP port {probe_port} from {from} after spoofed UDP");
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                std::thread::sleep(Duration::from_millis(20));
            }
            Err(e) => panic!("probe accept error: {e}"),
        }
    }
    assert!(daemon.linked().is_empty(), "spoofed UDP must not create any link");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn unbounded_incoming_tcp_connections_are_capped_and_permits_release() {
    let dir = temp_dir("conn-cap");
    let cfg = test_config("conn-cap", dir.clone());
    let port = cfg.port;
    let (daemon, rx) = Daemon::start(cfg).unwrap();

    let total = 44usize;
    let mut sockets = Vec::with_capacity(total);
    let mut accepted = 0usize;
    let mut rejected = 0usize;

    for i in 0..total {
        let id = format!("flood0conn0device0id00{:010}", i);
        let (s, reply) = connect_peer(port, &id, "Flooder");
        if reply.is_some() {
            accepted += 1;
            sockets.push(s);
        } else {
            rejected += 1;
        }
    }

    assert!(
        accepted <= 32,
        "incoming active links must be capped (<= 32), but {accepted} succeeded"
    );
    assert!(
        rejected >= total - 32,
        "excess connections must be rejected promptly, only {rejected} rejected"
    );
    assert!(daemon.linked().len() <= 32);

    // Close all held sockets and confirm permits are released cleanly so a fresh peer can link.
    drop(sockets);
    let wait_clear = Instant::now() + Duration::from_secs(3);
    while Instant::now() < wait_clear && !daemon.linked().is_empty() {
        std::thread::sleep(Duration::from_millis(25));
    }
    assert!(daemon.linked().is_empty(), "all closed links must unlink cleanly");

    let fresh_id = "fresh0peer0after0flood0000000001";
    let (_fresh_sock, reply) = connect_peer(port, fresh_id, "Legit Peer");
    assert!(reply.is_some(), "fresh peer must link after permits are released");
    assert!(
        wait_event(&rx, Duration::from_secs(3), |e| {
            matches!(e, Event::Linked { device, .. } if device.device_id == fresh_id)
        })
        .is_some(),
        "expected Linked event for fresh peer"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn share_fetch_rejects_privileged_port_oversize_and_concurrent_flood() {
    let dir = temp_dir("share-sec");
    let cfg = test_config("share-sec", dir.clone());
    let port = cfg.port;
    let (daemon, rx) = Daemon::start(cfg).unwrap();

    let peer_id = "share0sec0peer0device00000000001";
    let (mut sock, _) = connect_peer(port, peer_id, "Share Peer");
    pair_incoming_peer(&daemon, &rx, &mut sock, peer_id);

    // 1. Privileged payload ports (< 1024) and port 0 must be rejected immediately.
    for bad_port in [0u16, 22, 80, 1023] {
        let name = format!("priv_{bad_port}.bin");
        sock.write_all(
            plugins::share_file(&name, 16, bad_port, 100 + bad_port as i64)
                .to_line()
                .as_bytes(),
        )
        .unwrap();
        let ev = wait_event(&rx, Duration::from_secs(2), |e| {
            matches!(e, Event::ReceiveFailed { name: n, .. } if n == &name)
        })
        .unwrap_or_else(|| panic!("expected ReceiveFailed for privileged port {bad_port}"));
        if let Event::ReceiveFailed { reason, .. } = ev {
            assert!(
                reason.contains("port") || reason.contains("rejected"),
                "expected port rejection reason, got: {reason}"
            );
        }
    }

    // 2. Oversize payloadSize (e.g. 2 GiB) must be rejected before connecting to the payload port.
    let never_dial = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
    never_dial.set_nonblocking(true).unwrap();
    let never_port = never_dial.local_addr().unwrap().port();
    sock.write_all(
        plugins::share_file("huge.bin", 2u64 << 30, never_port, 200)
            .to_line()
            .as_bytes(),
    )
    .unwrap();
    wait_event(&rx, Duration::from_secs(2), |e| {
        matches!(e, Event::ReceiveFailed { name, .. } if name == "huge.bin")
    })
    .expect("oversize share must fail immediately");
    assert!(
        matches!(never_dial.accept(), Err(e) if e.kind() == std::io::ErrorKind::WouldBlock),
        "oversize share must be rejected BEFORE connecting to payload port"
    );

    // 3. Untrusted 64 MiB header followed by immediate EOF must NOT OOM and must clean up partial file.
    let eof_listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
    let eof_port = eof_listener.local_addr().unwrap().port();
    let eof_thread = std::thread::spawn(move || {
        if let Ok((mut s, _)) = eof_listener.accept() {
            let _ = s.write_all(b"partial123");
        }
    });
    sock.write_all(
        plugins::share_file("fake64m.bin", 64 << 20, eof_port, 201)
            .to_line()
            .as_bytes(),
    )
    .unwrap();
    wait_event(&rx, Duration::from_secs(3), |e| {
        matches!(e, Event::ReceiveFailed { name, .. } if name == "fake64m.bin")
    })
    .expect("truncated 64 MiB share must emit ReceiveFailed");
    let _ = eof_thread.join();
    assert!(
        !dir.join("received/fake64m.bin").exists(),
        "failed partial share must be cleaned up from received/"
    );

    // 4. Concurrent share flood must hit bounded transfer concurrency cap.
    let hold_listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
    hold_listener.set_nonblocking(true).unwrap();
    let hold_port = hold_listener.local_addr().unwrap().port();
    let stop_hold = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let stop_hold_t = stop_hold.clone();
    let holder = std::thread::spawn(move || {
        let mut held = Vec::new();
        while !stop_hold_t.load(Ordering::Relaxed) {
            match hold_listener.accept() {
                Ok((s, _)) => held.push(s),
                Err(_) => std::thread::sleep(Duration::from_millis(10)),
            }
        }
        drop(held);
    });

    for i in 0..14u64 {
        let name = format!("flood_{i}.bin");
        sock.write_all(
            plugins::share_file(&name, 1024, hold_port, 300 + i as i64)
                .to_line()
                .as_bytes(),
        )
        .unwrap();
    }

    let mut limit_rejects = 0usize;
    let deadline = Instant::now() + Duration::from_secs(2);
    while Instant::now() < deadline && limit_rejects < 4 {
        match rx.recv_timeout(Duration::from_millis(100)) {
            Ok(Event::ReceiveFailed { reason, .. }) if reason.contains("active transfers") => {
                limit_rejects += 1;
            }
            Ok(_) => {}
            Err(_) => {}
        }
    }
    stop_hold.store(true, Ordering::Relaxed);
    let _ = holder.join();
    assert!(
        limit_rejects >= 4,
        "concurrent share flood must hit transfer permit cap (got {limit_rejects} rejections)"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn free_name_exhaustion_never_overwrites_existing_file() {
    let dir = temp_dir("freename");
    let received = dir.join("received");
    std::fs::create_dir_all(&received).unwrap();
    let original = b"ORIGINAL_SACRED_CONTENT";
    std::fs::write(received.join("dup.txt"), original).unwrap();
    for n in 2..1000 {
        std::fs::write(received.join(format!("dup ({n}).txt")), b"").unwrap();
    }

    let cfg = test_config("freename", dir.clone());
    let port = cfg.port;
    let (daemon, rx) = Daemon::start(cfg).unwrap();

    let peer_id = "freename0peer0device000000000001";
    let (mut sock, _) = connect_peer(port, peer_id, "Name Peer");
    pair_incoming_peer(&daemon, &rx, &mut sock, peer_id);

    let payload = b"ATTACKER_OVERWRITE";
    let srv = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
    let srv_port = srv.local_addr().unwrap().port();
    let t = std::thread::spawn(move || {
        if let Ok((mut s, _)) = srv.accept() {
            let _ = s.write_all(payload);
        }
    });

    sock.write_all(
        plugins::share_file("dup.txt", payload.len() as u64, srv_port, 500)
            .to_line()
            .as_bytes(),
    )
    .unwrap();

    let ev = wait_event(&rx, Duration::from_secs(3), |e| {
        matches!(e, Event::ReceiveFailed { .. } | Event::Received { .. })
    })
    .expect("expected ReceiveFailed or Received");
    let _ = t.join();

    assert!(
        matches!(ev, Event::ReceiveFailed { .. }),
        "exhausted free_name MUST fail rather than overwrite first; got {ev:?}"
    );
    assert_eq!(
        std::fs::read(received.join("dup.txt")).unwrap(),
        original,
        "existing first file MUST NOT be silently overwritten"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn send_file_streams_rejects_non_regular_and_caps_concurrency() {
    let dir = temp_dir("send-file");
    let cfg = test_config("send-file", dir.clone());
    let port = cfg.port;
    let (daemon, rx) = Daemon::start(cfg).unwrap();

    let peer_id = "sendfile0peer0device000000000001";
    let (mut sock, _) = connect_peer(port, peer_id, "Send Peer");
    pair_incoming_peer(&daemon, &rx, &mut sock, peer_id);

    // 1. Directory must be rejected.
    assert!(
        daemon.send_file(peer_id, &dir).is_err(),
        "sending a directory must fail"
    );

    // 2. Multi-chunk file streams byte-for-byte cleanly.
    let big_path = dir.join("stream_test.bin");
    let expected: Vec<u8> = (0..(256 * 1024u32))
        .map(|i| (i.wrapping_mul(31) ^ (i >> 7)) as u8)
        .collect();
    std::fs::write(&big_path, &expected).unwrap();

    daemon.send_file(peer_id, &big_path).unwrap();
    let mut reader = BufReader::new(sock.try_clone().unwrap());
    let mut line = String::new();
    reader.read_line(&mut line).unwrap();
    let offer = Packet::parse(line.as_bytes()).unwrap();
    let fetch_port = offer.payload_port.expect("payload port");
    assert_eq!(offer.payload_size, Some(expected.len() as u64));

    let mut payload_sock =
        TcpStream::connect((Ipv4Addr::LOCALHOST, fetch_port)).unwrap();
    payload_sock
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    let mut got = Vec::new();
    payload_sock.read_to_end(&mut got).unwrap();
    drop(payload_sock);
    assert_eq!(got, expected, "streamed file bytes must match exactly");
    wait_event(&rx, Duration::from_secs(3), |e| {
        matches!(e, Event::Sent { bytes, .. } if *bytes == expected.len() as u64)
    })
    .expect("expected Event::Sent");

    // 3. Concurrency cap prevents unbounded send_file thread spawning.
    let small_path = dir.join("small.txt");
    std::fs::write(&small_path, b"hello").unwrap();
    let mut ok_count = 0usize;
    let mut err_count = 0usize;
    for _ in 0..14 {
        match daemon.send_file(peer_id, &small_path) {
            Ok(()) => ok_count += 1,
            Err(_) => err_count += 1,
        }
    }
    assert!(
        ok_count <= 8 && err_count >= 6,
        "send_file must enforce transfer permit cap (ok={ok_count}, err={err_count})"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn idle_unpaired_link_times_out_and_releases_permit() {
    let dir = temp_dir("idle-timeout");
    let cfg = test_config("idle-timeout", dir.clone());
    let port = cfg.port;
    let limits = Limits {
        max_links: 1,
        io_timeout: Duration::from_millis(80),
        unpaired_idle_timeout: Duration::from_millis(250),
        paired_idle_timeout: Duration::from_secs(5),
        ..Limits::default()
    };
    let (daemon, rx) = Daemon::start_with_limits(cfg, limits).unwrap();

    // Connect an unpaired peer that stays completely silent after sending identity.
    let sleeper_id = "sleeper0idle0peer0device00000001";
    let (mut sleeper_sock, reply) = connect_peer(port, sleeper_id, "Silent Camper");
    assert!(reply.is_some());
    wait_event(&rx, Duration::from_secs(2), |e| {
        matches!(e, Event::Linked { device, .. } if device.device_id == sleeper_id)
    })
    .expect("sleeper should link");

    // Because `set_read_timeout(None)` is gone, the silent unpaired link must time out and unlink.
    wait_event(&rx, Duration::from_secs(2), |e| {
        matches!(e, Event::Unlinked { device_id } if device_id == sleeper_id)
    })
    .expect("silent unpaired peer must time out and emit Event::Unlinked");

    let mut probe = [0u8; 16];
    let _ = sleeper_sock.set_read_timeout(Some(Duration::from_millis(500)));
    assert_eq!(
        sleeper_sock.read(&mut probe).unwrap_or(0),
        0,
        "timed-out peer socket must be closed"
    );

    // The single link permit (max_links = 1) must be freed so a new peer can connect cleanly.
    let next_id = "fresh0after0timeout0peer00000001";
    let (_next_sock, next_reply) = connect_peer(port, next_id, "Fresh Peer");
    assert!(next_reply.is_some(), "link permit must be released after idle timeout");
    assert!(
        wait_event(&rx, Duration::from_secs(2), |e| {
            matches!(e, Event::Linked { device, .. } if device.device_id == next_id)
        })
        .is_some()
    );
    assert_eq!(daemon.linked().len(), 1);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn slowloris_incomplete_handshake_times_out_and_releases_permit() {
    let dir = temp_dir("slowloris");
    let cfg = test_config("slowloris", dir.clone());
    let port = cfg.port;
    let limits = Limits {
        max_links: 1,
        handshake_timeout: Duration::from_millis(250),
        io_timeout: Duration::from_millis(80),
        ..Limits::default()
    };
    let (_daemon, rx) = Daemon::start_with_limits(cfg, limits).unwrap();

    let mut slow = TcpStream::connect((Ipv4Addr::LOCALHOST, port)).unwrap();
    slow.set_read_timeout(Some(Duration::from_millis(100))).unwrap();
    slow.set_write_timeout(Some(Duration::from_millis(100))).unwrap();

    // Trickle 1 byte every 50ms without newline; total handshake deadline must still close it.
    let start = Instant::now();
    let mut closed = false;
    while start.elapsed() < Duration::from_secs(2) {
        if slow.write_all(b"{").is_err() {
            closed = true;
            break;
        }
        let mut buf = [0u8; 8];
        match slow.read(&mut buf) {
            Ok(0) => {
                closed = true;
                break;
            }
            Err(e) if !matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut) => {
                closed = true;
                break;
            }
            _ => std::thread::sleep(Duration::from_millis(50)),
        }
    }
    assert!(closed, "slowloris partial handshake must be closed by total handshake deadline");

    // Permit must be released so a real peer can immediately connect.
    let legit_id = "legit0after0slowloris00000000001";
    let (_sock, reply) = connect_peer(port, legit_id, "Legit Peer");
    assert!(reply.is_some(), "permit must be released after slowloris timeout");
    assert!(wait_event(&rx, Duration::from_secs(2), |e| {
        matches!(e, Event::Linked { device, .. } if device.device_id == legit_id)
    })
    .is_some());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn malformed_packet_flood_disconnects_peer() {
    let dir = temp_dir("malformed");
    let cfg = test_config("malformed", dir.clone());
    let port = cfg.port;
    let (_daemon, rx) = Daemon::start(cfg).unwrap();

    let peer_id = "badjson0flood0peer0device0000001";
    let (mut sock, reply) = connect_peer(port, peer_id, "Bad JSON Peer");
    assert!(reply.is_some());
    wait_event(&rx, Duration::from_secs(2), |e| {
        matches!(e, Event::Linked { device, .. } if device.device_id == peer_id)
    })
    .expect("peer should link");

    for _ in 0..12 {
        let _ = sock.write_all(b"not-valid-json\n");
    }

    wait_event(&rx, Duration::from_secs(2), |e| {
        matches!(e, Event::Unlinked { device_id } if device_id == peer_id)
    })
    .expect("peer flooding malformed lines must be disconnected");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn concurrent_same_name_shares_and_racing_duplicate_links_are_safe() {
    let dir = temp_dir("concurrent");
    let cfg = test_config("concurrent", dir.clone());
    let port = cfg.port;
    let (daemon, rx) = Daemon::start(cfg).unwrap();

    // 1. 8 concurrent racing links asserting the same device_id: at most 1 wins, zero eviction.
    let race_id = "racedup0peer0device0id0000000001";
    let barrier = std::sync::Arc::new(std::sync::Barrier::new(8));
    let mut handles = Vec::new();
    for i in 0..8 {
        let b = barrier.clone();
        handles.push(std::thread::spawn(move || {
            b.wait();
            connect_peer(port, race_id, &format!("Racer-{i}"))
        }));
    }
    let mut live_sockets = Vec::new();
    for h in handles {
        let (s, reply) = h.join().unwrap();
        if reply.is_some() {
            live_sockets.push(s);
        }
    }
    // Wait for Linked event; even if two raced past pre-check, Entry::Occupied rejects extras so
    // only one Linked event is emitted and daemon.linked() has exactly 1 entry.
    wait_event(&rx, Duration::from_secs(2), |e| {
        matches!(e, Event::Linked { device, .. } if device.device_id == race_id)
    })
    .expect("one racing peer must link");
    std::thread::sleep(Duration::from_millis(150));
    assert_eq!(daemon.linked().len(), 1, "at most one link may be registered for race_id");
    drop(live_sockets);
    let wait_clear = Instant::now() + Duration::from_secs(2);
    while Instant::now() < wait_clear && !daemon.linked().is_empty() {
        std::thread::sleep(Duration::from_millis(20));
    }

    // 2. Concurrent same-name file shares + 2 MiB streaming share produce distinct intact files.
    let peer_id = "stream0share0peer0device00000001";
    let (mut sock, _) = connect_peer(port, peer_id, "Stream Peer");
    pair_incoming_peer(&daemon, &rx, &mut sock, peer_id);

    let payloads: Vec<Vec<u8>> = vec![
        vec![0x11u8; 64 * 1024],
        vec![0x22u8; 64 * 1024],
        vec![0x33u8; 64 * 1024],
        (0..(2 * 1024 * 1024u32)).map(|i| (i.wrapping_mul(17) >> 3) as u8).collect(),
    ];

    let mut srv_threads = Vec::new();
    for (idx, data) in payloads.iter().enumerate() {
        let srv = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let srv_port = srv.local_addr().unwrap().port();
        let bytes = data.clone();
        srv_threads.push(std::thread::spawn(move || {
            if let Ok((mut s, _)) = srv.accept() {
                let _ = s.write_all(&bytes);
            }
        }));
        sock.write_all(
            plugins::share_file("race.bin", data.len() as u64, srv_port, 900 + idx as i64)
                .to_line()
                .as_bytes(),
        )
        .unwrap();
    }

    let mut received_paths = Vec::new();
    let deadline = Instant::now() + Duration::from_secs(10);
    while received_paths.len() < payloads.len() && Instant::now() < deadline {
        if let Some(Event::Received { path, .. }) = wait_event(&rx, Duration::from_secs(3), |e| {
            matches!(e, Event::Received { .. } | Event::ReceiveFailed { .. })
        }) {
            received_paths.push(path);
        }
    }
    for t in srv_threads {
        let _ = t.join();
    }

    assert_eq!(
        received_paths.len(),
        payloads.len(),
        "all 4 concurrent same-name shares must succeed"
    );
    let unique_paths: std::collections::HashSet<_> = received_paths.iter().collect();
    assert_eq!(unique_paths.len(), payloads.len(), "every share must get a unique path");

    let mut got_contents: Vec<Vec<u8>> = received_paths
        .iter()
        .map(|p| std::fs::read(p).unwrap())
        .collect();
    let mut expected_contents = payloads;
    got_contents.sort();
    expected_contents.sort();
    assert_eq!(got_contents, expected_contents, "zero clobber or corruption across concurrent shares");

    let _ = std::fs::remove_dir_all(&dir);
}
