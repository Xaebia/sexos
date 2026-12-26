use super::*;
use crate::authorized;
use crate::{Auth, Client, Event, Run};
use std::{boxed::Box, format, io::{Read, Write}, net::TcpListener, process::{Command, Stdio}, string::ToString, time::Duration, vec};

fn rng(seed: u64) -> Box<dyn FnMut(&mut [u8])> { let mut n = seed | 1; Box::new(move |b: &mut [u8]| for x in b { n ^= n << 13; n ^= n >> 7; n ^= n << 17; *x = n as u8; }) }
fn user_key() -> Ed25519 { Ed25519::from_seed([0x51; 32]) }
fn config(classic: bool) -> Config {
    let line = format!("caps=\"cap://sexfiles/zima/backups?ops=rw\" {} test", user_key().authorized_line());
    let (authorized, errors) = authorized::parse(&line);
    assert!(errors.is_empty());
    Config { host_key: Ed25519::from_seed([0x42; 32]), authorized, allow_classic_kex: classic, banner: None }
}

/// What a test server does with a session: `echo` answers exec with the command,
/// `cat` returns stdin until EOF.
fn serve_events(s: &mut Server, seen: &mut Vec<ServerEvent>) {
    while let Some(e) = s.event() {
        match &e {
            ServerEvent::Exec { channel, command } if command == b"cat" => { let _ = channel; }
            ServerEvent::Exec { channel, command } => { let msg = format!("sexgate ran: {}\n", String::from_utf8_lossy(command)); s.send(*channel, msg.as_bytes()); s.exit(*channel, 0); }
            ServerEvent::Shell { channel } => s.send(*channel, b"welcome to Qlue\r\n"),
            ServerEvent::Data { channel, bytes } => { let b = bytes.clone(); s.send(*channel, &b); }
            ServerEvent::Eof { channel } => { s.exit(*channel, 0); }
            _ => {}
        }
        seen.push(e);
    }
}

/// Runs a client and a server against each other in memory.
fn pump(c: &mut Client, s: &mut Server, input: &[u8]) -> (Vec<u8>, Option<u32>, Vec<ServerEvent>, Result<(), Error>) {
    let (mut out, mut status, mut seen) = (Vec::new(), None, Vec::new());
    let mut sent = false;
    for _ in 0..10_000 {
        let to_s = c.output();
        if !to_s.is_empty() { if let Err(e) = s.receive(&to_s) { return (out, status, seen, Err(e)); } }
        serve_events(s, &mut seen);
        // `exit` waits for held output: retry until it goes.
        for ch in 0..4 { if s.pending(ch) > 0 { s.send(ch, b""); } }
        let to_c = s.output();
        if !to_c.is_empty() { if let Err(e) = c.receive(&to_c) { return (out, status, seen, Err(e)); } }
        while let Some(e) = c.event() {
            match e {
                Event::HostKey { .. } => c.accept_host_key().unwrap(),
                Event::SessionOpen if !input.is_empty() && !sent => { sent = true; c.send(input); c.eof(); }
                Event::Data { bytes, .. } => out.extend(bytes),
                Event::ExitStatus(x) => status = Some(x),
                _ => {}
            }
        }
        if c.closed() || (to_s.is_empty() && to_c.is_empty() && c.output().is_empty()) && sent == !input.is_empty() && status.is_some() { break; }
    }
    (out, status, seen, Ok(()))
}

#[test]
fn our_client_logs_in_with_post_quantum_kex_and_runs_a_command() {
    let mut s = Server::new(config(false), rng(1));
    let mut c = Client::new("andreas", vec![Auth::Ed25519(user_key())], Some(Run::Exec("uptime".into())), rng(2));
    let (out, status, seen, r) = pump(&mut c, &mut s, b"");
    r.unwrap();
    assert_eq!(out, b"sexgate ran: uptime\n");
    assert_eq!(status, Some(0));
    assert!(seen.contains(&ServerEvent::Authenticated { user: "andreas".into(), key: 0 }));
    assert_eq!(s.authorized_key().unwrap().caps, ["cap://sexfiles/zima/backups?ops=rw"]);
    assert_eq!(s.client_version(), crate::VERSION);
}

#[test]
fn large_input_flows_through_both_windows() {
    let mut s = Server::new(config(false), rng(3));
    let mut c = Client::new("a", vec![Auth::Ed25519(user_key())], Some(Run::Exec("cat".into())), rng(4));
    let input: Vec<u8> = (0..5u32 << 20).map(|i| (i * 7 + i / 251) as u8).collect();
    let (out, status, _, r) = pump(&mut c, &mut s, &input);
    r.unwrap();
    assert_eq!(out.len(), input.len());
    assert!(out == input);
    assert_eq!(status, Some(0));
}

#[test]
fn unknown_keys_are_refused() {
    let mut s = Server::new(config(false), rng(5));
    let stranger = Ed25519::from_seed([9; 32]);
    let mut c = Client::new("a", vec![Auth::Ed25519(stranger), Auth::Password("hunter2".into())], Some(Run::Exec("id".into())), rng(6));
    let (_, _, seen, r) = pump(&mut c, &mut s, b"");
    assert_eq!(r, Err(Error::AuthFailed));
    assert!(!seen.iter().any(|e| matches!(e, ServerEvent::Authenticated { .. })));
}

/// A client offering only classic curve25519 gets a clear goodbye unless the
/// server allows it.
#[test]
fn classic_only_clients_need_the_opt_in() {
    let kexinit = |kex: &str| {
        let mut w = Writer::new();
        w.byte(20).raw(&[0; 16]).string(kex.as_bytes()).string(b"ssh-ed25519").string(b"aes256-gcm@openssh.com").string(b"aes256-gcm@openssh.com")
            .string(b"hmac-sha2-256").string(b"hmac-sha2-256").string(b"none").string(b"none").string(b"").string(b"").byte(0).u32(0);
        let p = w.finish();
        let mut pad = 8 - (5 + p.len()) % 8;
        if pad < 4 { pad += 8; }
        let mut pkt = ((1 + p.len() + pad) as u32).to_be_bytes().to_vec();
        pkt.push(pad as u8);
        pkt.extend_from_slice(&p);
        pkt.extend(vec![0u8; pad]);
        pkt
    };
    for (classic, ok) in [(false, false), (true, true)] {
        let mut s = Server::new(config(classic), rng(7));
        let mut bytes = b"SSH-2.0-OldClient\r\n".to_vec();
        bytes.extend(kexinit("curve25519-sha256,kex-strict-c-v00@openssh.com"));
        assert_eq!(s.receive(&bytes).is_ok(), ok);
        assert_eq!(s.closed(), !ok);
    }
}

#[test]
fn garbage_is_refused_without_panicking() {
    for junk in [&b"GET / HTTP/1.1\r\n\r\n"[..], &[0xffu8; 400][..], b"SSH-2.0-x\r\n\x00\x00\x00\x00", b"SSH-2.0-x\r\n\xff\xff\xff\xff\x00"] {
        let mut s = Server::new(config(false), rng(8));
        let _ = s.receive(junk);
    }
    let mut r = rng(9);
    for round in 0..200 {
        let mut s = Server::new(config(true), rng(round));
        let mut b = vec![0u8; 64 + round as usize * 7];
        r(&mut b);
        let mut bytes = b"SSH-2.0-fuzz\r\n".to_vec();
        bytes.extend(b);
        let _ = s.receive(&bytes);
    }
}

// ---- Real OpenSSH client (skipped when `ssh` is not installed) ----

fn openssh_kex() -> Option<&'static str> {
    let out = Command::new("ssh").args(["-Q", "kex"]).output().ok()?;
    let list = String::from_utf8_lossy(&out.stdout);
    Some(if list.lines().any(|l| l == "mlkem768x25519-sha256") { "mlkem768x25519-sha256" } else { "curve25519-sha256" })
}

/// Serves one TCP connection with the test behaviour above.
fn serve_tcp(listener: TcpListener, classic: bool) -> std::thread::JoinHandle<Vec<ServerEvent>> {
    std::thread::spawn(move || {
        let (mut sock, _) = listener.accept().unwrap();
        sock.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
        let mut s = Server::new(config(classic), rng(11));
        let mut seen = Vec::new();
        let mut buf = vec![0u8; 65536];
        loop {
            let o = s.output();
            if !o.is_empty() && sock.write_all(&o).is_err() { break; }
            if s.closed() { break; }
            let n = match sock.read(&mut buf) { Ok(0) | Err(_) => break, Ok(n) => n };
            if s.receive(&buf[..n]).is_err() { let o = s.output(); let _ = sock.write_all(&o); break; }
            serve_events(&mut s, &mut seen);
        }
        seen
    })
}

fn ssh_cmd(dir: &std::path::Path, port: u16, kex: &str) -> Command {
    let host = Ed25519::from_seed([0x42; 32]);
    std::fs::write(dir.join("known_hosts"), format!("[127.0.0.1]:{port} {}\n", host.authorized_line())).unwrap();
    let key = dir.join("id_ed25519");
    std::fs::write(&key, user_key().to_openssh(0x1234_5678)).unwrap();
    #[cfg(unix)]
    { use std::os::unix::fs::PermissionsExt; std::fs::set_permissions(&key, std::fs::Permissions::from_mode(0o600)).unwrap(); }
    let mut c = Command::new("ssh");
    c.args(["-F", "/dev/null", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "IdentitiesOnly=yes", "-o", "ConnectTimeout=10"])
        .arg("-o").arg(format!("UserKnownHostsFile={}", dir.join("known_hosts").display()))
        .arg("-o").arg(format!("KexAlgorithms={kex}"))
        .arg("-i").arg(&key).arg("-p").arg(port.to_string()).arg("andreas@127.0.0.1");
    c
}

#[test]
fn openssh_client_runs_a_command_and_streams_stdin() {
    let Some(kex) = openssh_kex() else { std::eprintln!("ssh not installed: skipped"); return };
    let classic = kex != "mlkem768x25519-sha256";
    let dir = std::env::temp_dir().join(format!("sexgate-ssh-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();

    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = l.local_addr().unwrap().port();
    let server = serve_tcp(l, classic);
    let out = ssh_cmd(&dir, port, kex).arg("echo hello").stderr(Stdio::piped()).output().unwrap();
    let seen = server.join().unwrap();
    assert!(out.status.success(), "ssh failed: {}", String::from_utf8_lossy(&out.stderr));
    assert_eq!(String::from_utf8_lossy(&out.stdout), "sexgate ran: echo hello\n");
    assert!(seen.contains(&ServerEvent::Authenticated { user: "andreas".into(), key: 0 }));

    // stdin to `cat` and back, with agent forwarding asked for (and refused).
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = l.local_addr().unwrap().port();
    let server = serve_tcp(l, classic);
    let mut child = ssh_cmd(&dir, port, kex).arg("-A").arg("cat").stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
    let data: Vec<u8> = (0..300_000u32).map(|i| b'a' + (i % 26) as u8).collect();
    let mut stdin = child.stdin.take().unwrap();
    let d2 = data.clone();
    let writer = std::thread::spawn(move || { stdin.write_all(&d2).unwrap(); });
    let out = child.wait_with_output().unwrap();
    writer.join().unwrap();
    server.join().unwrap();
    assert!(out.status.success(), "ssh cat failed: {}", String::from_utf8_lossy(&out.stderr));
    assert!(out.stdout == data, "cat returned {} of {} bytes", out.stdout.len(), data.len());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn agent_auth_collar_lock_strict_known_hosts_and_pty_resize_round_trip() {
    use crate::known_hosts::{check_host_key, format_openssh_entry, HostKeyCheck, StrictHostKeyMode};
    use crate::ssh_agent::{AgentMsg, CollarSignPrompt, KeyConstraint, SshAgent};
    use std::cell::RefCell;
    use std::rc::Rc;

    // 1. Unlocked SshAgent with ConfirmCollar approved authenticates end-to-end.
    let seed = [0x51; 32];
    let agent = Rc::new(RefCell::new(SshAgent::new()));
    let pub_blob = agent
        .borrow_mut()
        .add_ed25519_seed(seed, "dev@x17", &[KeyConstraint::LifetimeSecs(3600), KeyConstraint::ConfirmCollar], 100)
        .unwrap();
    let approved = Rc::new(RefCell::new(0usize));
    let agent_c = agent.clone();
    let approved_c = approved.clone();
    let mut s = Server::new(config(false), rng(101));
    let mut c = Client::new(
        "andreas",
        vec![Auth::Agent {
            public_blob: pub_blob.clone(),
            sign: Box::new(move |data: &[u8]| {
                agent_c.borrow_mut().sign_wire(&pub_blob, data, 150, &mut |_p: &CollarSignPrompt<'_>| {
                    *approved_c.borrow_mut() += 1;
                    true
                })
            }),
        }],
        Some(Run::Shell { term: "xterm-256color".into(), cols: 80, rows: 24 }),
        rng(102),
    );
    let mut seen = Vec::new();
    let mut resized = false;
    for _ in 0..500 {
        let to_s = c.output();
        if !to_s.is_empty() { s.receive(&to_s).unwrap(); }
        serve_events(&mut s, &mut seen);
        let to_c = s.output();
        if !to_c.is_empty() { c.receive(&to_c).unwrap(); }
        while let Some(e) = c.event() {
            match e {
                Event::HostKey { algorithm, blob, .. } => {
                    // Verify strict known_hosts matches server's real ssh-ed25519 host key.
                    let known = format_openssh_entry("x17.local", 22, "ssh-ed25519", &config(false).host_key.public_blob());
                    assert_eq!(check_host_key(&known, "x17.local", 22, &algorithm, &blob, StrictHostKeyMode::Strict), HostKeyCheck::Trusted);
                    c.accept_host_key().unwrap();
                }
                Event::SessionOpen if !resized => {
                    resized = true;
                    c.resize(132, 50);
                    c.resize(132, 50); // duplicate suppressed
                    c.resize(0, 0);     // clamped to (1, 1)
                }
                _ => {}
            }
        }
        if seen.iter().filter(|e| matches!(e, ServerEvent::WindowChange { .. })).count() >= 2 { break; }
    }
    assert_eq!(*approved.borrow(), 1);
    assert!(seen.contains(&ServerEvent::Pty { channel: 0, term: "xterm-256color".into(), cols: 80, rows: 24 }));
    assert_eq!(
        seen.iter().filter_map(|e| match e { ServerEvent::WindowChange { cols, rows, .. } => Some((*cols, *rows)), _ => None }).collect::<Vec<_>>(),
        vec![(132, 50), (1, 1)]
    );

    // 2. Locked agent refuses signing -> AuthFailed (fail-closed).
    let locked_blob = agent.borrow_mut().list_identities(150)[0].key_blob.clone();
    agent.borrow_mut().handle_message(AgentMsg::Lock { passphrase: b"pw".to_vec() }, 150, &mut crate::ssh_agent::DenyAllCollar);
    let agent_l = agent.clone();
    let lb = locked_blob.clone();
    let mut s2 = Server::new(config(false), rng(103));
    let mut c2 = Client::new(
        "andreas",
        vec![Auth::Agent {
            public_blob: lb.clone(),
            sign: Box::new(move |data: &[u8]| agent_l.borrow_mut().sign_wire(&lb, data, 150, &mut crate::ssh_agent::AllowAllCollar)),
        }],
        Some(Run::Exec("id".into())),
        rng(104),
    );
    let (_, _, seen2, res2) = pump(&mut c2, &mut s2, b"");
    assert_eq!(res2, Err(Error::AuthFailed));
    assert!(!seen2.iter().any(|e| matches!(e, ServerEvent::Authenticated { .. })));

    // 3. Expired key fails closed even when agent is unlocked.
    let agent_e = Rc::new(RefCell::new(SshAgent::new()));
    let exp_blob = agent_e.borrow_mut().add_ed25519_seed(seed, "exp", &[KeyConstraint::LifetimeSecs(10)], 100).unwrap();
    let eb = exp_blob.clone();
    let mut s3 = Server::new(config(false), rng(105));
    let mut c3 = Client::new(
        "andreas",
        vec![Auth::Agent {
            public_blob: eb.clone(),
            sign: Box::new(move |data: &[u8]| agent_e.borrow_mut().sign_wire(&eb, data, 200, &mut crate::ssh_agent::AllowAllCollar)),
        }],
        Some(Run::Exec("id".into())),
        rng(106),
    );
    let (_, _, _, res3) = pump(&mut c3, &mut s3, b"");
    assert_eq!(res3, Err(Error::AuthFailed));

    // 4. Mismatched host key in known_hosts triggers reject_host_key() fail-closed.
    let wrong_known = format_openssh_entry("x17.local", 22, "ssh-ed25519", &Ed25519::from_seed([0x99; 32]).public_blob());
    let mut s4 = Server::new(config(false), rng(107));
    let mut c4 = Client::new("andreas", vec![Auth::Ed25519(user_key())], Some(Run::Exec("id".into())), rng(108));
    let mut rejected = None;
    for _ in 0..50 {
        let to_s = c4.output();
        if !to_s.is_empty() { s4.receive(&to_s).unwrap(); }
        let to_c = s4.output();
        if !to_c.is_empty() { c4.receive(&to_c).unwrap(); }
        if let Some(Event::HostKey { algorithm, blob, .. }) = c4.event() {
            let chk = check_host_key(&wrong_known, "x17.local", 22, &algorithm, &blob, StrictHostKeyMode::AcceptNew);
            assert!(matches!(chk, HostKeyCheck::Mismatch { .. }));
            rejected = Some(c4.reject_host_key());
            break;
        }
    }
    assert_eq!(rejected, Some(Error::HostKeyRejected));
    assert!(c4.closed());
}

// ---- Messages slipped into the unencrypted part of the connection ----

/// One packet as anyone on the path can write it before the first NEWKEYS.
fn clear(payload: &[u8]) -> Vec<u8> {
    let mut pad = 8 - (5 + payload.len()) % 8;
    if pad < 4 { pad += 8; }
    let mut pkt = ((1 + payload.len() + pad) as u32).to_be_bytes().to_vec();
    pkt.push(pad as u8);
    pkt.extend_from_slice(payload);
    pkt.extend(vec![0u8; pad]);
    pkt
}
/// Splits off the first line (the version) and the first packet of clear output.
fn version_and_packet(out: &[u8]) -> (Vec<u8>, Vec<u8>) {
    let line = out.iter().position(|b| *b == b'\n').unwrap() + 1;
    (out[..line].to_vec(), out[line..].to_vec())
}
fn first_packet(b: &[u8]) -> usize { 4 + u32::from_be_bytes(b[..4].try_into().unwrap()) as usize }
fn client(seed: u64) -> Client { Client::new("andreas", vec![Auth::Password("hunter2".into())], Some(Run::Exec("secret-command".into())), rng(seed)) }
fn message(kind: u8, text: &[u8]) -> Vec<u8> { let mut w = Writer::new(); w.byte(kind).string(text); w.finish() }
/// A KEXINIT without the strict KEX marker.
fn lax_kexinit() -> Vec<u8> {
    let mut w = Writer::new();
    w.byte(20).raw(&[0; 16]).string(b"mlkem768x25519-sha256").string(b"ssh-ed25519").string(b"aes256-gcm@openssh.com").string(b"aes256-gcm@openssh.com")
        .string(b"hmac-sha2-256").string(b"hmac-sha2-256").string(b"none").string(b"none").string(b"").string(b"").byte(0).u32(0);
    w.finish()
}

/// A server (or anyone in between) that says "you are logged in" in the clear must not
/// get the command, let alone run the session without a host key ever being checked.
#[test]
fn the_client_takes_no_login_or_channel_message_in_the_clear() {
    let mut open = Writer::new();
    open.byte(91).u32(0).u32(0).u32(1 << 20).u32(32768);
    let open = open.finish();
    for with_kexinit in [false, true] {
        for forged in [message(6, b"ssh-userauth"), vec![51], vec![52], message(53, b"hello"), open.clone(), message(94, b"x"), vec![7, 0, 0, 0, 0]] {
            let mut c = client(20);
            let mut b = b"SSH-2.0-Evil\r\n".to_vec();
            if with_kexinit { b.extend(clear(&lax_kexinit())); }
            b.extend(clear(&forged));
            assert_eq!(c.receive(&b), Err(Error::Protocol), "message {} kexinit {with_kexinit}", forged[0]);
            assert!(c.event().is_none());
            assert!(!c.output().windows(14).any(|w| w == b"secret-command"));
        }
    }
}

#[test]
fn nothing_but_newkeys_follows_the_key_exchange() {
    // To the client: a forged login right after the server's genuine KEX reply.
    let (mut s, mut c) = (Server::new(config(false), rng(21)), client(22));
    s.receive(&c.output()).unwrap();
    c.receive(&s.output()).unwrap();
    s.receive(&c.output()).unwrap();
    let reply = s.output();
    let end = first_packet(&reply);
    c.receive(&reply[..end]).unwrap();
    assert!(matches!(c.event(), Some(Event::HostKey { .. })));
    c.receive(&clear(&[52])).unwrap(); // Held until the host key is accepted.
    assert_eq!(c.accept_host_key(), Err(Error::Protocol));
    assert!(c.event().is_none());

    // To the server: service and login requests, IGNORE (it is strict) and a second
    // exchange, all before the client's NEWKEYS.
    for forged in [message(5, b"ssh-userauth"), message(50, b"andreas"), message(2, b""), message(90, b"session"), lax_kexinit(), message(30, &[0; 32])] {
        let (mut s, mut c) = (Server::new(config(false), rng(23)), client(24));
        s.receive(&c.output()).unwrap();
        c.receive(&s.output()).unwrap();
        s.receive(&c.output()).unwrap();
        assert_eq!(s.receive(&clear(&forged)), Err(Error::Protocol), "message {}", forged[0]);
        assert!(s.closed());
        assert_eq!(s.event(), Some(ServerEvent::Disconnected));
    }
}

/// Terrapin: with strict KEX agreed, a packet put in front of the KEXINIT is fatal.
#[test]
fn strict_kex_wants_kexinit_first() {
    let ignore = clear(&message(2, b""));
    let (version, kexinit) = version_and_packet(&client(25).output());
    let mut s = Server::new(config(false), rng(26));
    assert_eq!(s.receive(&[&version[..], &ignore, &kexinit].concat()), Err(Error::Protocol));
    let (version, kexinit) = version_and_packet(&Server::new(config(false), rng(27)).output());
    assert_eq!(client(28).receive(&[&version[..], &ignore, &kexinit].concat()), Err(Error::Protocol));
    // A peer without strict KEX may still do it (RFC 4253 section 11.2).
    let mut s = Server::new(config(false), rng(29));
    s.receive(&[&b"SSH-2.0-Old\r\n"[..], &ignore, &clear(&lax_kexinit())].concat()).unwrap();
}
