// SPDX-License-Identifier: GPL-3.0-only
//! `ssh`: log in to another machine. `run +net ssh [-p PORT] [-i KEY] USER@HOST [COMMAND]`
//! runs COMMAND there, or opens a shell whose lines are typed into this window.
//!
//! The first run makes this program's own key (`id_ed25519`, an OpenSSH file in its
//! folder) and prints the line to add to the server's `authorized_keys`. Host keys are
//! remembered in `known_hosts` the first time (trust on first use); a changed key is
//! refused. `--password` reads a password line instead of using the key.
//!
//! In a Spindle pane (`ssh USER@HOST` typed there) the remote shell gets a real PTY:
//! `xterm-256color` at the pane's size, keys sent as they are typed (Ctrl+C included,
//! for the remote side), and every resize of the pane passed on.
use sex_ssh::known_hosts::{check_host_key, HostKeyCheck, StrictHostKeyMode};
use sex_ssh::ssh_agent::{CollarConsent, CollarSignPrompt, DenyAllCollar, KeyConstraint, SshAgent};
use sex_ssh::{keys::Ed25519, Auth, Client, Event, Run};
use sha2::{Digest, Sha256};
use std::cell::RefCell;
use std::io::{BufRead, Read, Write};
use std::net::TcpStream;
use std::rc::Rc;
use std::sync::mpsc;
use std::time::{Duration, Instant};

use sex_std as _;

fn record(s: &str) { sex_std::record(s); }

/// Key material: the CPU's hardware generator, hashed with a counter. Without one
/// there is nothing safe to make keys from, so the program refuses to run.
fn random() -> Option<Box<dyn FnMut(&mut [u8])>> {
    if core::arch::x86_64::__cpuid(1).ecx & (1 << 30) == 0 { return None; }
    let mut pool = [0u8; 32];
    getrandom(&mut pool);
    let mut n = 0u64;
    Some(Box::new(move |out: &mut [u8]| {
        for chunk in out.chunks_mut(32) {
            let mut fresh = [0u8; 32];
            getrandom(&mut fresh);
            n += 1;
            let block: [u8; 32] = Sha256::new().chain_update(pool).chain_update(fresh).chain_update(n.to_le_bytes()).finalize().into();
            chunk.copy_from_slice(&block[..chunk.len()]);
            pool = Sha256::digest(block).into();
        }
    }))
}
fn getrandom(out: &mut [u8]) {
    for chunk in out.chunks_mut(8) {
        let mut v = 0u64;
        // SAFETY: RDRAND exists (checked above); retried as Intel advises.
        for _ in 0..10 { if unsafe { core::arch::x86_64::_rdrand64_step(&mut v) } == 1 { break; } }
        chunk.copy_from_slice(&v.to_le_bytes()[..chunk.len()]);
    }
}

struct PromptCollar {
    interactive: bool,
}

impl CollarConsent for PromptCollar {
    fn confirm_sign(&mut self, prompt: &CollarSignPrompt<'_>) -> bool {
        if !self.interactive {
            println!("ssh: agent sign refused (non-interactive session has no Collar consent)");
            record("[ssh.agent.denied] non_interactive=1");
            return false;
        }
        print!(
            "ssh-agent: approve signing with {} ({}, {} bytes)? [y/N]: ",
            prompt.fingerprint, prompt.comment, prompt.data_len
        );
        let _ = std::io::stdout().flush();
        let mut ans = String::new();
        let was_raw = sex_std::terminal::set_raw(false);
        let read_ok = std::io::stdin().read_line(&mut ans).is_ok();
        if was_raw { let _ = sex_std::terminal::set_raw(true); }
        if !read_ok {
            return false;
        }
        let ok = matches!(ans.trim().to_ascii_lowercase().as_str(), "y" | "yes");
        record(&format!("[ssh.agent.consent] approved={}", ok as u8));
        ok
    }
}

fn usage() -> ! {
    println!("usage: ssh [-p PORT] [-i KEY] [-o StrictHostKeyChecking=yes|accept-new] [-o UserKnownHostsFile=PATH] [--strict-host-key] [--known-hosts PATH] [-A|--agent] [--password] [--] USER@HOST [COMMAND]");
    std::process::exit(2)
}
fn finish_early(code: i32) -> ! { let _ = std::io::stdout().flush(); std::process::exit(code) }

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (mut port, mut key_file, mut password, mut target, mut command) = (22u16, "id_ed25519".to_string(), false, None, Vec::new());
    let mut known_hosts_file = "known_hosts".to_string();
    let mut host_key_mode = StrictHostKeyMode::AcceptNew;
    let mut use_agent = false;
    let mut after_sep = false;
    let mut it = args.into_iter();
    while let Some(a) = it.next() {
        if !after_sep && target.is_none() {
            match a.as_str() {
                "--" => { after_sep = true; continue; }
                "-p" => {
                    port = it
                        .next()
                        .and_then(|p| p.parse::<u16>().ok())
                        .filter(|&p| p != 0)
                        .unwrap_or_else(|| usage());
                    continue;
                }
                "-i" => { key_file = it.next().unwrap_or_else(|| usage()); continue; }
                "--known-hosts" => { known_hosts_file = it.next().unwrap_or_else(|| usage()); continue; }
                "--strict-host-key" => { host_key_mode = StrictHostKeyMode::Strict; continue; }
                "-A" | "--agent" => { use_agent = true; continue; }
                "--password" => { password = true; continue; }
                "-o" => {
                    let opt = it.next().unwrap_or_else(|| usage());
                    if let Some(val) = opt.strip_prefix("StrictHostKeyChecking=") {
                        host_key_mode = match val.to_ascii_lowercase().as_str() {
                            "yes" | "true" => StrictHostKeyMode::Strict,
                            "accept-new" => StrictHostKeyMode::AcceptNew,
                            _ => { println!("ssh: unsupported StrictHostKeyChecking={val}"); std::process::exit(2); }
                        };
                    } else if let Some(val) = opt.strip_prefix("UserKnownHostsFile=") {
                        known_hosts_file = val.to_string();
                    } else {
                        println!("ssh: unsupported option -o {opt}");
                        std::process::exit(2);
                    }
                    continue;
                }
                s if s.starts_with('-') => usage(),
                _ => {}
            }
        }
        if target.is_none() { target = Some(a); } else { command.push(a); }
    }
    let Some(target) = target else { usage() };
    let Some((user, host)) = target.split_once('@') else { usage() };
    if user.is_empty() || host.is_empty() || port == 0 { usage() }
    let Some(mut rng) = random() else { println!("ssh: this computer has no hardware random generator to make keys with"); std::process::exit(1) };

    let key = match std::fs::read_to_string(&key_file) {
        Ok(text) => match Ed25519::from_openssh(&text) { Ok(k) => k, Err(e) => { println!("ssh: can't use {key_file}: {e:?}"); std::process::exit(1) } },
        Err(_) => {
            let mut seed = [0u8; 32];
            rng(&mut seed);
            let mut k = Ed25519::from_seed(seed);
            k.comment = "sexos".into();
            let mut check = [0u8; 4];
            rng(&mut check);
            let _ = std::fs::write(&key_file, k.to_openssh(u32::from_le_bytes(check)));
            println!("Made a new key, {key_file}. Add this line to ~/.ssh/authorized_keys on {host}:");
            println!("{}", k.authorized_line());
            k
        }
    };
    record(&format!("[ssh.key] {}", key.authorized_line()));
    let interactive = command.is_empty();
    let mut auth = if use_agent {
        // Load key material into a real RFC draft-miller-ssh-agent store with bounded lifetime
        // and explicit Collar user consent on every signature request.
        let started = Instant::now();
        let mut agent = SshAgent::new();
        let now = started.elapsed().as_secs();
        let add_msg = key.to_agent_add_msg(vec![KeyConstraint::LifetimeSecs(3600), KeyConstraint::ConfirmCollar]);
        let mut no_consent = DenyAllCollar;
        if agent.handle_message(add_msg, now, &mut no_consent) != sex_ssh::ssh_agent::AgentReply::Success {
            println!("ssh: failed to load identity into ssh-agent");
            finish_early(1);
        }
        let pub_blob = key.public_blob();
        drop(key);
        let shared = Rc::new(RefCell::new(agent));
        let blob_for_sign = pub_blob.clone();
        vec![Auth::Agent {
            public_blob: pub_blob,
            sign: Box::new(move |data: &[u8]| {
                let ts = started.elapsed().as_secs();
                let mut collar = PromptCollar { interactive };
                shared.borrow_mut().sign_wire(&blob_for_sign, data, ts, &mut collar)
            }),
        }]
    } else {
        vec![Auth::Ed25519(key)]
    };
    if password {
        println!("Password for {user}@{host}:");
        let echo = sex_std::terminal::set_echo(false);
        let mut line = String::new();
        let _ = std::io::stdin().read_line(&mut line);
        if echo { sex_std::terminal::set_echo(true); println!(); }
        auth.insert(0, Auth::Password(line.trim_end_matches(['\r', '\n']).to_string()));
    }
    let (keys_tx, keys) = mpsc::channel::<Vec<u8>>();
    let mut keys_tx_opt = Some(keys_tx);
    let mut tty = false;
    let mut changes = 0u32;
    let run = if !interactive { Run::Exec(command.join(" ")) }
        else { Run::Shell { term: "xterm-256color".into(), cols: 100, rows: 30 } };
    let finish = |tty_active: bool, code: i32| -> ! {
        if tty_active { sex_std::terminal::set_raw(false); }
        let _ = std::io::stdout().flush();
        std::process::exit(code)
    };

    let mut sock = match TcpStream::connect((host, port)) {
        Ok(s) => s,
        Err(e) => { println!("ssh: can't reach {host}:{port}: {e}"); record(&format!("[ssh.failed] connect {e}")); finish(false, 1) }
    };
    // Keys wait at most this long for the socket's next look.
    let _ = sock.set_read_timeout(Some(Duration::from_millis(if interactive { 10 } else { 50 })));
    let mut c = Client::new(user, auth, Some(run), Box::new(move |b: &mut [u8]| rng(b)));
    let mut buf = vec![0u8; 65536];
    let mut status = None;
    loop {
        let o = c.output();
        if !o.is_empty() && sock.write_all(&o).is_err() { break; }
        if c.closed() { break; }
        while let Ok(k) = keys.try_recv() { c.send(&k); }
        if tty && sex_std::terminal::size_changes() != changes {
            changes = sex_std::terminal::size_changes();
            let (cols, rows) = sex_std::terminal::size();
            c.resize(cols as u32, rows as u32);
            record(&format!("[ssh.resize] cols={cols} rows={rows}"));
        }
        let n = match sock.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) if matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut) => continue,
            Err(_) => break,
        };
        if let Err(e) = c.receive(&buf[..n]) {
            println!("ssh: {}", match e { sex_ssh::Error::AuthFailed => "the server refused the key (is it in authorized_keys?)".into(), other => format!("{other:?}") });
            record(&format!("[ssh.failed] {e:?}"));
            finish(tty, 1);
        }
        while let Some(e) = c.event() {
            match e {
                Event::HostKey { algorithm, blob, fingerprint } => {
                    let name = sex_ssh::known_hosts::format_host_name(host, port);
                    let known = std::fs::read_to_string(&known_hosts_file).unwrap_or_default();
                    match check_host_key(&known, host, port, &algorithm, &blob, host_key_mode) {
                        HostKeyCheck::Trusted => {}
                        HostKeyCheck::AcceptedNew { entry } => {
                            let sep = if known.is_empty() || known.ends_with('\n') { "" } else { "\n" };
                            if let Err(e) = std::fs::write(&known_hosts_file, format!("{known}{sep}{entry}\n")) {
                                println!("ssh: failed to persist host key for {name} to {known_hosts_file}: {e}. Refusing.");
                                record(&format!("[ssh.failed] known_hosts write {e}"));
                                c.reject_host_key();
                                let _ = sock.write_all(&c.output());
                                finish(tty, 1);
                            }
                            println!("New host {name}, {algorithm} key {fingerprint}: remembered.");
                        }
                        HostKeyCheck::Mismatch { expected_alg, expected_fingerprint, presented_alg, presented_fingerprint, .. } => {
                            println!("ssh: the host key of {name} CHANGED (expected {expected_alg} {expected_fingerprint}, got {presented_alg} {presented_fingerprint}). Refusing.");
                            record("[ssh.failed] host key changed");
                            c.reject_host_key();
                            let _ = sock.write_all(&c.output());
                            finish(tty, 1);
                        }
                        HostKeyCheck::Revoked { fingerprint, .. } => {
                            println!("ssh: the host key of {name} ({fingerprint}) is REVOKED. Refusing.");
                            record("[ssh.failed] host key revoked");
                            c.reject_host_key();
                            let _ = sock.write_all(&c.output());
                            finish(tty, 1);
                        }
                        HostKeyCheck::Unknown { fingerprint, .. } => {
                            println!("ssh: unknown host {name} ({algorithm} {fingerprint}) refused under StrictHostKeyChecking=yes.");
                            record("[ssh.failed] host key unknown");
                            c.reject_host_key();
                            let _ = sock.write_all(&c.output());
                            finish(tty, 1);
                        }
                        HostKeyCheck::Malformed { line, .. } => {
                            println!("ssh: malformed host key or known_hosts entry at line {line} for {name}. Refusing.");
                            record("[ssh.failed] host key malformed");
                            c.reject_host_key();
                            let _ = sock.write_all(&c.output());
                            finish(tty, 1);
                        }
                    }
                    record(&format!("[ssh.host] {name} {algorithm} {fingerprint}"));
                    if c.accept_host_key().is_err() { finish(tty, 1); }
                }
                Event::Banner(b) => print!("{b}"),
                Event::Authenticated => {
                    record("[ssh.authenticated]");
                    if interactive {
                        if let Some(tx) = keys_tx_opt.take() {
                            tty = sex_std::terminal::set_raw(true);
                            let (cols, rows) = if tty { sex_std::terminal::size() } else { (100, 30) };
                            changes = sex_std::terminal::size_changes();
                            record(&format!("[ssh.pty] tty={} cols={cols} rows={rows}", tty as u8));
                            c.resize(cols as u32, rows as u32);
                            if tty { print!("\x1b]0;{user}@{host}\x07"); let _ = std::io::stdout().flush(); }
                            std::thread::spawn(move || {
                                if tty {
                                    let mut b = [0u8; 1024];
                                    loop {
                                        match std::io::stdin().read(&mut b) { Ok(0) | Err(_) => break, Ok(n) => if tx.send(b[..n].to_vec()).is_err() { break } }
                                    }
                                } else {
                                    for l in std::io::stdin().lock().lines() { if tx.send(format!("{}\n", l.unwrap_or_default()).into_bytes()).is_err() { break; } }
                                }
                            });
                        }
                    }
                }
                Event::Data { bytes, stderr } => {
                    let text = String::from_utf8_lossy(&bytes);
                    if stderr { eprint!("{text}"); } else { print!("{text}"); let _ = std::io::stdout().flush(); }
                    for l in text.lines() { record(&format!("[ssh.out] {l}")); }
                }
                Event::ExitStatus(s) => status = Some(s),
                Event::SessionOpen | Event::Closed => {}
            }
        }
    }
    record(&format!("[ssh.done] status={}", status.map_or(-1, |s| s as i64)));
    finish(tty, status.map_or(255, |s| s as i32));
}
