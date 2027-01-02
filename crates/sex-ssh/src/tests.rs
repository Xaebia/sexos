use super::*;
use std::{
    boxed::Box,
    collections::HashSet,
    format,
    io::{ErrorKind, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::{
        atomic::{AtomicU64, Ordering},
        Mutex, OnceLock,
    },
    time::{Duration, Instant},
    vec,
};

fn rng() -> Box<dyn FnMut(&mut [u8])> {
    let mut n = 0x9e3779b97f4a7c15u64;
    Box::new(move |b: &mut [u8]| {
        for x in b {
            n ^= n << 13;
            n ^= n >> 7;
            n ^= n << 17;
            *x = n as u8;
        }
    })
}

static NEXT_DIR_ID: AtomicU64 = AtomicU64::new(1);
static ACTIVE_PORTS: OnceLock<Mutex<HashSet<u16>>> = OnceLock::new();

fn active_ports() -> &'static Mutex<HashSet<u16>> {
    ACTIVE_PORTS.get_or_init(|| Mutex::new(HashSet::new()))
}

fn sanitize_label(label: &str) -> String {
    let clean: String = label
        .bytes()
        .map(|b| if b.is_ascii_alphanumeric() || b == b'-' || b == b'_' { b as char } else { '_' })
        .collect();
    if clean.is_empty() { "default".into() } else { clean }
}

fn unique_test_dir(tag: &str) -> PathBuf {
    let id = NEXT_DIR_ID.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let label = sanitize_label(tag);
    let path = std::env::temp_dir().join(format!("sexos-ssh-{pid}-{id}-{label}"));
    std::fs::create_dir_all(&path).unwrap();
    path
}

/// RAII temporary directory removed automatically on drop (including on panic).
struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        Self { path: unique_test_dir(tag) }
    }
    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

/// Exclusive in-process reservation of a localhost TCP port.
///
/// Prevents parallel `#[test]` threads from racing on the same ephemeral port
/// between `TcpListener::bind("127.0.0.1:0")` drop and `sshd` `bind()`.
struct PortLease(u16);

impl PortLease {
    fn reserve() -> Self {
        let mut guard = active_ports().lock().unwrap_or_else(|e| e.into_inner());
        // Hold rejected listeners alive for the loop so the kernel hands out fresh ports.
        let mut rejected = Vec::new();
        for _ in 0..128 {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let port = listener.local_addr().unwrap().port();
            if guard.insert(port) {
                return Self(port);
            }
            rejected.push(listener);
        }
        panic!("failed to reserve a distinct localhost port after 128 attempts");
    }

    fn port(&self) -> u16 {
        self.0
    }
}

impl Drop for PortLease {
    fn drop(&mut self) {
        let mut guard = active_ports().lock().unwrap_or_else(|e| e.into_inner());
        guard.remove(&self.0);
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SshdPrivilege {
    Direct,
    Sudo,
}

fn root() -> bool {
    Command::new("id").arg("-u").output().is_ok_and(|o| o.stdout.starts_with(b"0"))
}

fn sshd_privilege() -> SshdPrivilege {
    if root() {
        return SshdPrivilege::Direct;
    }
    // Linux CI runners provide password-less sudo for privilege separation (/run/sshd).
    // On non-root dev machines without password-less sudo (e.g. macOS), OpenSSH sshd
    // runs cleanly as the current user without sudo.
    let has_sudo = Command::new("sudo")
        .args(["-n", "true"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success());
    if has_sudo {
        SshdPrivilege::Sudo
    } else {
        SshdPrivilege::Direct
    }
}

fn send_signal(pid: u32, signal: &str, use_sudo: bool) {
    let pid_str = format!("{pid}");
    let mut cmd = if use_sudo {
        let mut c = Command::new("sudo");
        c.args(["-n", "kill", signal, &pid_str]);
        c
    } else {
        let mut c = Command::new("kill");
        c.args([signal, &pid_str]);
        c
    };
    let _ = cmd
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
}

fn parse_pid_file(path: &Path) -> Option<u32> {
    std::fs::read_to_string(path)
        .ok()
        .and_then(|s| s.trim().parse::<u32>().ok())
        .filter(|&pid| pid > 1)
}

fn stop_child(child: &mut Child, pid_file: &Path, use_sudo: bool) {
    // Under sudo, `child` is sudo itself: signal the sshd pidfile PID first so sshd
    // terminates cleanly and releases its listening socket before sudo exits.
    if use_sudo {
        if let Some(pid) = parse_pid_file(pid_file) {
            send_signal(pid, "-TERM", true);
        }
    } else {
        send_signal(child.id(), "-TERM", false);
    }

    let deadline = Instant::now() + Duration::from_secs(2);
    loop {
        match child.try_wait() {
            Ok(Some(_)) => return,
            Ok(None) if Instant::now() < deadline => std::thread::sleep(Duration::from_millis(10)),
            _ => break,
        }
    }

    if use_sudo {
        if let Some(pid) = parse_pid_file(pid_file) {
            send_signal(pid, "-KILL", true);
        }
    }
    let _ = child.kill();
    let _ = child.wait();
}

fn log_shows_listening(log: &str, port: u16) -> bool {
    let prefix = format!("Server listening on 127.0.0.1 port {port}");
    log.split(&prefix)
        .skip(1)
        .any(|rest| !rest.as_bytes().first().is_some_and(u8::is_ascii_digit))
}

fn is_bind_conflict(log: &str) -> bool {
    let lower = log.to_ascii_lowercase();
    lower.contains("address already in use") || lower.contains("cannot bind any address")
}

fn is_non_root_priv_error(log: &str) -> bool {
    let lower = log.to_ascii_lowercase();
    lower.contains("missing privilege separation directory")
        || lower.contains("must be owned by root")
        || lower.contains("must be root")
        || lower.contains("operation not permitted")
}

struct Sshd {
    child: Child,
    port: u16,
    port_lease: Option<PortLease>,
    pid: PathBuf,
    log: PathBuf,
    host_key_pub: PathBuf,
    dir: PathBuf,
    use_sudo: bool,
}

impl Sshd {
    fn host_key_pub_path(&self) -> &Path {
        &self.host_key_pub
    }

    fn read_log(&self) -> String {
        std::fs::read_to_string(&self.log).unwrap_or_default()
    }
}

impl Drop for Sshd {
    fn drop(&mut self) {
        stop_child(&mut self.child, &self.pid, self.use_sudo);
        // Release port reservation and delete temp dir ONLY after sshd is reaped.
        let _ = self.port_lease.take();
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// A real OpenSSH server on localhost offering only `host_alg`, trusting `key`.
///
/// Each invocation owns a globally unique temp directory, an exclusive port
/// reservation, verified readiness via `sshd -D -e` stderr log + `try_wait()`,
/// and deterministic RAII shutdown/cleanup on `Drop`.
fn sshd(host_alg: &str, key: &keys::Ed25519) -> Option<Sshd> {
    if !Path::new("/usr/sbin/sshd").exists() {
        return None;
    }
    let priv_mode = sshd_privilege();
    let use_sudo = priv_mode == SshdPrivilege::Sudo;
    if root() {
        let _ = std::fs::create_dir_all("/run/sshd");
    } else if use_sudo {
        let _ = Command::new("sudo")
            .args(["-n", "mkdir", "-p", "/run/sshd"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }

    let (kind, file) = match host_alg {
        "ssh-ed25519" => ("ed25519", "host_ed25519"),
        "ecdsa-sha2-nistp256" => ("ecdsa", "host_ecdsa"),
        _ => ("rsa", "host_rsa"),
    };

    const MAX_BIND_ATTEMPTS: usize = 5;
    for attempt in 0..MAX_BIND_ATTEMPTS {
        let dir = unique_test_dir(host_alg);
        let port_lease = PortLease::reserve();
        let port = port_lease.port();
        let hk = dir.join(file);
        let host_key_pub = dir.join(format!("{file}.pub"));
        let auth_keys = dir.join("authorized_keys");
        let pid_path = dir.join("pid");
        let cfg_path = dir.join("sshd_config");
        let log_path = dir.join("sshd.log");

        assert!(
            Command::new("ssh-keygen")
                .args(["-q", "-t", kind, "-N", "", "-f"])
                .arg(&hk)
                .status()
                .unwrap()
                .success(),
            "ssh-keygen failed for {kind}"
        );
        std::fs::write(&auth_keys, format!("{}\n", key.authorized_line())).unwrap();
        let cfg = format!(
            "Port {port}\nListenAddress 127.0.0.1\nHostKey {}\nHostKeyAlgorithms {host_alg}\nAuthorizedKeysFile {}\nStrictModes no\nUsePAM no\nPermitRootLogin yes\nPasswordAuthentication no\nLogLevel INFO\nPidFile {}\n",
            hk.display(),
            auth_keys.display(),
            pid_path.display()
        );
        std::fs::write(&cfg_path, cfg).unwrap();

        let mut cmd = if use_sudo {
            let mut c = Command::new("sudo");
            c.args(["-n", "/usr/sbin/sshd"]);
            c
        } else {
            Command::new("/usr/sbin/sshd")
        };
        let log_file = std::fs::File::create(&log_path).unwrap();
        let mut child = cmd
            .args(["-D", "-e", "-f"])
            .arg(&cfg_path)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::from(log_file))
            .spawn()
            .unwrap();

        let began = Instant::now();
        loop {
            let log = std::fs::read_to_string(&log_path).unwrap_or_default();
            if let Some(status) = child.try_wait().unwrap() {
                drop(port_lease);
                let _ = std::fs::remove_dir_all(&dir);
                if is_bind_conflict(&log) && attempt + 1 < MAX_BIND_ATTEMPTS {
                    break;
                }
                if !use_sudo && !root() && is_non_root_priv_error(&log) {
                    return None;
                }
                panic!("sshd ({host_alg}, port {port}) exited early ({status}):\n{log}");
            }
            if log_shows_listening(&log, port) {
                return Some(Sshd {
                    child,
                    port,
                    port_lease: Some(port_lease),
                    pid: pid_path,
                    log: log_path,
                    host_key_pub,
                    dir,
                    use_sudo,
                });
            }
            if began.elapsed() >= Duration::from_secs(10) {
                stop_child(&mut child, &pid_path, use_sudo);
                let final_log = std::fs::read_to_string(&log_path).unwrap_or_default();
                drop(port_lease);
                let _ = std::fs::remove_dir_all(&dir);
                panic!("timed out waiting for sshd ({host_alg}, port {port}) to listen:\n{final_log}");
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    }
    panic!("sshd ({host_alg}) hit port bind conflict {MAX_BIND_ATTEMPTS} times in a row");
}

fn read_retry_eintr<R: Read>(reader: &mut R, buf: &mut [u8]) -> std::io::Result<usize> {
    loop {
        match reader.read(buf) {
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            other => return other,
        }
    }
}

fn write_all_retry_eintr<W: Write>(writer: &mut W, mut data: &[u8]) -> std::io::Result<()> {
    while !data.is_empty() {
        match writer.write(data) {
            Ok(0) => return Err(std::io::Error::new(ErrorKind::WriteZero, "failed to write whole buffer")),
            Ok(n) => data = &data[n..],
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// Drives a `Client` over any bidirectional stream until it closes, handling `EINTR`.
fn drive_stream<S: Read + Write>(
    stream: &mut S,
    mut c: Client,
    input: &[u8],
) -> Result<(Vec<u8>, Vec<u8>, Option<u32>, Option<Event>), Error> {
    let (mut out, mut err, mut status, mut host) = (Vec::new(), Vec::new(), None, None);
    let mut buf = vec![0u8; 65536];
    let mut sent_input = false;
    while !c.closed() {
        let o = c.output();
        if !o.is_empty() {
            write_all_retry_eintr(stream, &o).unwrap();
        }
        let n = read_retry_eintr(stream, &mut buf).unwrap();
        if n == 0 {
            break;
        }
        c.receive(&buf[..n])?;
        while let Some(e) = c.event() {
            match e {
                Event::HostKey { .. } => {
                    host = Some(e);
                    c.accept_host_key()?;
                }
                Event::SessionOpen if !input.is_empty() && !sent_input => {
                    sent_input = true;
                    c.send(input);
                }
                Event::Data { bytes, stderr } => {
                    if stderr {
                        err.extend(bytes);
                    } else {
                        out.extend(bytes);
                    }
                }
                Event::ExitStatus(x) => status = Some(x),
                _ => {}
            }
        }
    }
    let o = c.output();
    if !o.is_empty() {
        let _ = write_all_retry_eintr(stream, &o);
    }
    Ok((out, err, status, host))
}

/// Runs a client against the server until it closes; gives (stdout, stderr, status, host key event).
fn drive(server: &Sshd, c: Client, input: &[u8]) -> (Vec<u8>, Vec<u8>, Option<u32>, Option<Event>) {
    let mut s = TcpStream::connect(("127.0.0.1", server.port)).unwrap_or_else(|e| {
        panic!("connect 127.0.0.1:{} failed: {e}\nsshd.log:\n{}", server.port, server.read_log())
    });
    s.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
    s.set_write_timeout(Some(Duration::from_secs(20))).unwrap();
    drive_stream(&mut s, c, input).unwrap_or_else(|e| {
        panic!("SSH client error on port {}: {e:?}\nsshd.log:\n{}", server.port, server.read_log())
    })
}

#[test]
fn logs_in_with_an_ed25519_key_and_runs_a_command_for_every_host_key_type() {
    let user = std::env::var("USER").unwrap_or_else(|_| "root".into());
    for alg in ["ssh-ed25519", "ecdsa-sha2-nistp256", "rsa-sha2-512"] {
        let key = keys::Ed25519::from_seed([7; 32]);
        let Some(server) = sshd(alg, &key) else { return };
        let c = Client::new(
            &user,
            vec![Auth::Ed25519(keys::Ed25519::from_seed([7; 32]))],
            Some(Run::Exec("sh -c 'echo hello-from-$((6*7)); echo oops >&2; exit 3'".into())),
            rng(),
        );
        let (out, err, status, host) = drive(&server, c, b"");
        assert_eq!(out, b"hello-from-42\n", "{alg}");
        assert_eq!(err, b"oops\n");
        assert_eq!(status, Some(3));
        std::eprintln!("checked {alg}");
        let Some(Event::HostKey { algorithm, fingerprint, .. }) = host else { panic!() };
        assert_eq!(algorithm, alg);
        // The fingerprint matches what ssh-keygen says of the server's key.
        let shown = Command::new("ssh-keygen")
            .args(["-l", "-f"])
            .arg(server.host_key_pub_path())
            .output()
            .unwrap();
        assert!(String::from_utf8_lossy(&shown.stdout).contains(&fingerprint), "{fingerprint}");
    }
}

#[test]
fn megabytes_of_output_flow_through_the_window_and_a_pty_shell_takes_input() {
    let user = std::env::var("USER").unwrap_or_else(|_| "root".into());
    let key = keys::Ed25519::from_seed([8; 32]);
    let Some(server) = sshd("ssh-ed25519", &key) else { return };
    let c = Client::new(
        &user,
        vec![Auth::Ed25519(keys::Ed25519::from_seed([8; 32]))],
        Some(Run::Exec("head -c 5000000 /dev/zero | tr '\\0' a".into())),
        rng(),
    );
    let (out, _, status, _) = drive(&server, c, b"");
    assert_eq!(out.len(), 5_000_000);
    assert!(out.iter().all(|b| *b == b'a'));
    assert_eq!(status, Some(0));
    let c = Client::new(
        &user,
        vec![Auth::Ed25519(keys::Ed25519::from_seed([8; 32]))],
        Some(Run::Shell { term: "xterm".into(), cols: 100, rows: 30 }),
        rng(),
    );
    let (out, _, status, _) = drive(&server, c, b"stty size; sh -c 'echo typed-$((2+3))'; exit 0\n");
    let text = String::from_utf8_lossy(&out);
    assert!(text.contains("30 100") && text.contains("typed-5"), "{text}");
    assert_eq!(status, Some(0));
}

#[test]
fn a_wrong_key_is_refused_and_openssh_key_files_load() {
    let dir = TempDir::new("keys");
    let f = dir.path().join("id");
    assert!(
        Command::new("ssh-keygen")
            .args(["-q", "-t", "ed25519", "-N", "", "-C", "me@sexos", "-f"])
            .arg(&f)
            .status()
            .unwrap()
            .success()
    );
    let key = keys::Ed25519::from_openssh(&std::fs::read_to_string(&f).unwrap()).unwrap();
    assert_eq!(key.comment, "me@sexos");
    let public = std::fs::read_to_string(dir.path().join("id.pub")).unwrap();
    assert!(public.starts_with(&key.authorized_line()), "{public}");
    // Written back out, OpenSSH reads it and derives the same public key.
    std::fs::write(dir.path().join("again"), key.to_openssh(0x1234)).unwrap();
    std::fs::set_permissions(
        dir.path().join("again"),
        std::os::unix::fs::PermissionsExt::from_mode(0o600),
    )
    .unwrap();
    let derived = Command::new("ssh-keygen")
        .args(["-y", "-f"])
        .arg(dir.path().join("again"))
        .output()
        .unwrap();
    assert!(String::from_utf8_lossy(&derived.stdout).starts_with(&key.authorized_line()));
    assert_eq!(
        keys::Ed25519::from_openssh(&key.to_openssh(9)).unwrap().authorized_line(),
        key.authorized_line()
    );
    assert!(
        Command::new("ssh-keygen")
            .args(["-q", "-t", "ed25519", "-N", "secret", "-f"])
            .arg(dir.path().join("locked"))
            .status()
            .unwrap()
            .success()
    );
    assert_eq!(
        keys::Ed25519::from_openssh(&std::fs::read_to_string(dir.path().join("locked")).unwrap()).err(),
        Some(keys::KeyError::Encrypted)
    );
    let user = std::env::var("USER").unwrap_or_else(|_| "root".into());
    let Some(server) = sshd("ssh-ed25519", &key) else { return };
    let mut c = Client::new(
        &user,
        vec![Auth::Ed25519(keys::Ed25519::from_seed([1; 32]))],
        Some(Run::Exec("true".into())),
        rng(),
    );
    let mut s = TcpStream::connect(("127.0.0.1", server.port)).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
    s.set_write_timeout(Some(Duration::from_secs(20))).unwrap();
    let mut buf = vec![0u8; 65536];
    let result = loop {
        let o = c.output();
        if !o.is_empty() {
            write_all_retry_eintr(&mut s, &o).unwrap();
        }
        let n = read_retry_eintr(&mut s, &mut buf).unwrap();
        if n == 0 {
            panic!("sshd closed connection before rejecting auth:\n{}", server.read_log());
        }
        if let Err(e) = c.receive(&buf[..n]) {
            break e;
        }
        while let Some(e) = c.event() {
            if matches!(e, Event::HostKey { .. }) {
                c.accept_host_key().unwrap();
            }
        }
    };
    assert_eq!(result, Error::AuthFailed);
}

#[test]
fn a_resize_before_the_session_opens_sizes_the_shell_instead() {
    let mut c = Client::new("me", Vec::new(), Some(Run::Shell { term: "xterm-256color".into(), cols: 80, rows: 24 }), rng());
    let before = c.output();
    c.resize(132, 50);
    // Nothing goes out during key exchange or login: there is no channel yet.
    assert!(c.output().is_empty());
    assert!(matches!(&c.run, Some(Run::Shell { cols: 132, rows: 50, .. })), "{:?}", c.run);
    let _ = before;
}

#[test]
fn parallel_temp_dirs_and_port_leases_are_strictly_isolated_and_cleaned_up() {
    let barrier = std::sync::Arc::new(std::sync::Barrier::new(8));
    let mut handles = Vec::new();
    for idx in 0..8usize {
        let b = barrier.clone();
        handles.push(std::thread::spawn(move || {
            b.wait();
            let dir = TempDir::new(&format!("alg/{idx}:rsa-sha2-512"));
            let lease = PortLease::reserve();
            let path = dir.path().to_path_buf();
            let port = lease.port();
            assert!(path.is_dir());
            // Hold both across the barrier so concurrent threads overlap completely.
            b.wait();
            (path, port, dir, lease)
        }));
    }
    let mut paths = HashSet::new();
    let mut ports = HashSet::new();
    let mut held = Vec::new();
    for h in handles {
        let (path, port, dir, lease) = h.join().unwrap();
        assert!(paths.insert(path.clone()), "duplicate temp dir: {}", path.display());
        assert!(ports.insert(port), "duplicate port reservation: {port}");
        held.push((path, dir, lease));
    }
    drop(held);
    for path in &paths {
        assert!(!path.exists(), "TempDir leaked on drop: {}", path.display());
    }
    assert!(log_shows_listening("Server listening on 127.0.0.1 port 41234.\r\n", 41234));
    assert!(!log_shows_listening("Server listening on 127.0.0.1 port 41235.\r\n", 41234));
    assert!(is_bind_conflict("Bind to port 41234 on 127.0.0.1 failed: Address already in use.\n"));
    assert!(is_bind_conflict("Cannot bind any address.\n"));
    assert!(!is_bind_conflict("Accepted publickey for root from 127.0.0.1\n"));
}

#[test]
fn drive_retries_eintr_reads_and_writes_cleanly() {
    use crate::{authorized, server::{Config, Server, ServerEvent}};

    struct EintrServerStream {
        server: Server,
        pending_from_server: Vec<u8>,
        eintr_next_read: bool,
        eintr_next_write: bool,
    }

    impl EintrServerStream {
        fn pump_server(&mut self) {
            while let Some(e) = self.server.event() {
                if let ServerEvent::Exec { channel, command } = e {
                    let reply = format!("ok:{}\n", String::from_utf8_lossy(&command));
                    self.server.send(channel, reply.as_bytes());
                    self.server.exit(channel, 0);
                }
            }
            let out = self.server.output();
            if !out.is_empty() {
                self.pending_from_server.extend_from_slice(&out);
            }
        }
    }

    impl Write for EintrServerStream {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            if self.eintr_next_write {
                self.eintr_next_write = false;
                return Err(std::io::Error::new(ErrorKind::Interrupted, "injected EINTR write"));
            }
            self.eintr_next_write = true;
            let take = buf.len().min(37).max(1);
            self.server.receive(&buf[..take]).unwrap();
            self.pump_server();
            Ok(take)
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    impl Read for EintrServerStream {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            if self.eintr_next_read {
                self.eintr_next_read = false;
                return Err(std::io::Error::new(ErrorKind::Interrupted, "injected EINTR read"));
            }
            self.eintr_next_read = true;
            self.pump_server();
            if self.pending_from_server.is_empty() {
                return Ok(0);
            }
            let n = buf.len().min(self.pending_from_server.len()).min(53);
            buf[..n].copy_from_slice(&self.pending_from_server[..n]);
            self.pending_from_server.drain(..n);
            Ok(n)
        }
    }

    let user_key = keys::Ed25519::from_seed([0x33; 32]);
    let (authorized, errors) = authorized::parse(&format!("{} test", user_key.authorized_line()));
    assert!(errors.is_empty());
    let server = Server::new(
        Config {
            host_key: keys::Ed25519::from_seed([0x44; 32]),
            authorized,
            allow_classic_kex: false,
            banner: None,
        },
        rng(),
    );
    let mut stream = EintrServerStream {
        server,
        pending_from_server: Vec::new(),
        eintr_next_read: true,
        eintr_next_write: true,
    };
    stream.pump_server();
    let client = Client::new(
        "andreas",
        vec![Auth::Ed25519(user_key)],
        Some(Run::Exec("ping".into())),
        rng(),
    );
    let (out, err, status, host) = drive_stream(&mut stream, client, b"").unwrap();
    assert_eq!(out, b"ok:ping\n");
    assert!(err.is_empty());
    assert_eq!(status, Some(0));
    assert!(matches!(host, Some(Event::HostKey { algorithm, .. }) if algorithm == "ssh-ed25519"));
}

#[test]
fn parallel_sshd_instances_with_distinct_keys_never_cross_connect() {
    if !Path::new("/usr/sbin/sshd").exists() {
        return;
    }
    let user = std::env::var("USER").unwrap_or_else(|_| "root".into());
    let specs: [(&str, u8); 3] = [
        ("ssh-ed25519", 11),
        ("ecdsa-sha2-nistp256", 12),
        ("rsa-sha2-512", 13),
    ];
    let barrier = std::sync::Arc::new(std::sync::Barrier::new(specs.len()));
    let mut handles = Vec::new();
    for (alg, seed) in specs {
        let user = user.clone();
        let b = barrier.clone();
        handles.push(std::thread::spawn(move || {
            b.wait();
            let key = keys::Ed25519::from_seed([seed; 32]);
            let Some(server) = sshd(alg, &key) else {
                return None;
            };
            let c = Client::new(
                &user,
                vec![Auth::Ed25519(keys::Ed25519::from_seed([seed; 32]))],
                Some(Run::Exec(format!("sh -c 'echo peer-{seed}'"))),
                rng(),
            );
            let (out, err, status, host) = drive(&server, c, b"");
            assert_eq!(out, format!("peer-{seed}\n").as_bytes(), "{alg}");
            assert!(err.is_empty(), "{alg}: {}", String::from_utf8_lossy(&err));
            assert_eq!(status, Some(0), "{alg}");
            assert!(
                matches!(host, Some(Event::HostKey { algorithm, .. }) if algorithm == alg),
                "expected {alg}"
            );
            Some(server)
        }));
    }
    let mut live_servers = Vec::new();
    let mut seen_ports = HashSet::new();
    let mut seen_dirs = HashSet::new();
    for h in handles {
        if let Some(server) = h.join().unwrap() {
            assert!(seen_ports.insert(server.port), "duplicate sshd port: {}", server.port);
            assert!(seen_dirs.insert(server.dir.clone()), "duplicate sshd dir: {}", server.dir.display());
            live_servers.push(server);
        }
    }
    drop(live_servers);
    for dir in &seen_dirs {
        assert!(!dir.exists(), "sshd dir leaked after drop: {}", dir.display());
    }
}
