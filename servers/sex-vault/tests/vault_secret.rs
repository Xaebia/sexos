// SPDX-License-Identifier: GPL-3.0-only

use sex_vault::smb3::{
    build_negotiate_req, build_session_setup_req, decode_netbios_frame, encode_netbios_frame,
    mint_shibari_token, NtStatus, SmbDialect, SMB2_FLAGS_SIGNED,
};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const VAULT_BIN: &str = env!("CARGO_BIN_EXE_sex-vault");

fn temp_data_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system clock")
        .as_nanos();
    std::env::temp_dir().join(format!("sex-vault-int-{tag}-{nanos}"))
}

fn free_loopback_addr() -> String {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
    listener.local_addr().expect("local addr").to_string()
}

struct ChildGuard {
    child: Option<Child>,
    data_dir: PathBuf,
}

impl ChildGuard {
    fn new(child: Child, data_dir: PathBuf) -> Self {
        Self {
            child: Some(child),
            data_dir,
        }
    }

    fn kill_and_output(mut self) -> std::process::Output {
        let mut child = self.child.take().expect("child still owned");
        let _ = child.kill();
        let output = child.wait_with_output().expect("wait child output");
        let _ = std::fs::remove_dir_all(&self.data_dir);
        output
    }
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
            let _ = std::fs::remove_dir_all(&self.data_dir);
        }
    }
}

fn connect_retry(addr: &str, timeout: Duration) -> TcpStream {
    let deadline = Instant::now() + timeout;
    loop {
        if let Ok(stream) = TcpStream::connect(addr) {
            stream
                .set_read_timeout(Some(Duration::from_secs(2)))
                .expect("set read timeout");
            return stream;
        }
        assert!(Instant::now() < deadline, "timed out connecting to {addr}");
        std::thread::sleep(Duration::from_millis(20));
    }
}

fn exchange_smb(stream: &mut TcpStream, req: &sex_vault::smb3::SmbFrame) -> sex_vault::smb3::SmbFrame {
    stream
        .write_all(&encode_netbios_frame(req))
        .expect("write SMB frame");
    let mut hdr = [0u8; 4];
    stream.read_exact(&mut hdr).expect("read NetBIOS header");
    let len = ((hdr[1] as usize) << 16) | ((hdr[2] as usize) << 8) | (hdr[3] as usize);
    let mut pkt = vec![0u8; 4 + len];
    pkt[..4].copy_from_slice(&hdr);
    stream.read_exact(&mut pkt[4..]).expect("read SMB body");
    decode_netbios_frame(&pkt).expect("decode SMB reply")
}

#[test]
fn cli_and_env_reject_empty_or_missing_smb_secret() {
    let cases: &[(&[&str], Option<&str>, &str)] = &[
        (&["--smb-secret", ""], None, "SMB3 secret must not be empty"),
        (&["--smb-secret", "\u{00a0}\u{3000}"], None, "SMB3 secret must not be empty"),
        (&["--smb-secret="], None, "SMB3 secret must not be empty"),
        (&["--smb-secret"], None, "--smb-secret requires a value"),
        (&[], Some(""), "SMB3 secret must not be empty"),
        (&[], Some("   \t"), "SMB3 secret must not be empty"),
        (&[], Some("\u{00a0}\u{3000}"), "SMB3 secret must not be empty"),
        (
            &["--smb-secret", ""],
            Some("valid-env-secret"),
            "SMB3 secret must not be empty",
        ),
    ];

    for (idx, (args, env_val, expected_err)) in cases.iter().enumerate() {
        let dir = temp_data_dir(&format!("reject-{idx}"));
        let mut cmd = Command::new(VAULT_BIN);
        cmd.args(["--bind", "127.0.0.1:0", "--data-dir"])
            .arg(&dir)
            .args(*args)
            .env_remove("SEX_VAULT_SMB_SECRET");
        if let Some(val) = env_val {
            cmd.env("SEX_VAULT_SMB_SECRET", val);
        }
        let output = cmd.output().expect("run sex-vault binary");
        let _ = std::fs::remove_dir_all(&dir);
        assert!(
            !output.status.success(),
            "case {idx} should fail cleanly, stdout={}, stderr={}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains(expected_err),
            "case {idx} stderr {stderr:?} missing {expected_err:?}"
        );
    }
}

#[test]
fn live_daemon_rejects_public_default_smb_token_and_warns_when_ephemeral() {
    // 1. Explicit secret rejects token forged with the public repository default key.
    let http_addr = free_loopback_addr();
    let smb_addr = free_loopback_addr();
    let data_dir = temp_data_dir("explicit");
    let secret = "integration-test-smb-secret-42";
    let child = Command::new(VAULT_BIN)
        .args([
            "--bind",
            &http_addr,
            "--smb-bind",
            &smb_addr,
            "--data-dir",
        ])
        .arg(&data_dir)
        .args(["--smb-secret", secret])
        .env_remove("SEX_VAULT_SMB_SECRET")
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn sex-vault with explicit secret");
    let guard = ChildGuard::new(child, data_dir);

    let mut stream = connect_retry(&smb_addr, Duration::from_secs(5));
    let neg = exchange_smb(&mut stream, &build_negotiate_req(1, &[SmbDialect::Smb311]));
    assert_eq!(neg.header.status, NtStatus::Success as u32);

    let forged = mint_shibari_token(b"sex-vault-shibari-smb3-key", "admin");
    let denied = exchange_smb(&mut stream, &build_session_setup_req(2, &forged));
    assert_eq!(denied.header.status, NtStatus::AccessDenied as u32);

    let valid = mint_shibari_token(secret.as_bytes(), "alice");
    let ok = exchange_smb(&mut stream, &build_session_setup_req(3, &valid));
    assert_eq!(ok.header.status, NtStatus::Success as u32);
    assert_ne!(ok.header.flags & SMB2_FLAGS_SIGNED, 0);
    drop(stream);

    let output = guard.kill_and_output();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        !stderr.contains(secret),
        "daemon stderr leaked configured SMB3 secret: {stderr:?}"
    );

    // 2. Omitted secret generates an ephemeral secret, logs a clear warning, and still rejects forged token.
    let http_addr = free_loopback_addr();
    let smb_addr = free_loopback_addr();
    let data_dir = temp_data_dir("ephemeral");
    let child = Command::new(VAULT_BIN)
        .args([
            "--bind",
            &http_addr,
            "--smb-bind",
            &smb_addr,
            "--data-dir",
        ])
        .arg(&data_dir)
        .env_remove("SEX_VAULT_SMB_SECRET")
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn sex-vault without secret");
    let guard = ChildGuard::new(child, data_dir);

    let mut stream = connect_retry(&smb_addr, Duration::from_secs(5));
    let neg = exchange_smb(&mut stream, &build_negotiate_req(1, &[SmbDialect::Smb311]));
    assert_eq!(neg.header.status, NtStatus::Success as u32);
    let denied = exchange_smb(&mut stream, &build_session_setup_req(2, &forged));
    assert_eq!(denied.header.status, NtStatus::AccessDenied as u32);
    drop(stream);

    let output = guard.kill_and_output();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("WARNING") && stderr.contains("ephemeral 32-byte SMB3 secret"),
        "expected ephemeral secret warning on stderr, got: {stderr:?}"
    );
    assert!(!stderr.contains("sex-vault-shibari-smb3-key"));
}

#[cfg(unix)]
#[test]
fn non_utf8_cli_and_env_smb_secret_exit_1_without_leaking_secret() {
    use std::ffi::OsString;
    use std::os::unix::ffi::OsStringExt;

    let cases: &[(&str, Vec<OsString>, Option<Vec<u8>>, &str, &[u8])] = &[
        (
            "cli-space",
            vec![
                OsString::from("--smb-secret"),
                OsString::from_vec(b"supersecret-prefix-\xff\xfe".to_vec()),
            ],
            None,
            "--smb-secret must be valid UTF-8",
            b"supersecret-prefix",
        ),
        (
            "cli-eq",
            vec![OsString::from_vec(
                b"--smb-secret=supersecret-eq-\xff\xfe".to_vec(),
            )],
            None,
            "--smb-secret must be valid UTF-8",
            b"supersecret-eq",
        ),
        (
            "env",
            Vec::new(),
            Some(b"supersecret-env-\xff\xfe".to_vec()),
            "SEX_VAULT_SMB_SECRET must be valid UTF-8",
            b"supersecret-env",
        ),
    ];

    for (tag, extra_args, env_bytes, expected_err, leaked_prefix) in cases {
        let dir = temp_data_dir(&format!("nonutf8-{tag}"));
        let mut cmd = Command::new(VAULT_BIN);
        cmd.args(["--bind", "127.0.0.1:0", "--data-dir"])
            .arg(&dir)
            .args(extra_args)
            .env_remove("SEX_VAULT_SMB_SECRET");
        if let Some(bytes) = env_bytes {
            cmd.env("SEX_VAULT_SMB_SECRET", OsString::from_vec(bytes.clone()));
        }
        let output = cmd.output().expect("run sex-vault binary");
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(
            output.status.code(),
            Some(1),
            "case {tag} should exit cleanly with code 1 (not signal/abort), status={:?}",
            output.status
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains(expected_err),
            "case {tag} stderr {stderr:?} missing {expected_err:?}"
        );
        assert!(
            !output
                .stderr
                .windows(leaked_prefix.len())
                .any(|w| w == *leaked_prefix),
            "case {tag} leaked secret prefix in stderr: {stderr:?}"
        );
    }

    // Valid --smb-secret overrides invalid UTF-8 SEX_VAULT_SMB_SECRET without failing or leaking.
    let http_addr = free_loopback_addr();
    let smb_addr = free_loopback_addr();
    let data_dir = temp_data_dir("nonutf8-env-override");
    let secret = "override-secret-ok";
    let child = Command::new(VAULT_BIN)
        .args([
            "--bind",
            &http_addr,
            "--smb-bind",
            &smb_addr,
            "--data-dir",
        ])
        .arg(&data_dir)
        .args(["--smb-secret", secret])
        .env(
            "SEX_VAULT_SMB_SECRET",
            OsString::from_vec(b"bad-env-prefix-\xff\xfe".to_vec()),
        )
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn sex-vault overriding non-UTF-8 env");
    let guard = ChildGuard::new(child, data_dir);

    let mut stream = connect_retry(&smb_addr, Duration::from_secs(5));
    let neg = exchange_smb(&mut stream, &build_negotiate_req(1, &[SmbDialect::Smb311]));
    assert_eq!(neg.header.status, NtStatus::Success as u32);
    let valid = mint_shibari_token(secret.as_bytes(), "alice");
    let ok = exchange_smb(&mut stream, &build_session_setup_req(2, &valid));
    assert_eq!(ok.header.status, NtStatus::Success as u32);
    drop(stream);

    let output = guard.kill_and_output();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(!stderr.contains(secret), "stderr leaked CLI secret: {stderr:?}");
    assert!(
        !output
            .stderr
            .windows(b"bad-env-prefix".len())
            .any(|w| w == b"bad-env-prefix"),
        "stderr leaked invalid env secret: {stderr:?}"
    );
}
