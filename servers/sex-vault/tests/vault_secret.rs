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
    child: Child,
    data_dir: PathBuf,
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        let _ = std::fs::remove_dir_all(&self.data_dir);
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
        (&["--smb-secret="], None, "SMB3 secret must not be empty"),
        (&["--smb-secret"], None, "--smb-secret requires a value"),
        (&[], Some(""), "SMB3 secret must not be empty"),
        (&[], Some("   \t"), "SMB3 secret must not be empty"),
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
    let _guard = ChildGuard {
        child,
        data_dir: data_dir.clone(),
    };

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
    drop(_guard);

    // 2. Omitted secret generates an ephemeral secret, logs a clear warning, and still rejects forged token.
    let http_addr = free_loopback_addr();
    let smb_addr = free_loopback_addr();
    let data_dir = temp_data_dir("ephemeral");
    let mut child = Command::new(VAULT_BIN)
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

    let mut stream = connect_retry(&smb_addr, Duration::from_secs(5));
    let neg = exchange_smb(&mut stream, &build_negotiate_req(1, &[SmbDialect::Smb311]));
    assert_eq!(neg.header.status, NtStatus::Success as u32);
    let denied = exchange_smb(&mut stream, &build_session_setup_req(2, &forged));
    assert_eq!(denied.header.status, NtStatus::AccessDenied as u32);
    drop(stream);

    let _ = child.kill();
    let output = child.wait_with_output().expect("wait ephemeral child");
    let _ = std::fs::remove_dir_all(&data_dir);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("WARNING") && stderr.contains("ephemeral 32-byte SMB3 secret"),
        "expected ephemeral secret warning on stderr, got: {stderr:?}"
    );
    assert!(!stderr.contains("sex-vault-shibari-smb3-key"));
}
