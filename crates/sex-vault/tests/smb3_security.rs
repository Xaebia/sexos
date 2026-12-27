// SPDX-License-Identifier: GPL-3.0-only
//! Security and robustness regression tests for `sex_vault::smb3`.

extern crate alloc;

use alloc::collections::BTreeMap;
use hmac::{Hmac, Mac};
use sex_vault::s3::{MemoryStorage, ObjectStorage};
use sex_vault::smb3::{
    build_close_req, build_create_req, build_negotiate_req, build_query_dir_req, build_read_req,
    build_session_setup_req, build_tree_connect_req, build_write_req, decode_netbios_frame,
    mint_shibari_token, try_encode_netbios_frame, NtStatus, ShareTable, Smb2Header, Smb3Server,
    SmbCommand, SmbDialect, SmbFrame, SMB2_FLAGS_ASYNC_COMMAND, SMB2_FLAGS_SERVER_TO_REDIR,
    SMB2_FLAGS_SIGNED, SMB2_HEADER_LEN,
};
use sha2::Sha256;

const TEST_SECRET: &[u8] = b"zima-smb3-security-test-secret";
const MAX_IO_BYTES: usize = 1024 * 1024;
const MAX_FILE_BYTES: usize = 16 * 1024 * 1024;
const SMB2_NEGOTIATE_SIGNING_REQUIRED: u16 = 0x0002;
const SMB2_NEGOTIATE_SIGNING_ENABLED: u16 = 0x0001;

type HmacSha256 = Hmac<Sha256>;

fn derive_key(secret: &[u8], session_id: u64, principal: &str) -> [u8; 32] {
    let mut mac = HmacSha256::new_from_slice(secret).expect("HMAC key");
    mac.update(format!("smb3-session-key:{session_id}:{principal}").as_bytes());
    let out = mac.finalize().into_bytes();
    let mut key = [0u8; 32];
    key.copy_from_slice(&out);
    key
}

fn compute_sig(key: &[u8], header: &Smb2Header, payload: &[u8]) -> [u8; 16] {
    let mut raw = header.serialize();
    raw[48..64].fill(0);
    let mut mac = HmacSha256::new_from_slice(key).expect("HMAC key");
    mac.update(&raw);
    mac.update(payload);
    let out = mac.finalize().into_bytes();
    let mut sig = [0u8; 16];
    sig.copy_from_slice(&out[..16]);
    sig
}

fn sign(frame: &mut SmbFrame, key: &[u8]) {
    frame.header.flags |= SMB2_FLAGS_SIGNED;
    frame.header.signature = compute_sig(key, &frame.header, &frame.payload);
}

fn verify_resp_sig(frame: &SmbFrame, key: &[u8]) {
    assert_ne!(
        frame.header.flags & SMB2_FLAGS_SIGNED,
        0,
        "server response must be signed"
    );
    assert_eq!(
        frame.header.signature,
        compute_sig(key, &frame.header, &frame.payload),
        "server response signature mismatch"
    );
}

fn open_session(srv: &mut Smb3Server, store: &mut MemoryStorage, principal: &str) -> (u64, [u8; 32]) {
    let token = mint_shibari_token(TEST_SECRET, principal);
    let resp = srv.handle_frame(&build_session_setup_req(1, &token), store, 1_000);
    assert_eq!(resp.header.status, NtStatus::Success as u32);
    let sid = resp.header.session_id;
    let key = derive_key(TEST_SECRET, sid, principal);
    verify_resp_sig(&resp, &key);
    (sid, key)
}

fn connect_tree(
    srv: &mut Smb3Server,
    store: &mut MemoryStorage,
    sid: u64,
    key: &[u8],
    unc: &str,
) -> u32 {
    let mut req = build_tree_connect_req(2, sid, unc);
    sign(&mut req, key);
    let resp = srv.handle_frame(&req, store, 1_010);
    assert_eq!(resp.header.status, NtStatus::Success as u32);
    verify_resp_sig(&resp, key);
    resp.header.tree_id
}

fn create_handle(
    srv: &mut Smb3Server,
    store: &mut MemoryStorage,
    sid: u64,
    tid: u32,
    key: &[u8],
    path: &str,
    create_if_missing: bool,
    is_dir: bool,
) -> [u8; 16] {
    let mut req = build_create_req(3, sid, tid, path, create_if_missing, is_dir);
    sign(&mut req, key);
    let resp = srv.handle_frame(&req, store, 1_020);
    assert_eq!(resp.header.status, NtStatus::Success as u32);
    verify_resp_sig(&resp, key);
    let mut fid = [0u8; 16];
    fid.copy_from_slice(&resp.payload[2..18]);
    fid
}

fn assert_unsigned_rejection(resp: &SmbFrame, expected: NtStatus) {
    assert_eq!(resp.header.status, expected as u32);
    assert_eq!(
        resp.header.flags & SMB2_FLAGS_SIGNED,
        0,
        "auth rejection must never be signed"
    );
    assert_eq!(
        resp.header.signature, [0u8; 16],
        "auth rejection must carry zero signature"
    );
}

fn build_tree_disconnect_req(message_id: u64, session_id: u64, tree_id: u32) -> SmbFrame {
    SmbFrame {
        header: Smb2Header::new_request(SmbCommand::TreeDisconnect, message_id, session_id, tree_id),
        payload: vec![4, 0, 0, 0],
    }
}

fn build_logoff_req(message_id: u64, session_id: u64) -> SmbFrame {
    SmbFrame {
        header: Smb2Header::new_request(SmbCommand::Logoff, message_id, session_id, 0),
        payload: vec![4, 0, 0, 0],
    }
}

fn build_echo_req(message_id: u64, session_id: u64) -> SmbFrame {
    SmbFrame {
        header: Smb2Header::new_request(SmbCommand::Echo, message_id, session_id, 0),
        payload: vec![4, 0, 0, 0],
    }
}

#[test]
fn preauth_negotiate_session_setup_and_anon_echo_allow_unsigned() {
    let mut srv = Smb3Server::new(ShareTable::zima_defaults(), TEST_SECRET);
    let mut store = MemoryStorage::new();

    // Unsigned Negotiate succeeds and advertises signing enabled + required.
    let neg_resp = srv.handle_frame(&build_negotiate_req(1, &[SmbDialect::Smb311]), &mut store, 100);
    assert_eq!(neg_resp.header.status, NtStatus::Success as u32);
    let sec_mode = u16::from_le_bytes([neg_resp.payload[2], neg_resp.payload[3]]);
    assert_eq!(
        sec_mode,
        SMB2_NEGOTIATE_SIGNING_ENABLED | SMB2_NEGOTIATE_SIGNING_REQUIRED
    );

    // Unsigned anonymous Echo (session_id == 0) succeeds.
    let echo_resp = srv.handle_frame(&build_echo_req(2, 0), &mut store, 101);
    assert_eq!(echo_resp.header.status, NtStatus::Success as u32);

    // Unsigned SessionSetup (session_id == 0) succeeds with valid Shibari token.
    let (sid, key) = open_session(&mut srv, &mut store, "alice");

    // Pre-auth frames falsely claiming SMB2_FLAGS_SIGNED with session_id == 0 are rejected.
    let mut forged_neg = build_negotiate_req(3, &[SmbDialect::Smb311]);
    forged_neg.header.flags |= SMB2_FLAGS_SIGNED;
    assert_eq!(
        srv.handle_frame(&forged_neg, &mut store, 102).header.status,
        NtStatus::AccessDenied as u32
    );

    let token = mint_shibari_token(TEST_SECRET, "bob");
    let mut forged_setup = build_session_setup_req(4, &token);
    forged_setup.header.flags |= SMB2_FLAGS_SIGNED;
    assert_eq!(
        srv.handle_frame(&forged_setup, &mut store, 103).header.status,
        NtStatus::AccessDenied as u32
    );

    let mut forged_echo = build_echo_req(5, 0);
    forged_echo.header.flags |= SMB2_FLAGS_SIGNED;
    assert_eq!(
        srv.handle_frame(&forged_echo, &mut store, 104).header.status,
        NtStatus::AccessDenied as u32
    );

    // Reflected SERVER_TO_REDIR frame is rejected (unsigned!) even when properly signed.
    let mut reflected = build_echo_req(6, sid);
    reflected.header.flags |= SMB2_FLAGS_SERVER_TO_REDIR;
    sign(&mut reflected, &key);
    assert_unsigned_rejection(
        &srv.handle_frame(&reflected, &mut store, 105),
        NtStatus::AccessDenied,
    );

    // Compound frames (next_command != 0) are explicitly rejected (unsigned!).
    let mut compound = build_echo_req(7, sid);
    compound.header.next_command = 64;
    sign(&mut compound, &key);
    assert_unsigned_rejection(
        &srv.handle_frame(&compound, &mut store, 106),
        NtStatus::NotSupported,
    );

    // Async frames (SMB2_FLAGS_ASYNC_COMMAND) are explicitly rejected (unsigned!).
    let mut async_req = build_echo_req(8, sid);
    async_req.header.flags |= SMB2_FLAGS_ASYNC_COMMAND;
    sign(&mut async_req, &key);
    assert_unsigned_rejection(
        &srv.handle_frame(&async_req, &mut store, 107),
        NtStatus::NotSupported,
    );
}

#[test]
fn post_session_requests_require_valid_signature() {
    let mut srv = Smb3Server::new(ShareTable::zima_defaults(), TEST_SECRET);
    let mut store = MemoryStorage::new();
    let (sid, key) = open_session(&mut srv, &mut store, "alice");

    // Signature-stripping downgrade (unsigned TreeConnect) must fail without signing oracle.
    let unsigned_tc = build_tree_connect_req(2, sid, r"\\zima\photos");
    assert_unsigned_rejection(
        &srv.handle_frame(&unsigned_tc, &mut store, 200),
        NtStatus::AccessDenied,
    );
    assert_eq!(srv.active_tree_count(), 0);

    // Tampered signature (1-bit flip) must fail without signing oracle.
    let mut bad_sig_tc = build_tree_connect_req(3, sid, r"\\zima\photos");
    sign(&mut bad_sig_tc, &key);
    bad_sig_tc.header.signature[15] ^= 0x01;
    assert_unsigned_rejection(
        &srv.handle_frame(&bad_sig_tc, &mut store, 201),
        NtStatus::AccessDenied,
    );
    assert_eq!(srv.active_tree_count(), 0);

    // Valid signed TreeConnect succeeds.
    let tid = connect_tree(&mut srv, &mut store, sid, &key, r"\\zima\photos");

    // Tampered payload after signing must fail without signing oracle.
    let mut tampered_create = build_create_req(4, sid, tid, "ok.txt", true, false);
    sign(&mut tampered_create, &key);
    tampered_create.payload[1] = b'x';
    assert_unsigned_rejection(
        &srv.handle_frame(&tampered_create, &mut store, 202),
        NtStatus::AccessDenied,
    );
    assert_eq!(srv.open_handle_count(), 0);

    // Tampered reserved header bytes (32..36) after signing must fail without signing oracle.
    let mut reserved_req = build_echo_req(13, sid);
    reserved_req.header.reserved = 0x1122_3344;
    let roundtrip = Smb2Header::parse(&reserved_req.header.serialize()).expect("header roundtrip");
    assert_eq!(roundtrip.reserved, 0x1122_3344);
    sign(&mut reserved_req, &key);
    reserved_req.header.reserved = 0x1122_3345;
    assert_unsigned_rejection(
        &srv.handle_frame(&reserved_req, &mut store, 202),
        NtStatus::AccessDenied,
    );

    // Unsigned Logoff must fail without signing oracle and leave the session alive.
    let unsigned_logoff = build_logoff_req(5, sid);
    assert_unsigned_rejection(
        &srv.handle_frame(&unsigned_logoff, &mut store, 203),
        NtStatus::AccessDenied,
    );
    assert_eq!(srv.active_session_count(), 1);

    // Signed Echo with wrong key fails without signing oracle; with valid key succeeds.
    let mut bad_echo = build_echo_req(6, sid);
    sign(&mut bad_echo, &[0x55u8; 32]);
    assert_unsigned_rejection(
        &srv.handle_frame(&bad_echo, &mut store, 204),
        NtStatus::AccessDenied,
    );
    let mut good_echo = build_echo_req(7, sid);
    sign(&mut good_echo, &key);
    let echo_resp = srv.handle_frame(&good_echo, &mut store, 205);
    assert_eq!(echo_resp.header.status, NtStatus::Success as u32);
    verify_resp_sig(&echo_resp, &key);

    // Unknown session_id on post-session commands fails with UserSessionDeleted.
    let mut ghost_tc = build_tree_connect_req(8, sid + 999, r"\\zima\photos");
    sign(&mut ghost_tc, &key);
    assert_unsigned_rejection(
        &srv.handle_frame(&ghost_tc, &mut store, 206),
        NtStatus::UserSessionDeleted,
    );

    // Valid unsigned/signed SessionSetup with bogus non-zero session_id rejected.
    let tok = mint_shibari_token(TEST_SECRET, "alice");
    let mut stale_setup = build_session_setup_req(9, &tok);
    stale_setup.header.session_id = sid + 999;
    assert_unsigned_rejection(
        &srv.handle_frame(&stale_setup, &mut store, 207),
        NtStatus::UserSessionDeleted,
    );

    // Unsigned SessionSetup claiming an active session_id is rejected without signing oracle.
    let mut hijack_setup = build_session_setup_req(10, &tok);
    hijack_setup.header.session_id = sid;
    assert_unsigned_rejection(
        &srv.handle_frame(&hijack_setup, &mut store, 208),
        NtStatus::AccessDenied,
    );

    // Signed Logoff succeeds, returns a signed reply, and invalidates subsequent frames.
    let mut good_logoff = build_logoff_req(11, sid);
    sign(&mut good_logoff, &key);
    let lo_resp = srv.handle_frame(&good_logoff, &mut store, 209);
    assert_eq!(lo_resp.header.status, NtStatus::Success as u32);
    verify_resp_sig(&lo_resp, &key);
    assert_eq!(srv.active_session_count(), 0);
    assert_eq!(srv.active_tree_count(), 0);

    let mut post_logoff = build_echo_req(12, sid);
    sign(&mut post_logoff, &key);
    assert_unsigned_rejection(
        &srv.handle_frame(&post_logoff, &mut store, 210),
        NtStatus::UserSessionDeleted,
    );
}

#[test]
fn cross_session_tree_disconnect_and_handle_isolation() {
    let mut srv = Smb3Server::new(ShareTable::zima_defaults(), TEST_SECRET);
    let mut store = MemoryStorage::new();

    let (sid_a, key_a) = open_session(&mut srv, &mut store, "alice");
    let tid_a = connect_tree(&mut srv, &mut store, sid_a, &key_a, r"\\zima\photos");
    let fid_a = create_handle(&mut srv, &mut store, sid_a, tid_a, &key_a, "private.txt", true, false);
    let dir_a = create_handle(&mut srv, &mut store, sid_a, tid_a, &key_a, "", false, true);

    let mut wr = build_write_req(10, sid_a, tid_a, fid_a, 0, b"alice-secret");
    sign(&mut wr, &key_a);
    assert_eq!(srv.handle_frame(&wr, &mut store, 300).header.status, NtStatus::Success as u32);

    let (sid_b, key_b) = open_session(&mut srv, &mut store, "bob");
    let tid_b = connect_tree(&mut srv, &mut store, sid_b, &key_b, r"\\zima\cloud");

    // Cross-session TreeDisconnect must fail and preserve Alice's tree and handles.
    let mut bob_td = build_tree_disconnect_req(11, sid_b, tid_a);
    sign(&mut bob_td, &key_b);
    assert_eq!(
        srv.handle_frame(&bob_td, &mut store, 301).header.status,
        NtStatus::AccessDenied as u32
    );
    assert_eq!(srv.active_tree_count(), 2);
    assert_eq!(srv.open_handle_count(), 2);

    // Cross-session Close must fail and preserve Alice's handle.
    let mut bob_close = build_close_req(12, sid_b, tid_b, fid_a);
    sign(&mut bob_close, &key_b);
    assert_eq!(
        srv.handle_frame(&bob_close, &mut store, 302).header.status,
        NtStatus::AccessDenied as u32
    );
    assert_eq!(srv.open_handle_count(), 2);

    // Cross-session Read / Write / QueryDirectory must fail.
    let mut bob_rd = build_read_req(13, sid_b, tid_b, fid_a, 0, 12);
    sign(&mut bob_rd, &key_b);
    assert_eq!(
        srv.handle_frame(&bob_rd, &mut store, 303).header.status,
        NtStatus::AccessDenied as u32
    );
    let mut bob_wr = build_write_req(14, sid_b, tid_b, fid_a, 0, b"pwned");
    sign(&mut bob_wr, &key_b);
    assert_eq!(
        srv.handle_frame(&bob_wr, &mut store, 304).header.status,
        NtStatus::AccessDenied as u32
    );
    let mut bob_qd = build_query_dir_req(15, sid_b, tid_b, dir_a);
    sign(&mut bob_qd, &key_b);
    assert_eq!(
        srv.handle_frame(&bob_qd, &mut store, 305).header.status,
        NtStatus::AccessDenied as u32
    );

    // Wrong tree_id from the owning session must also fail (handle bound to tree_id).
    let mut wrong_tid_rd = build_read_req(16, sid_a, tid_b, fid_a, 0, 12);
    sign(&mut wrong_tid_rd, &key_a);
    assert_eq!(
        srv.handle_frame(&wrong_tid_rd, &mut store, 306).header.status,
        NtStatus::AccessDenied as u32
    );
    let mut wrong_tid_wr = build_write_req(17, sid_a, tid_b, fid_a, 0, b"wrong");
    sign(&mut wrong_tid_wr, &key_a);
    assert_eq!(
        srv.handle_frame(&wrong_tid_wr, &mut store, 307).header.status,
        NtStatus::AccessDenied as u32
    );
    let mut wrong_tid_cl = build_close_req(18, sid_a, tid_b, fid_a);
    sign(&mut wrong_tid_cl, &key_a);
    assert_eq!(
        srv.handle_frame(&wrong_tid_cl, &mut store, 308).header.status,
        NtStatus::AccessDenied as u32
    );
    let mut wrong_tid_qd = build_query_dir_req(19, sid_a, tid_b, dir_a);
    sign(&mut wrong_tid_qd, &key_a);
    assert_eq!(
        srv.handle_frame(&wrong_tid_qd, &mut store, 309).header.status,
        NtStatus::AccessDenied as u32
    );

    // Alice's file contents remain untouched and Alice can disconnect her own tree.
    let obj = store.get_object("photos", "private.txt", None).unwrap();
    assert_eq!(obj.data, b"alice-secret");

    let mut alice_td = build_tree_disconnect_req(20, sid_a, tid_a);
    sign(&mut alice_td, &key_a);
    assert_eq!(
        srv.handle_frame(&alice_td, &mut store, 310).header.status,
        NtStatus::Success as u32
    );
    assert_eq!(srv.active_tree_count(), 1);
    assert_eq!(srv.open_handle_count(), 0);
}

#[test]
fn create_and_tree_connect_reject_traversal_and_malformed_paths() {
    let mut srv = Smb3Server::new(ShareTable::zima_defaults(), TEST_SECRET);
    let mut store = MemoryStorage::new();
    let (sid, key) = open_session(&mut srv, &mut store, "alice");

    // TreeConnect rejects traversal, extra segments, drive prefixes, mixed separators, NULs.
    for bad_unc in [
        r"\\zima\photos\..\cloud",
        r"\\zima\evil\photos",
        r"\\zima\photos\sub",
        r"C:\photos",
        r"\\zima/photos",
        "\\\\zima\\photos\0",
        r"\\zima\.",
        r"\\zima\..",
        r"\\.. \photos",
        r"\\zima.\photos",
        r" \\zima\photos",
        r"\\zima\photos ",
    ] {
        let mut req = build_tree_connect_req(2, sid, bad_unc);
        sign(&mut req, &key);
        let resp = srv.handle_frame(&req, &mut store, 400);
        assert_ne!(
            resp.header.status,
            NtStatus::Success as u32,
            "TreeConnect must reject {bad_unc:?}"
        );
    }

    let tid = connect_tree(&mut srv, &mut store, sid, &key, r"\\zima\photos");

    let bad_paths = [
        "..",
        ".",
        "../secret.txt",
        r"..\secret.txt",
        "a/../../secret.txt",
        r"a\..\..\secret.txt",
        "a/./b.txt",
        "./b.txt",
        "a/..",
        "/etc/passwd",
        r"\Windows\System32\config",
        " /etc/passwd",
        r"C:\secret.txt",
        "C:/secret.txt",
        "C:secret.txt",
        "file.txt:stream",
        "bad\0.txt",
        "bad\n.txt",
        "bad\r.txt",
        r"2026/..\secret.txt",
        r"2026\../secret.txt",
        r"2026/sub\file.txt",
        "a//b.txt",
        r"a\\b.txt",
        "a/.. /b",
        "a/foo /b",
        "file.txt.",
        "...",
        "   ",
        " foo.txt",
        "foo.txt ",
    ];
    for path in bad_paths {
        for (create_if_missing, is_dir) in [(true, false), (false, false), (false, true)] {
            let mut req = build_create_req(3, sid, tid, path, create_if_missing, is_dir);
            sign(&mut req, &key);
            let resp = srv.handle_frame(&req, &mut store, 401);
            assert_eq!(
                resp.header.status,
                NtStatus::InvalidParameter as u32,
                "Create must reject {path:?} (create={create_if_missing}, is_dir={is_dir})"
            );
        }
    }

    // File Create rejects empty path and trailing separator.
    for path in ["", "2026/", r"2026\"] {
        let mut req = build_create_req(4, sid, tid, path, true, false);
        sign(&mut req, &key);
        assert_eq!(
            srv.handle_frame(&req, &mut store, 402).header.status,
            NtStatus::InvalidParameter as u32,
            "file Create must reject {path:?}"
        );
    }

    // Invalid UTF-8 payload rejected explicitly (must not become root dir "").
    let mut bad_utf8 = SmbFrame {
        header: Smb2Header::new_request(SmbCommand::Create, 5, sid, tid),
        payload: vec![0x02, 0xFF, 0xFE],
    };
    sign(&mut bad_utf8, &key);
    assert_eq!(
        srv.handle_frame(&bad_utf8, &mut store, 403).header.status,
        NtStatus::InvalidParameter as u32
    );

    assert_eq!(store.total_objects(), 0);
    assert_eq!(srv.open_handle_count(), 0);

    // Valid relative paths (including dots inside filenames and trailing slash on dir) succeed.
    let _ = create_handle(&mut srv, &mut store, sid, tid, &key, r"2026\vacation.txt", true, false);
    let _ = create_handle(&mut srv, &mut store, sid, tid, &key, "2026/a..b.txt", true, false);
    let _ = create_handle(&mut srv, &mut store, sid, tid, &key, ".hidden", true, false);
    let _ = create_handle(&mut srv, &mut store, sid, tid, &key, "2026/", false, true);
    let _ = create_handle(&mut srv, &mut store, sid, tid, &key, "", false, true);
}

#[test]
fn write_rejects_u64_max_offset_without_panic_or_oom() {
    let mut srv = Smb3Server::new(ShareTable::zima_defaults(), TEST_SECRET);
    let mut store = MemoryStorage::new();
    let (sid, key) = open_session(&mut srv, &mut store, "alice");
    let tid = connect_tree(&mut srv, &mut store, sid, &key, r"\\zima\cloud");
    let fid = create_handle(&mut srv, &mut store, sid, tid, &key, "doc.txt", true, false);

    let mut wr0 = build_write_req(1, sid, tid, fid, 0, b"initial");
    sign(&mut wr0, &key);
    assert_eq!(srv.handle_frame(&wr0, &mut store, 500).header.status, NtStatus::Success as u32);

    let mut wr_max = build_write_req(2, sid, tid, fid, u64::MAX, b"boom");
    sign(&mut wr_max, &key);
    assert_eq!(
        srv.handle_frame(&wr_max, &mut store, 501).header.status,
        NtStatus::InvalidParameter as u32
    );

    let obj = store.get_object("cloud", "doc.txt", None).unwrap();
    assert_eq!(obj.data, b"initial");
}

#[test]
fn write_and_read_enforce_bounds_caps_and_handle_kinds() {
    let mut srv = Smb3Server::new(ShareTable::zima_defaults(), TEST_SECRET);
    let mut store = MemoryStorage::new();
    let (sid, key) = open_session(&mut srv, &mut store, "alice");
    let tid = connect_tree(&mut srv, &mut store, sid, &key, r"\\zima\cloud");
    let fid = create_handle(&mut srv, &mut store, sid, tid, &key, "cap.txt", true, false);
    let dir_fid = create_handle(&mut srv, &mut store, sid, tid, &key, "", false, true);

    let mut wr0 = build_write_req(1, sid, tid, fid, 0, b"initial");
    sign(&mut wr0, &key);
    assert_eq!(srv.handle_frame(&wr0, &mut store, 600).header.status, NtStatus::Success as u32);

    // Offsets that overflow or exceed MAX_FILE_BYTES are rejected before allocating.
    for (offset, data) in [
        (u64::MAX - 2, b"abcdef".as_slice()),
        ((1u64 << 32) + 1, b"wrap".as_slice()),
        ((MAX_FILE_BYTES as u64) + 1, b"x".as_slice()),
        (MAX_FILE_BYTES as u64, b"x".as_slice()),
    ] {
        let mut req = build_write_req(2, sid, tid, fid, offset, data);
        sign(&mut req, &key);
        assert_eq!(
            srv.handle_frame(&req, &mut store, 601).header.status,
            NtStatus::InvalidParameter as u32,
            "Write must reject offset={offset} len={}",
            data.len()
        );
    }

    // Oversized single write payload (> MAX_IO_BYTES) rejected cleanly.
    let big = vec![0xAAu8; MAX_IO_BYTES + 1];
    let mut wr_big = build_write_req(3, sid, tid, fid, 0, &big);
    sign(&mut wr_big, &key);
    assert_eq!(
        srv.handle_frame(&wr_big, &mut store, 602).header.status,
        NtStatus::InvalidParameter as u32
    );

    // Zero-byte write at valid offset leaves data intact and reports 0 bytes written.
    let mut wr_empty = build_write_req(4, sid, tid, fid, 0, b"");
    sign(&mut wr_empty, &key);
    let wr_empty_resp = srv.handle_frame(&wr_empty, &mut store, 603);
    assert_eq!(wr_empty_resp.header.status, NtStatus::Success as u32);
    assert_eq!(u32::from_le_bytes(wr_empty_resp.payload[2..6].try_into().unwrap()), 0);
    assert_eq!(store.get_object("cloud", "cap.txt", None).unwrap().data, b"initial");

    // Read past u64::MAX returns EOF (0 bytes); Read with length > MAX_IO_BYTES returns InvalidParameter.
    let mut rd_eof = build_read_req(5, sid, tid, fid, u64::MAX, 32);
    sign(&mut rd_eof, &key);
    let rd_eof_resp = srv.handle_frame(&rd_eof, &mut store, 604);
    assert_eq!(rd_eof_resp.header.status, NtStatus::Success as u32);
    assert_eq!(u32::from_le_bytes(rd_eof_resp.payload[2..6].try_into().unwrap()), 0);

    let mut rd_huge = build_read_req(6, sid, tid, fid, 0, u32::MAX);
    sign(&mut rd_huge, &key);
    assert_eq!(
        srv.handle_frame(&rd_huge, &mut store, 605).header.status,
        NtStatus::InvalidParameter as u32
    );

    // Directory handles cannot be read or written; file handles cannot be queried as directories.
    let mut rd_dir = build_read_req(7, sid, tid, dir_fid, 0, 16);
    sign(&mut rd_dir, &key);
    assert_eq!(
        srv.handle_frame(&rd_dir, &mut store, 606).header.status,
        NtStatus::InvalidParameter as u32
    );
    let mut wr_dir = build_write_req(8, sid, tid, dir_fid, 0, b"nope");
    sign(&mut wr_dir, &key);
    assert_eq!(
        srv.handle_frame(&wr_dir, &mut store, 607).header.status,
        NtStatus::AccessDenied as u32
    );
    let mut qd_file = build_query_dir_req(9, sid, tid, fid);
    sign(&mut qd_file, &key);
    assert_eq!(
        srv.handle_frame(&qd_file, &mut store, 608).header.status,
        NtStatus::InvalidParameter as u32
    );
}

#[test]
fn write_preserves_existing_metadata_and_content_type() {
    let mut srv = Smb3Server::new(ShareTable::zima_defaults(), TEST_SECRET);
    let mut store = MemoryStorage::new();
    store.create_bucket("media", 1).unwrap();
    let mut meta = BTreeMap::new();
    meta.insert(String::from("x-amz-meta-owner"), String::from("alice"));
    meta.insert(String::from("x-amz-meta-tag"), String::from("preserve-me"));
    store
        .put_object(
            "media",
            "notes/poster.txt",
            "text/plain; charset=utf-8",
            meta,
            b"hello world".to_vec(),
            2,
        )
        .unwrap();

    let (sid, key) = open_session(&mut srv, &mut store, "alice");
    let tid = connect_tree(&mut srv, &mut store, sid, &key, r"\\zima\media");
    let fid = create_handle(&mut srv, &mut store, sid, tid, &key, "notes/poster.txt", false, false);

    let mut wr = build_write_req(1, sid, tid, fid, 6, b"vault");
    sign(&mut wr, &key);
    let resp = srv.handle_frame(&wr, &mut store, 700);
    assert_eq!(resp.header.status, NtStatus::Success as u32);
    verify_resp_sig(&resp, &key);

    let obj = store.get_object("media", "notes/poster.txt", None).unwrap();
    assert_eq!(obj.data, b"hello vault");
    assert_eq!(obj.meta.content_type, "text/plain; charset=utf-8");
    assert_eq!(
        obj.meta.metadata.get("x-amz-meta-owner").map(String::as_str),
        Some("alice")
    );
    assert_eq!(
        obj.meta.metadata.get("x-amz-meta-tag").map(String::as_str),
        Some("preserve-me")
    );
}

#[test]
fn malformed_negotiate_and_netbios_frames_rejected() {
    let mut srv = Smb3Server::new(ShareTable::zima_defaults(), TEST_SECRET);
    let mut store = MemoryStorage::new();

    // Wrong StructureSize in Negotiate.
    let mut bad_struct = build_negotiate_req(1, &[SmbDialect::Smb311]);
    bad_struct.payload[0] = 4;
    bad_struct.payload[1] = 0;
    assert_eq!(
        srv.handle_frame(&bad_struct, &mut store, 800).header.status,
        NtStatus::InvalidParameter as u32
    );

    // Dialect count exceeding payload length.
    let mut bad_count = build_negotiate_req(2, &[SmbDialect::Smb311]);
    bad_count.payload[2..4].copy_from_slice(&u16::MAX.to_le_bytes());
    assert_eq!(
        srv.handle_frame(&bad_count, &mut store, 801).header.status,
        NtStatus::InvalidParameter as u32
    );

    // Truncated NetBIOS header / short length (< SMB2_HEADER_LEN).
    let mut short = vec![0x00, 0x00, 0x00, 10];
    short.extend_from_slice(&[0u8; SMB2_HEADER_LEN]);
    assert!(decode_netbios_frame(&short).is_none());

    // Oversized NetBIOS frame (> 24-bit limit) rejected without silent truncation.
    let huge = SmbFrame {
        header: Smb2Header::new_request(SmbCommand::Write, 3, 0, 0),
        payload: vec![0u8; 0x0100_0000],
    };
    assert!(try_encode_netbios_frame(&huge).is_none());

    // Negotiated dialect cannot be downgraded after initial negotiation.
    let neg_hi = srv.handle_frame(&build_negotiate_req(4, &[SmbDialect::Smb311]), &mut store, 802);
    assert_eq!(neg_hi.header.status, NtStatus::Success as u32);
    assert_eq!(srv.negotiated_dialect(), SmbDialect::Smb311);
    let neg_lo = srv.handle_frame(&build_negotiate_req(5, &[SmbDialect::Smb202]), &mut store, 803);
    assert_eq!(neg_lo.header.status, NtStatus::NotSupported as u32);
    assert_eq!(srv.negotiated_dialect(), SmbDialect::Smb311);
}
