// SPDX-License-Identifier: GPL-3.0-only
//! Loopback TCP host integration tests for `sex-share`:
//! - SMB2/3 negotiate + NTLMv2 session setup + guest rejection + Leeloo keychain
//!   host policy + tree connect + query directory + chunked file read + path traversal
//! - Read-only NFSv3/MOUNTv3 and NFSv4 COMPOUND over ONC RPC record marking.

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::thread;

use sex_share::nfs::{
    NfsConfig, NfsV3Client, NfsV4Client, XdrReader, XdrWriter, MOUNTPROC3_MNT, MOUNTPROC3_UMNT,
    NFSPROC3_GETATTR, NFSPROC3_LOOKUP, NFSPROC3_READ, NFSPROC3_READDIRPLUS, NFSPROC4_COMPOUND,
    OP4_GETATTR, OP4_LOOKUP, OP4_PUTROOTFH, OP4_READ, OP4_READDIR, PROG_MOUNT, PROG_NFS,
};
use sex_share::smb::{
    SmbClient, SmbConfig, SmbCredentials, CMD_CLOSE, CMD_CREATE, CMD_NEGOTIATE, CMD_QUERY_DIRECTORY,
    CMD_READ, CMD_SESSION_SETUP, CMD_TREE_CONNECT, CMD_TREE_DISCONNECT, DIALECT_302,
    SMB2_NEGOTIATE_SIGNING_ENABLED, SMB2_SESSION_FLAG_IS_GUEST, STATUS_MORE_PROCESSING_REQUIRED,
    STATUS_NO_MORE_FILES, STATUS_OBJECT_NAME_NOT_FOUND, STATUS_SUCCESS,
};
use sex_share::{EntryKind, Result, ShareError, ShareStream};

struct TcpBridge(TcpStream);

impl ShareStream for TcpBridge {
    fn write_all(&mut self, bytes: &[u8]) -> Result<()> {
        self.0.write_all(bytes).map_err(|e| ShareError::Transport(e.to_string()))
    }

    fn read(&mut self, buf: &mut [u8]) -> Result<usize> {
        self.0.read(buf).map_err(|e| ShareError::Transport(e.to_string()))
    }
}

fn read_nb(s: &mut TcpStream) -> Vec<u8> {
    let mut hdr = [0u8; 4];
    s.read_exact(&mut hdr).unwrap();
    let len = ((hdr[1] as usize) << 16) | ((hdr[2] as usize) << 8) | (hdr[3] as usize);
    let mut body = vec![0u8; len];
    s.read_exact(&mut body).unwrap();
    body
}

fn write_nb(s: &mut TcpStream, body: &[u8]) {
    let len = body.len();
    let hdr = [0u8, ((len >> 16) & 0xff) as u8, ((len >> 8) & 0xff) as u8, (len & 0xff) as u8];
    s.write_all(&hdr).unwrap();
    s.write_all(body).unwrap();
}

fn smb2_resp_hdr(cmd: u16, status: u32, msg_id: u64, sess_id: u64, tree_id: u32) -> [u8; 64] {
    let mut h = [0u8; 64];
    h[0..4].copy_from_slice(&[0xFE, b'S', b'M', b'B']);
    h[4..6].copy_from_slice(&64u16.to_le_bytes());
    h[8..12].copy_from_slice(&status.to_le_bytes());
    h[12..14].copy_from_slice(&cmd.to_le_bytes());
    h[16..20].copy_from_slice(&1u32.to_le_bytes()); // SERVER_TO_REDIR
    h[24..32].copy_from_slice(&msg_id.to_le_bytes());
    h[36..40].copy_from_slice(&tree_id.to_le_bytes());
    h[40..48].copy_from_slice(&sess_id.to_le_bytes());
    h
}

fn utf16(s: &str) -> Vec<u8> {
    s.encode_utf16().flat_map(|u| u.to_le_bytes()).collect()
}

fn spawn_smb_server(guest_flag: bool) -> (std::net::SocketAddr, thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = thread::spawn(move || {
        let (mut s, _) = listener.accept().unwrap();
        let file_bytes = b"Hello from SexOS SMB2/3 share!";
        let mut dir_sent = false;
        loop {
            let mut nb = [0u8; 4];
            if s.read_exact(&mut nb).is_err() {
                break;
            }
            let len = ((nb[1] as usize) << 16) | ((nb[2] as usize) << 8) | (nb[3] as usize);
            let mut req = vec![0u8; len];
            s.read_exact(&mut req).unwrap();
            let cmd = u16::from_le_bytes([req[12], req[13]]);
            let msg_id = u64::from_le_bytes(req[24..32].try_into().unwrap());
            let sess_id = u64::from_le_bytes(req[40..48].try_into().unwrap());
            let tree_id = u32::from_le_bytes(req[36..40].try_into().unwrap());

            match cmd {
                CMD_NEGOTIATE => {
                    let mut resp = smb2_resp_hdr(cmd, STATUS_SUCCESS, msg_id, 0, 0).to_vec();
                    let mut body = vec![0u8; 64];
                    body[0..2].copy_from_slice(&65u16.to_le_bytes());
                    body[2..4].copy_from_slice(&SMB2_NEGOTIATE_SIGNING_ENABLED.to_le_bytes());
                    body[4..6].copy_from_slice(&DIALECT_302.to_le_bytes());
                    body[32..36].copy_from_slice(&65536u32.to_le_bytes());
                    resp.extend_from_slice(&body);
                    write_nb(&mut s, &resp);
                }
                CMD_SESSION_SETUP => {
                    let sec_off = u16::from_le_bytes([req[64 + 12], req[64 + 13]]) as usize;
                    let sec_len = u16::from_le_bytes([req[64 + 14], req[64 + 15]]) as usize;
                    let ntlm = &req[sec_off..sec_off + sec_len];
                    let msg_type = u32::from_le_bytes(ntlm[8..12].try_into().unwrap());
                    if msg_type == 1 {
                        let mut ch = vec![0u8; 48];
                        ch[0..8].copy_from_slice(b"NTLMSSP\0");
                        ch[8..12].copy_from_slice(&2u32.to_le_bytes());
                        ch[20..24].copy_from_slice(&0x2088_0201u32.to_le_bytes());
                        ch[24..32].copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
                        let mut resp = smb2_resp_hdr(cmd, STATUS_MORE_PROCESSING_REQUIRED, msg_id, 0x1122_3344, 0).to_vec();
                        let mut body = vec![0u8; 8 + ch.len()];
                        body[0..2].copy_from_slice(&9u16.to_le_bytes());
                        body[4..6].copy_from_slice(&((64 + 8) as u16).to_le_bytes());
                        body[6..8].copy_from_slice(&(ch.len() as u16).to_le_bytes());
                        body[8..].copy_from_slice(&ch);
                        resp.extend_from_slice(&body);
                        write_nb(&mut s, &resp);
                    } else {
                        let mut resp = smb2_resp_hdr(cmd, STATUS_SUCCESS, msg_id, sess_id, 0).to_vec();
                        let mut body = vec![0u8; 8];
                        body[0..2].copy_from_slice(&9u16.to_le_bytes());
                        let flags = if guest_flag { SMB2_SESSION_FLAG_IS_GUEST } else { 0 };
                        body[2..4].copy_from_slice(&flags.to_le_bytes());
                        resp.extend_from_slice(&body);
                        write_nb(&mut s, &resp);
                    }
                }
                CMD_TREE_CONNECT => {
                    let mut resp = smb2_resp_hdr(cmd, STATUS_SUCCESS, msg_id, sess_id, 7).to_vec();
                    resp.extend_from_slice(&vec![0u8; 16]);
                    write_nb(&mut s, &resp);
                }
                CMD_CREATE => {
                    let name_off = u16::from_le_bytes([req[64 + 44], req[64 + 45]]) as usize;
                    let name_len = u16::from_le_bytes([req[64 + 46], req[64 + 47]]) as usize;
                    let name_bytes = &req[name_off..name_off + name_len];
                    let units: Vec<u16> = name_bytes.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
                    let name = String::from_utf16(&units).unwrap();
                    let is_dir = name.is_empty() || name == "docs";
                    let is_file = name == "hello.txt" || name == "docs\\readme.md";
                    if !is_dir && !is_file {
                        let mut resp = smb2_resp_hdr(cmd, STATUS_OBJECT_NAME_NOT_FOUND, msg_id, sess_id, tree_id).to_vec();
                        resp.extend_from_slice(&vec![0u8; 8]);
                        write_nb(&mut s, &resp);
                        continue;
                    }
                    let mut resp = smb2_resp_hdr(cmd, STATUS_SUCCESS, msg_id, sess_id, tree_id).to_vec();
                    let mut body = vec![0u8; 88];
                    body[0..2].copy_from_slice(&89u16.to_le_bytes());
                    if is_dir {
                        body[56..60].copy_from_slice(&0x10u32.to_le_bytes());
                        body[64] = 1; // FID dir
                    } else {
                        body[48..56].copy_from_slice(&(file_bytes.len() as u64).to_le_bytes());
                        body[56..60].copy_from_slice(&0x80u32.to_le_bytes());
                        body[64] = 2; // FID file
                    }
                    resp.extend_from_slice(&body);
                    write_nb(&mut s, &resp);
                }
                CMD_QUERY_DIRECTORY => {
                    if dir_sent {
                        let mut resp = smb2_resp_hdr(cmd, STATUS_NO_MORE_FILES, msg_id, sess_id, tree_id).to_vec();
                        resp.extend_from_slice(&vec![0u8; 8]);
                        write_nb(&mut s, &resp);
                        dir_sent = false;
                        continue;
                    }
                    dir_sent = true;
                    let n1 = utf16("docs");
                    let n2 = utf16("hello.txt");
                    let e1_len = (104 + n1.len() + 7) & !7;
                    let e2_len = 104 + n2.len();
                    let mut d = vec![0u8; e1_len + e2_len];
                    d[0..4].copy_from_slice(&(e1_len as u32).to_le_bytes());
                    d[56..60].copy_from_slice(&0x10u32.to_le_bytes());
                    d[60..64].copy_from_slice(&(n1.len() as u32).to_le_bytes());
                    d[104..104 + n1.len()].copy_from_slice(&n1);

                    d[e1_len + 40..e1_len + 48].copy_from_slice(&(file_bytes.len() as u64).to_le_bytes());
                    d[e1_len + 56..e1_len + 60].copy_from_slice(&0x80u32.to_le_bytes());
                    d[e1_len + 60..e1_len + 64].copy_from_slice(&(n2.len() as u32).to_le_bytes());
                    d[e1_len + 104..e1_len + 104 + n2.len()].copy_from_slice(&n2);

                    let mut resp = smb2_resp_hdr(cmd, STATUS_SUCCESS, msg_id, sess_id, tree_id).to_vec();
                    let mut body = vec![0u8; 8 + d.len()];
                    body[0..2].copy_from_slice(&9u16.to_le_bytes());
                    body[2..4].copy_from_slice(&((64 + 8) as u16).to_le_bytes());
                    body[4..8].copy_from_slice(&(d.len() as u32).to_le_bytes());
                    body[8..].copy_from_slice(&d);
                    resp.extend_from_slice(&body);
                    write_nb(&mut s, &resp);
                }
                CMD_READ => {
                    let req_len = u32::from_le_bytes(req[64 + 4..64 + 8].try_into().unwrap()) as usize;
                    let req_off = u64::from_le_bytes(req[64 + 8..64 + 16].try_into().unwrap()) as usize;
                    let slice = &file_bytes[req_off.min(file_bytes.len())..(req_off + req_len).min(file_bytes.len())];
                    let mut resp = smb2_resp_hdr(cmd, STATUS_SUCCESS, msg_id, sess_id, tree_id).to_vec();
                    let mut body = vec![0u8; 16 + slice.len()];
                    body[0..2].copy_from_slice(&17u16.to_le_bytes());
                    body[2] = (64 + 16) as u8;
                    body[4..8].copy_from_slice(&(slice.len() as u32).to_le_bytes());
                    body[16..].copy_from_slice(slice);
                    resp.extend_from_slice(&body);
                    write_nb(&mut s, &resp);
                }
                CMD_CLOSE | CMD_TREE_DISCONNECT => {
                    let mut resp = smb2_resp_hdr(cmd, STATUS_SUCCESS, msg_id, sess_id, tree_id).to_vec();
                    resp.extend_from_slice(&vec![0u8; 60]);
                    write_nb(&mut s, &resp);
                    if cmd == CMD_TREE_DISCONNECT {
                        break;
                    }
                }
                _ => break,
            }
        }
    });
    (addr, handle)
}

#[test]
fn smb2_3_loopback_browse_read_keychain_and_guest_rejection() {
    // 1. Empty / guest credentials refused before connecting.
    let l0 = TcpListener::bind("127.0.0.1:0").unwrap();
    let a0 = l0.local_addr().unwrap();
    let stream0 = TcpBridge(TcpStream::connect(a0).unwrap());
    let bad_cfg = SmbConfig::new("nas.lab.example", "public", SmbCredentials::new("", "guest", b""));
    assert_eq!(SmbClient::connect(stream0, bad_cfg).err(), Some(ShareError::CredentialsRequired));

    // 2. Leeloo keychain host mismatch rejected.
    let stream1 = TcpBridge(TcpStream::connect(a0).unwrap());
    let mut kc_bad = SmbConfig::new("rogue.evil.example", "public", SmbCredentials::new("", "alice", b"pass").with_keychain("NAS_SMB"));
    kc_bad.policy.require_keychain = true;
    kc_bad.keychain_hosts = Some("*.lab.example".into());
    assert_eq!(SmbClient::connect(stream1, kc_bad).err(), Some(ShareError::KeychainDenied));
    drop(l0);

    // 3. Server returning SMB2_SESSION_FLAG_IS_GUEST rejected by default.
    let (addr_g, hg) = spawn_smb_server(true);
    let stream_g = TcpBridge(TcpStream::connect(addr_g).unwrap());
    let cfg_g = SmbConfig::new("nas.lab.example", "public", SmbCredentials::new("", "alice", b"pass"));
    assert_eq!(SmbClient::connect(stream_g, cfg_g).err(), Some(ShareError::GuestRejected));
    hg.join().unwrap();

    // 4. Full authenticated SMB 3.0.2 browse + stat + read + traversal rejection.
    let (addr, h) = spawn_smb_server(false);
    let stream = TcpBridge(TcpStream::connect(addr).unwrap());
    let mut cfg = SmbConfig::new("nas.lab.example", "public", SmbCredentials::new("WORKGROUP", "alice", b"secret-pw").with_keychain("NAS_SMB"));
    cfg.policy.require_keychain = true;
    cfg.keychain_hosts = Some("*.lab.example".into());

    let mut client = SmbClient::connect(stream, cfg).unwrap();
    assert_eq!(client.dialect(), DIALECT_302);
    let entries = client.list("").unwrap();
    assert_eq!(entries.len(), 2);
    assert_eq!(entries[0].name, "docs");
    assert_eq!(entries[0].kind, EntryKind::Dir);
    assert_eq!(entries[1].name, "hello.txt");
    assert_eq!(entries[1].size, 30);

    let st = client.stat("hello.txt").unwrap();
    assert_eq!(st.kind, EntryKind::File);
    assert_eq!(st.size, 30);

    let bytes = client.read("hello.txt", 0, 100).unwrap();
    assert_eq!(bytes, b"Hello from SexOS SMB2/3 share!");

    assert_eq!(client.read("../etc/passwd", 0, 16), Err(ShareError::InvalidPath));
    assert_eq!(client.list("docs/../secret"), Err(ShareError::InvalidPath));
    assert_eq!(client.stat("missing.bin"), Err(ShareError::NotFound));

    client.disconnect().unwrap();
    h.join().unwrap();
}

fn read_rpc(s: &mut TcpStream) -> Option<Vec<u8>> {
    let mut hdr = [0u8; 4];
    s.read_exact(&mut hdr).ok()?;
    let len = (u32::from_be_bytes(hdr) & 0x7FFF_FFFF) as usize;
    let mut buf = vec![0u8; len];
    s.read_exact(&mut buf).ok()?;
    Some(buf)
}

fn write_rpc_reply(s: &mut TcpStream, xid: u32, payload: &[u8]) {
    let mut w = XdrWriter::new();
    w.u32(xid);
    w.u32(1); // REPLY
    w.u32(0); // MSG_ACCEPTED
    w.u32(0); // AUTH_NONE
    w.u32(0);
    w.u32(0); // SUCCESS
    let mut out = w.into_vec();
    out.extend_from_slice(payload);
    let mark = 0x8000_0000u32 | (out.len() as u32);
    s.write_all(&mark.to_be_bytes()).unwrap();
    s.write_all(&out).unwrap();
}

#[test]
fn nfsv3_and_nfsv4_loopback_mount_browse_and_read() {
    let _ = read_nb;
    // --- NFSv3 + MOUNTv3 loopback test ---
    let l3 = TcpListener::bind("127.0.0.1:0").unwrap();
    let a3 = l3.local_addr().unwrap();
    let h3 = thread::spawn(move || {
        let (mut s, _) = l3.accept().unwrap();
        let data = b"NFSv3 loopback file contents!";
        while let Some(msg) = read_rpc(&mut s) {
            let mut r = XdrReader::new(&msg);
            let xid = r.u32().unwrap();
            let _call = r.u32().unwrap();
            let _rpcv = r.u32().unwrap();
            let prog = r.u32().unwrap();
            let _vers = r.u32().unwrap();
            let proc_id = r.u32().unwrap();
            let _cred_f = r.u32().unwrap();
            let _cred_b = r.opaque(400).unwrap();
            let _verf_f = r.u32().unwrap();
            let _verf_b = r.opaque(400).unwrap();

            let mut w = XdrWriter::new();
            match (prog, proc_id) {
                (PROG_MOUNT, MOUNTPROC3_MNT) => {
                    w.u32(0);
                    w.opaque(b"ROOTFH3");
                }
                (PROG_MOUNT, MOUNTPROC3_UMNT) => {}
                (PROG_NFS, NFSPROC3_LOOKUP) => {
                    let _fh = r.opaque(64).unwrap();
                    let name = r.string(255).unwrap();
                    if name == "notes.txt" {
                        w.u32(0);
                        w.opaque(b"FILEFH3");
                    } else {
                        w.u32(2); // NOENT
                    }
                }
                (PROG_NFS, NFSPROC3_GETATTR) => {
                    w.u32(0);
                    w.u32(1); // REG
                    w.u32(0o644);
                    w.u32(1); w.u32(1000); w.u32(1000);
                    w.u64(data.len() as u64);
                    w.u64(4096);
                    w.u32(0); w.u32(0); w.u64(1); w.u64(42);
                    w.u32(0); w.u32(0); w.u32(1_760_000_000); w.u32(0); w.u32(0); w.u32(0);
                }
                (PROG_NFS, NFSPROC3_READDIRPLUS) => {
                    w.u32(0);
                    w.bool(false);
                    w.fixed_opaque(&[1; 8]);
                    w.bool(true);
                    w.u64(42);
                    w.string("notes.txt");
                    w.u64(1);
                    w.bool(true);
                    w.u32(1); w.u32(0o644); w.u32(1); w.u32(0); w.u32(0);
                    w.u64(data.len() as u64); w.u64(4096); w.u32(0); w.u32(0); w.u64(1); w.u64(42);
                    w.u32(0); w.u32(0); w.u32(1_760_000_000); w.u32(0); w.u32(0); w.u32(0);
                    w.bool(false);
                    w.bool(false); // no more entries
                    w.bool(true);  // eof
                }
                (PROG_NFS, NFSPROC3_READ) => {
                    w.u32(0);
                    w.bool(false);
                    w.u32(data.len() as u32);
                    w.bool(true); // eof
                    w.opaque(data);
                }
                _ => break,
            }
            write_rpc_reply(&mut s, xid, &w.into_vec());
            if prog == PROG_MOUNT && proc_id == MOUNTPROC3_UMNT {
                break;
            }
        }
    });

    let s3 = TcpBridge(TcpStream::connect(a3).unwrap());
    let mut nfs3 = NfsV3Client::mount(s3, &NfsConfig::v3("export")).unwrap();
    let list3 = nfs3.list("").unwrap();
    assert_eq!(list3.len(), 1);
    assert_eq!(list3[0].name, "notes.txt");
    assert_eq!(list3[0].kind, EntryKind::File);
    assert_eq!(nfs3.stat("notes.txt").unwrap().size, 29);
    assert_eq!(nfs3.read("notes.txt", 0, 100).unwrap(), b"NFSv3 loopback file contents!");
    assert_eq!(nfs3.read("../shadow", 0, 10), Err(ShareError::InvalidPath));
    nfs3.unmount().unwrap();
    h3.join().unwrap();

    // --- NFSv4 COMPOUND loopback test ---
    let l4 = TcpListener::bind("127.0.0.1:0").unwrap();
    let a4 = l4.local_addr().unwrap();
    let h4 = thread::spawn(move || {
        let (mut s, _) = l4.accept().unwrap();
        let data = b"NFSv4 compound payload!";
        while let Some(msg) = read_rpc(&mut s) {
            let mut r = XdrReader::new(&msg);
            let xid = r.u32().unwrap();
            let _call = r.u32().unwrap();
            let _rpcv = r.u32().unwrap();
            let _prog = r.u32().unwrap();
            let _vers = r.u32().unwrap();
            let proc_id = r.u32().unwrap();
            assert_eq!(proc_id, NFSPROC4_COMPOUND);
            let _cred_f = r.u32().unwrap();
            let _cred_b = r.opaque(400).unwrap();
            let _verf_f = r.u32().unwrap();
            let _verf_b = r.opaque(400).unwrap();

            let _tag = r.string(256).unwrap();
            let _minor = r.u32().unwrap();
            let op_count = r.u32().unwrap();
            let mut ops = Vec::new();
            for _ in 0..op_count {
                let op = r.u32().unwrap();
                match op {
                    OP4_PUTROOTFH => {}
                    OP4_LOOKUP => { let _ = r.string(255).unwrap(); }
                    OP4_GETATTR => {
                        let n = r.u32().unwrap();
                        for _ in 0..n { let _ = r.u32().unwrap(); }
                    }
                    OP4_READDIR => {
                        let _ = r.u64().unwrap();
                        let _ = r.fixed(8).unwrap();
                        let _ = r.u32().unwrap();
                        let _ = r.u32().unwrap();
                        let n = r.u32().unwrap();
                        for _ in 0..n { let _ = r.u32().unwrap(); }
                    }
                    OP4_READ => {
                        let _ = r.fixed(16).unwrap();
                        let _ = r.u64().unwrap();
                        let _ = r.u32().unwrap();
                    }
                    _ => {}
                }
                ops.push(op);
            }

            let mut w = XdrWriter::new();
            w.u32(0); // overall status
            w.string("sexos");
            w.u32(ops.len() as u32);
            for op in ops {
                w.u32(op);
                w.u32(0);
                match op {
                    OP4_READDIR => {
                        w.fixed_opaque(&[2; 8]);
                        w.bool(true);
                        w.u64(1);
                        w.string("data.bin");
                        w.u32(2);
                        w.u32((1 << 1) | (1 << 4));
                        w.u32(1 << (53 - 32));
                        let mut av = XdrWriter::new();
                        av.u32(1); // REG
                        av.u64(data.len() as u64);
                        av.u64(1_760_000_000);
                        av.u32(0);
                        w.opaque(&av.into_vec());
                        w.bool(false);
                        w.bool(true);
                    }
                    OP4_GETATTR => {
                        w.u32(2);
                        w.u32((1 << 1) | (1 << 4));
                        w.u32(1 << (53 - 32));
                        let mut av = XdrWriter::new();
                        av.u32(1);
                        av.u64(data.len() as u64);
                        av.u64(1_760_000_000);
                        av.u32(0);
                        w.opaque(&av.into_vec());
                    }
                    OP4_READ => {
                        w.bool(true);
                        w.opaque(data);
                    }
                    _ => {}
                }
            }
            write_rpc_reply(&mut s, xid, &w.into_vec());
        }
    });

    let s4 = TcpBridge(TcpStream::connect(a4).unwrap());
    let mut nfs4 = NfsV4Client::connect(s4, &NfsConfig::v4("export")).unwrap();
    let list4 = nfs4.list("").unwrap();
    assert_eq!(list4.len(), 1);
    assert_eq!(list4[0].name, "data.bin");
    assert_eq!(list4[0].size, data_len());
    assert_eq!(nfs4.stat("data.bin").unwrap().kind, EntryKind::File);
    assert_eq!(nfs4.read("data.bin", 0, 100).unwrap(), b"NFSv4 compound payload!");
    assert_eq!(nfs4.read("../etc/passwd", 0, 10), Err(ShareError::InvalidPath));
    drop(nfs4);
    h4.join().unwrap();
}

fn data_len() -> u64 {
    b"NFSv4 compound payload!".len() as u64
}

#[test]
fn smb_enforces_signing_dots_page_continuation_and_name_sanitization() {
    // 1. require_signing=true MUST reject an unsigned TREE_CONNECT response (downgrade bypass).
    let l1 = TcpListener::bind("127.0.0.1:0").unwrap();
    let a1 = l1.local_addr().unwrap();
    let h1 = thread::spawn(move || {
        let (mut s, _) = l1.accept().unwrap();
        for step in 0..4 {
            let req = read_nb(&mut s);
            let cmd = u16::from_le_bytes([req[12], req[13]]);
            let msg_id = u64::from_le_bytes(req[24..32].try_into().unwrap());
            let sess_id = u64::from_le_bytes(req[40..48].try_into().unwrap());
            match (step, cmd) {
                (0, CMD_NEGOTIATE) => {
                    let mut resp = smb2_resp_hdr(cmd, STATUS_SUCCESS, msg_id, 0, 0).to_vec();
                    let mut body = vec![0u8; 64];
                    body[0..2].copy_from_slice(&65u16.to_le_bytes());
                    body[2..4].copy_from_slice(&0x0003u16.to_le_bytes()); // SIGNING_ENABLED | REQUIRED
                    body[4..6].copy_from_slice(&DIALECT_302.to_le_bytes());
                    body[32..36].copy_from_slice(&65536u32.to_le_bytes());
                    resp.extend_from_slice(&body);
                    write_nb(&mut s, &resp);
                }
                (1, CMD_SESSION_SETUP) => {
                    let mut ch = vec![0u8; 48];
                    ch[0..8].copy_from_slice(b"NTLMSSP\0");
                    ch[8..12].copy_from_slice(&2u32.to_le_bytes());
                    ch[24..32].copy_from_slice(&[9; 8]);
                    let mut resp = smb2_resp_hdr(cmd, STATUS_MORE_PROCESSING_REQUIRED, msg_id, 0x99, 0).to_vec();
                    let mut body = vec![0u8; 8 + ch.len()];
                    body[0..2].copy_from_slice(&9u16.to_le_bytes());
                    body[4..6].copy_from_slice(&72u16.to_le_bytes());
                    body[6..8].copy_from_slice(&(ch.len() as u16).to_le_bytes());
                    body[8..].copy_from_slice(&ch);
                    resp.extend_from_slice(&body);
                    write_nb(&mut s, &resp);
                }
                (2, CMD_SESSION_SETUP) => {
                    let mut resp = smb2_resp_hdr(cmd, STATUS_SUCCESS, msg_id, sess_id, 0).to_vec();
                    resp.extend_from_slice(&[9, 0, 0, 0, 0, 0, 0, 0]);
                    write_nb(&mut s, &resp);
                }
                (3, CMD_TREE_CONNECT) => {
                    // Unsigned reply (flags lack SMB2_FLAGS_SIGNED) despite require_signing!
                    let mut resp = smb2_resp_hdr(cmd, STATUS_SUCCESS, msg_id, sess_id, 7).to_vec();
                    resp.extend_from_slice(&vec![0u8; 16]);
                    write_nb(&mut s, &resp);
                }
                _ => break,
            }
        }
    });
    let mut cfg = SmbConfig::new("nas.lab.example", "public", SmbCredentials::new("", "alice", b"secret"));
    cfg.policy.require_signing = true;
    assert_eq!(SmbClient::connect(TcpBridge(TcpStream::connect(a1).unwrap()), cfg).err(), Some(ShareError::AuthFailed));
    h1.join().unwrap();

    // 2. `.` / `..`-only first QueryDirectory page continues to page 2; hostile `../pwn` name rejected.
    let l2 = TcpListener::bind("127.0.0.1:0").unwrap();
    let a2 = l2.local_addr().unwrap();
    let h2 = thread::spawn(move || {
        let (mut s, _) = l2.accept().unwrap();
        let mut dir_page = 0usize;
        loop {
            let mut nb = [0u8; 4];
            if s.read_exact(&mut nb).is_err() {
                break;
            }
            let len = ((nb[1] as usize) << 16) | ((nb[2] as usize) << 8) | (nb[3] as usize);
            let mut req = vec![0u8; len];
            s.read_exact(&mut req).unwrap();
            let cmd = u16::from_le_bytes([req[12], req[13]]);
            let msg_id = u64::from_le_bytes(req[24..32].try_into().unwrap());
            let sess_id = u64::from_le_bytes(req[40..48].try_into().unwrap());
            let tree_id = u32::from_le_bytes(req[36..40].try_into().unwrap());
            match cmd {
                CMD_NEGOTIATE => {
                    let mut resp = smb2_resp_hdr(cmd, STATUS_SUCCESS, msg_id, 0, 0).to_vec();
                    let mut body = vec![0u8; 64];
                    body[0..2].copy_from_slice(&65u16.to_le_bytes());
                    body[2..4].copy_from_slice(&SMB2_NEGOTIATE_SIGNING_ENABLED.to_le_bytes());
                    body[4..6].copy_from_slice(&DIALECT_302.to_le_bytes());
                    body[32..36].copy_from_slice(&65536u32.to_le_bytes());
                    resp.extend_from_slice(&body);
                    write_nb(&mut s, &resp);
                }
                CMD_SESSION_SETUP => {
                    let sec_off = u16::from_le_bytes([req[64 + 12], req[64 + 13]]) as usize;
                    let sec_len = u16::from_le_bytes([req[64 + 14], req[64 + 15]]) as usize;
                    let ntlm = &req[sec_off..sec_off + sec_len];
                    if u32::from_le_bytes(ntlm[8..12].try_into().unwrap()) == 1 {
                        let mut ch = vec![0u8; 48];
                        ch[0..8].copy_from_slice(b"NTLMSSP\0");
                        ch[8..12].copy_from_slice(&2u32.to_le_bytes());
                        ch[24..32].copy_from_slice(&[1; 8]);
                        let mut resp = smb2_resp_hdr(cmd, STATUS_MORE_PROCESSING_REQUIRED, msg_id, 0x10, 0).to_vec();
                        let mut body = vec![0u8; 8 + ch.len()];
                        body[0..2].copy_from_slice(&9u16.to_le_bytes());
                        body[4..6].copy_from_slice(&72u16.to_le_bytes());
                        body[6..8].copy_from_slice(&(ch.len() as u16).to_le_bytes());
                        body[8..].copy_from_slice(&ch);
                        resp.extend_from_slice(&body);
                        write_nb(&mut s, &resp);
                    } else {
                        let mut resp = smb2_resp_hdr(cmd, STATUS_SUCCESS, msg_id, sess_id, 0).to_vec();
                        resp.extend_from_slice(&[9, 0, 0, 0, 0, 0, 0, 0]);
                        write_nb(&mut s, &resp);
                    }
                }
                CMD_TREE_CONNECT => {
                    let mut resp = smb2_resp_hdr(cmd, STATUS_SUCCESS, msg_id, sess_id, 7).to_vec();
                    resp.extend_from_slice(&vec![0u8; 16]);
                    write_nb(&mut s, &resp);
                }
                CMD_CREATE => {
                    let mut resp = smb2_resp_hdr(cmd, STATUS_SUCCESS, msg_id, sess_id, tree_id).to_vec();
                    let mut body = vec![0u8; 88];
                    body[0..2].copy_from_slice(&89u16.to_le_bytes());
                    body[56..60].copy_from_slice(&0x10u32.to_le_bytes());
                    body[64] = 1;
                    resp.extend_from_slice(&body);
                    write_nb(&mut s, &resp);
                }
                CMD_QUERY_DIRECTORY => {
                    let page_names: Option<&[&str]> = match dir_page {
                        0 => Some(&[".", ".."]),
                        1 => Some(&["real.txt"]),
                        2 => {
                            let mut resp = smb2_resp_hdr(cmd, STATUS_NO_MORE_FILES, msg_id, sess_id, tree_id).to_vec();
                            resp.extend_from_slice(&vec![0u8; 8]);
                            write_nb(&mut s, &resp);
                            dir_page += 1;
                            continue;
                        }
                        3 => Some(&["../pwn"]),
                        _ => {
                            let mut resp = smb2_resp_hdr(cmd, STATUS_NO_MORE_FILES, msg_id, sess_id, tree_id).to_vec();
                            resp.extend_from_slice(&vec![0u8; 8]);
                            write_nb(&mut s, &resp);
                            dir_page += 1;
                            continue;
                        }
                    };
                    dir_page += 1;
                    if let Some(names) = page_names {
                        let mut d = Vec::new();
                        for (idx, name) in names.iter().enumerate() {
                            let n16 = utf16(name);
                            let elen = if idx + 1 == names.len() { 104 + n16.len() } else { (104 + n16.len() + 7) & !7 };
                            let mut ent = vec![0u8; elen];
                            if idx + 1 < names.len() {
                                ent[0..4].copy_from_slice(&(elen as u32).to_le_bytes());
                            }
                            ent[56..60].copy_from_slice(&0x80u32.to_le_bytes());
                            ent[60..64].copy_from_slice(&(n16.len() as u32).to_le_bytes());
                            ent[104..104 + n16.len()].copy_from_slice(&n16);
                            d.extend_from_slice(&ent);
                        }
                        let mut resp = smb2_resp_hdr(cmd, STATUS_SUCCESS, msg_id, sess_id, tree_id).to_vec();
                        let mut body = vec![0u8; 8 + d.len()];
                        body[0..2].copy_from_slice(&9u16.to_le_bytes());
                        body[2..4].copy_from_slice(&72u16.to_le_bytes());
                        body[4..8].copy_from_slice(&(d.len() as u32).to_le_bytes());
                        body[8..].copy_from_slice(&d);
                        resp.extend_from_slice(&body);
                        write_nb(&mut s, &resp);
                    }
                }
                CMD_CLOSE | CMD_TREE_DISCONNECT => {
                    let mut resp = smb2_resp_hdr(cmd, STATUS_SUCCESS, msg_id, sess_id, tree_id).to_vec();
                    resp.extend_from_slice(&vec![0u8; 60]);
                    write_nb(&mut s, &resp);
                    if cmd == CMD_TREE_DISCONNECT {
                        break;
                    }
                }
                _ => break,
            }
        }
    });
    let mut c2 = SmbClient::connect(
        TcpBridge(TcpStream::connect(a2).unwrap()),
        SmbConfig::new("nas.lab.example", "public", SmbCredentials::new("", "alice", b"secret")),
    ).unwrap();
    let list_ok = c2.list("").unwrap();
    assert_eq!(list_ok.len(), 1);
    assert_eq!(list_ok[0].name, "real.txt");
    assert_eq!(c2.list(""), Err(ShareError::InvalidPath));
    c2.disconnect().unwrap();
    h2.join().unwrap();
}

#[test]
fn nfs_guards_overflow_nonadvancing_cookie_and_hostile_names() {
    // 1. XdrReader::fixed overflow guard
    let mut xr = XdrReader::new(&[0u8; 8]);
    assert_eq!(xr.fixed(usize::MAX - 1), Err(ShareError::Protocol("XDR length overflow")));

    // 2. NFSv3 READDIRPLUS non-advancing cookie fails cleanly instead of looping forever.
    let l3 = TcpListener::bind("127.0.0.1:0").unwrap();
    let a3 = l3.local_addr().unwrap();
    let h3 = thread::spawn(move || {
        let (mut s, _) = l3.accept().unwrap();
        while let Some(msg) = read_rpc(&mut s) {
            let mut r = XdrReader::new(&msg);
            let xid = r.u32().unwrap();
            let _ = (r.u32().unwrap(), r.u32().unwrap());
            let prog = r.u32().unwrap();
            let _vers = r.u32().unwrap();
            let proc_id = r.u32().unwrap();
            let mut w = XdrWriter::new();
            match (prog, proc_id) {
                (PROG_MOUNT, MOUNTPROC3_MNT) => {
                    w.u32(0);
                    w.opaque(b"fh");
                }
                (PROG_NFS, NFSPROC3_READDIRPLUS) => {
                    w.u32(0);
                    w.bool(false);
                    w.fixed_opaque(&[1; 8]);
                    w.bool(true);
                    w.u64(1);
                    w.string("entry");
                    w.u64(0); // cookie never advances from 0!
                    w.bool(false);
                    w.bool(false);
                    w.bool(false);
                    w.bool(false); // eof=false
                }
                _ => break,
            }
            write_rpc_reply(&mut s, xid, &w.into_vec());
            if proc_id == NFSPROC3_READDIRPLUS {
                break;
            }
        }
    });
    let mut nfs3 = NfsV3Client::mount(TcpBridge(TcpStream::connect(a3).unwrap()), &NfsConfig::v3("export")).unwrap();
    assert_eq!(nfs3.list(""), Err(ShareError::Protocol("NFSv3 readdirplus failed to advance")));
    h3.join().unwrap();

    // 3. NFSv4 rejects oversized attr bitmap (> 8), clamps 1<<32 read length, and rejects '/' in entry names.
    let l4 = TcpListener::bind("127.0.0.1:0").unwrap();
    let a4 = l4.local_addr().unwrap();
    let h4 = thread::spawn(move || {
        let (mut s, _) = l4.accept().unwrap();
        let mut saw_read = false;
        while let Some(msg) = read_rpc(&mut s) {
            let mut r = XdrReader::new(&msg);
            let xid = r.u32().unwrap();
            let _ = (r.u32().unwrap(), r.u32().unwrap(), r.u32().unwrap(), r.u32().unwrap(), r.u32().unwrap());
            let _ = (r.u32().unwrap(), r.opaque(400).unwrap(), r.u32().unwrap(), r.opaque(400).unwrap());
            let _tag = r.string(256).unwrap();
            let _minor = r.u32().unwrap();
            let op_count = r.u32().unwrap();
            let mut ops = Vec::new();
            for _ in 0..op_count {
                let op = r.u32().unwrap();
                match op {
                    OP4_LOOKUP => { let _ = r.string(255).unwrap(); }
                    OP4_READDIR => {
                        let _ = (r.u64().unwrap(), r.fixed(8).unwrap(), r.u32().unwrap(), r.u32().unwrap());
                        let n = r.u32().unwrap();
                        for _ in 0..n { let _ = r.u32().unwrap(); }
                    }
                    OP4_READ => {
                        let _ = (r.fixed(16).unwrap(), r.u64().unwrap());
                        assert_eq!(r.u32().unwrap(), 65_536);
                        saw_read = true;
                    }
                    _ => {}
                }
                ops.push(op);
            }
            let mut w = XdrWriter::new();
            w.u32(0);
            w.string("sexos");
            w.u32(ops.len() as u32);
            for op in ops {
                w.u32(op);
                w.u32(0);
                if op == OP4_READ {
                    w.bool(true);
                    w.opaque(b"ok");
                } else if op == OP4_READDIR {
                    w.fixed_opaque(&[1; 8]);
                    w.bool(true);
                    w.u64(1);
                    w.string(if saw_read { "../escape" } else { "good" });
                    if saw_read {
                        // Valid bitmap, hostile name
                        w.u32(0);
                        w.opaque(&[]);
                    } else {
                        // Oversized bitmap (> 8 words)
                        w.u32(12);
                        for _ in 0..12 { w.u32(0); }
                        w.opaque(&[]);
                    }
                    w.bool(false);
                    w.bool(true);
                }
            }
            write_rpc_reply(&mut s, xid, &w.into_vec());
        }
    });
    let mut nfs4 = NfsV4Client::connect(TcpBridge(TcpStream::connect(a4).unwrap()), &NfsConfig::v4("export")).unwrap();
    assert_eq!(nfs4.list(""), Err(ShareError::Protocol("NFSv4 attr bitmap too large")));
    assert_eq!(nfs4.read("file.bin", 0, 1u64 << 32).unwrap(), b"ok");
    assert_eq!(nfs4.list(""), Err(ShareError::InvalidPath));
    drop(nfs4);
    h4.join().unwrap();
}
