// SPDX-License-Identifier: GPL-3.0-only
//! End-to-end Aftercare backup & restore host tests:
//! - Argon2id (`m=64 MiB, t=3`) + XChaCha20-Poly1305
//! - Incremental deduplicated backup & restore into clean directory with byte-for-byte SHA-256 verification
//! - Tamper / corruption detection (`check(true)` + fail-closed `restore`)
//! - Second local disk (`/mnt`-style `FsBackend`) AND remote Zima box (`PlaceBackend<WebDav>` + `PlaceBackend<Sftp>`)
use aftercare_core::{
    Backend, BackupOptions, Error, FsBackend, FsSink, FsSource, InitOptions, KdfParams,
    ParentChoice, PlaceBackend, Quiet, Repository, Timestamp,
};
use loom_remote::http::Http1;
use loom_remote::sftp::Sftp;
use loom_remote::webdav::{Auth as DavAuth, WebDav};
use loom_remote::{Connect, Error as RemoteError, Result as RemoteResult, Stream};
use rand_chacha::rand_core::SeedableRng;
use rand_chacha::ChaCha20Rng;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, VecDeque};
use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

static DIR_SEQ: AtomicU64 = AtomicU64::new(0);

fn temp_dir(tag: &str) -> PathBuf {
    let seq = DIR_SEQ.fetch_add(1, Ordering::Relaxed);
    let p = std::env::temp_dir().join(format!(
        "aftercare-mw5-n7-{tag}-{}-{seq}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&p);
    fs::create_dir_all(&p).unwrap();
    p
}

fn sha256_bytes(b: &[u8]) -> [u8; 32] {
    Sha256::digest(b).into()
}

fn sha256_file(p: &Path) -> [u8; 32] {
    sha256_bytes(&fs::read(p).unwrap())
}

fn build_home_fixture(home_root: &Path) -> BTreeMap<String, Vec<u8>> {
    let ann = home_root.join("ann");
    fs::create_dir_all(ann.join("docs")).unwrap();
    fs::create_dir_all(ann.join("photos")).unwrap();
    let mut expected = BTreeMap::new();
    let files: Vec<(&str, Vec<u8>)> = vec![
        ("docs/notes.txt", b"Aftercare Argon2id 64MiB t=3 encrypted backup notes\n".to_vec()),
        ("docs/empty.txt", Vec::new()),
        (
            "photos/raw.bin",
            (0..180_000u32)
                .map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8)
                .collect(),
        ),
    ];
    for (rel, data) in files {
        fs::write(ann.join(rel), &data).unwrap();
        expected.insert(rel.to_string(), data);
    }
    expected
}

fn verify_clean_restore(restore_dir: &Path, expected: &BTreeMap<String, Vec<u8>>) {
    let restored_ann = restore_dir.join("ann");
    for (rel, want_bytes) in expected {
        let rp = restored_ann.join(rel);
        assert!(rp.is_file(), "missing restored file {}", rp.display());
        assert_eq!(fs::read(&rp).unwrap(), *want_bytes, "byte mismatch for {rel}");
        assert_eq!(sha256_file(&rp), sha256_bytes(want_bytes), "sha256 mismatch for {rel}");
    }
}

fn run_backup_corrupt_restore_cycle<B: Backend>(
    mut make_backend: impl FnMut() -> B,
    kdf: KdfParams,
    tamper_pack: impl FnMut(),
) {
    let work = temp_dir("cycle");
    let home = work.join("home");
    let restore_ok = work.join("restore_ok");
    let restore_bad = work.join("restore_bad");
    fs::create_dir_all(&restore_ok).unwrap();
    fs::create_dir_all(&restore_bad).unwrap();

    let mut expected = build_home_fixture(&home);
    let src_ann = home.join("ann");
    let src_str = "/home/ann";

    let mut rng = ChaCha20Rng::seed_from_u64(0x5e_c0_5a_f7);
    let opts = InitOptions {
        kdf,
        ..Default::default()
    };
    let mut repo = Repository::init(make_backend(), b"zima-vault-passphrase", &mut rng, &opts).unwrap();

    // Backup 1
    let bo1 = BackupOptions {
        host: "sexos-x17".into(),
        time: Timestamp::from_secs(1_766_000_000),
        parent: ParentChoice::Latest,
        ..Default::default()
    };
    let mut fs_src = FsSource::new(&work);
    let (_id1, s1) = repo
        .backup(&mut fs_src, &["/home"], &bo1, &mut rng, &mut Quiet)
        .unwrap();
    assert_eq!(s1.summary.files_new, 3);

    // Modify one file and add one file -> incremental backup 2 reuses unchanged files.
    let extra = b"incremental delta file\n".to_vec();
    fs::write(src_ann.join("docs/extra.txt"), &extra).unwrap();
    expected.insert("docs/extra.txt".into(), extra);
    let bo2 = BackupOptions {
        time: Timestamp::from_secs(1_766_000_600),
        ..bo1
    };
    let (id2, s2) = repo
        .backup(&mut fs_src, &["/home"], &bo2, &mut rng, &mut Quiet)
        .unwrap();
    assert_eq!(s2.summary.files_new, 1);
    assert_eq!(s2.summary.files_unchanged, 3);

    // Re-open with wrong password fails, right password succeeds.
    drop(repo);
    assert!(matches!(
        Repository::open(make_backend(), b"wrong-passphrase"),
        Err(Error::WrongPassword)
    ));
    let mut repo = Repository::open(make_backend(), b"zima-vault-passphrase").unwrap();
    assert!(repo.check(true).unwrap().is_ok());

    // Restore snapshot 2 into clean directory and verify byte-for-byte SHA-256.
    repo.restore(&id2, src_str, &mut FsSink::new(&restore_ok).unwrap(), &mut Quiet)
        .unwrap();
    verify_clean_restore(&restore_ok, &expected);

    // Corrupt a stored encrypted pack blob -> check(true) AND restore MUST fail closed!
    let mut tamper = tamper_pack;
    tamper();
    let report = repo.check(true).unwrap();
    assert!(!report.is_ok(), "tampered pack was not detected by check(true)");
    let res = repo.restore(&id2, src_str, &mut FsSink::new(&restore_bad).unwrap(), &mut Quiet);
    assert!(
        matches!(res, Err(Error::Corrupt(_))),
        "expected Corrupt error on tampered restore, got {res:?}"
    );
    let _ = fs::remove_dir_all(&work);
}

fn tamper_largest_pack(root: &Path) {
    let mut best: Option<(u64, PathBuf)> = None;
    for entry in fs::read_dir(root.join("data")).unwrap().flatten() {
        if entry.path().is_dir() {
            for pack in fs::read_dir(entry.path()).unwrap().flatten() {
                let p = pack.path();
                if let Ok(meta) = fs::metadata(&p) {
                    if best.as_ref().is_none_or(|(sz, _)| meta.len() > *sz) {
                        best = Some((meta.len(), p));
                    }
                }
            }
        }
    }
    let (_, p) = best.expect("no pack found to tamper");
    let mut bytes = fs::read(&p).unwrap();
    let idx = bytes.len() / 2;
    bytes[idx] ^= 0xA5;
    fs::write(&p, bytes).unwrap();
}

#[test]
fn argon2id_64mib_t3_local_second_disk_roundtrip_and_corruption() {
    let kdf = KdfParams::default();
    assert_eq!((kdf.m_cost_kib, kdf.t_cost, kdf.p_cost), (64 * 1024, 3, 1));
    let mnt_disk = temp_dir("mnt-disk");
    run_backup_corrupt_restore_cycle(
        || FsBackend::new(&mnt_disk).unwrap(),
        kdf,
        || tamper_largest_pack(&mnt_disk),
    );
    let _ = fs::remove_dir_all(&mnt_disk);
}

// ---- Live HTTP/1.1 WebDAV server for Zima-box WebDAV test ----

struct TcpConnect(u16);
struct TcpStreamWrap(TcpStream);
impl Stream for TcpStreamWrap {
    fn write_all(&mut self, b: &[u8]) -> RemoteResult<()> {
        self.0
            .write_all(b)
            .map_err(|e| RemoteError::Transport(e.to_string()))
    }
    fn read(&mut self, b: &mut [u8]) -> RemoteResult<usize> {
        self.0
            .read(b)
            .map_err(|e| RemoteError::Transport(e.to_string()))
    }
}
impl Connect for TcpConnect {
    fn connect(&mut self) -> RemoteResult<Box<dyn Stream>> {
        let s = TcpStream::connect(("127.0.0.1", self.0))
            .map_err(|e| RemoteError::Transport(e.to_string()))?;
        Ok(Box::new(TcpStreamWrap(s)))
    }
}

fn start_webdav_server(root: PathBuf) -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            let root = root.clone();
            std::thread::spawn(move || handle_webdav_conn(stream, &root));
        }
    });
    port
}

fn handle_webdav_conn(mut stream: TcpStream, root: &Path) {
    let mut buf = Vec::new();
    let mut tmp = [0u8; 8192];
    loop {
        let head_end = loop {
            if let Some(p) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                break p + 4;
            }
            match stream.read(&mut tmp) {
                Ok(0) | Err(_) => return,
                Ok(n) => buf.extend_from_slice(&tmp[..n]),
            }
        };
        let head = String::from_utf8_lossy(&buf[..head_end]).into_owned();
        let mut lines = head.split("\r\n");
        let req_line = lines.next().unwrap_or("");
        let mut parts = req_line.split_whitespace();
        let method = parts.next().unwrap_or("");
        let target = parts.next().unwrap_or("/");
        let mut content_len = 0usize;
        let mut depth = "0".to_string();
        let mut dest = String::new();
        let mut auth_ok = false;
        for l in lines {
            if let Some((k, v)) = l.split_once(':') {
                let k = k.trim().to_ascii_lowercase();
                let v = v.trim();
                match k.as_str() {
                    "content-length" => content_len = v.parse().unwrap_or(0),
                    "depth" => depth = v.to_string(),
                    "destination" => dest = v.to_string(),
                    "authorization" => auth_ok = v == "Basic emltYTp6aW1hLXBhc3M=", // zima:zima-pass
                    _ => {}
                }
            }
        }
        while buf.len() < head_end + content_len {
            match stream.read(&mut tmp) {
                Ok(0) | Err(_) => return,
                Ok(n) => buf.extend_from_slice(&tmp[..n]),
            }
        }
        let body = buf[head_end..head_end + content_len].to_vec();
        buf.drain(..head_end + content_len);
        if !auth_ok {
            let _ = stream.write_all(b"HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\n\r\n");
            continue;
        }
        let rel_path = |url_path: &str| -> PathBuf {
            let stripped = url_path.strip_prefix("/dav/aftercare").unwrap_or(url_path);
            let mut p = root.to_path_buf();
            for c in stripped.split('/').filter(|s| !s.is_empty()) {
                p.push(c);
            }
            p
        };
        let p = rel_path(target);
        match method {
            "MKCOL" => {
                let (code, msg) = if p.exists() {
                    (405, "Method Not Allowed")
                } else if fs::create_dir(&p).is_ok() {
                    (201, "Created")
                } else {
                    (409, "Conflict")
                };
                let _ = stream.write_all(format!("HTTP/1.1 {code} {msg}\r\nContent-Length: 0\r\n\r\n").as_bytes());
            }
            "PUT" => {
                if let Some(parent) = p.parent() {
                    let _ = fs::create_dir_all(parent);
                }
                let existed = p.exists();
                fs::write(&p, &body).unwrap();
                let code = if existed { "204 No Content" } else { "201 Created" };
                let _ = stream.write_all(format!("HTTP/1.1 {code}\r\nContent-Length: 0\r\n\r\n").as_bytes());
            }
            "MOVE" => {
                let dest_path = dest
                    .find("://")
                    .and_then(|i| dest[i + 3..].find('/').map(|j| &dest[i + 3 + j..]))
                    .unwrap_or(&dest);
                let dp = rel_path(dest_path);
                let _ = fs::rename(&p, &dp);
                let _ = stream.write_all(b"HTTP/1.1 204 No Content\r\nContent-Length: 0\r\n\r\n");
            }
            "GET" => {
                if let Ok(data) = fs::read(&p) {
                    let _ = stream.write_all(
                        format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n", data.len()).as_bytes(),
                    );
                    let _ = stream.write_all(&data);
                } else {
                    let _ = stream.write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n");
                }
            }
            "DELETE" => {
                let ok = if p.is_dir() { fs::remove_dir(&p).is_ok() } else { fs::remove_file(&p).is_ok() };
                let code = if ok { "204 No Content" } else { "404 Not Found" };
                let _ = stream.write_all(format!("HTTP/1.1 {code}\r\nContent-Length: 0\r\n\r\n").as_bytes());
            }
            "PROPFIND" => {
                if !p.exists() {
                    let _ = stream.write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n");
                    continue;
                }
                let mut xml_items = String::new();
                let mut push_entry = |href: &str, ep: &Path| {
                    let meta = fs::metadata(ep).unwrap();
                    let rt = if meta.is_dir() { "<d:collection/>" } else { "" };
                    let len = if meta.is_dir() { 0 } else { meta.len() };
                    xml_items.push_str(&format!(
                        "<d:response><d:href>{href}</d:href><d:propstat><d:prop><d:resourcetype>{rt}</d:resourcetype><d:getcontentlength>{len}</d:getcontentlength></d:prop><d:status>HTTP/1.1 200 OK</d:status></d:propstat></d:response>"
                    ));
                };
                push_entry(target, &p);
                if depth == "1" && p.is_dir() {
                    for ent in fs::read_dir(&p).unwrap().flatten() {
                        let name = ent.file_name().to_string_lossy().into_owned();
                        let child_href = format!("{}/{}", target.trim_end_matches('/'), name);
                        push_entry(&child_href, &ent.path());
                    }
                }
                let body = format!("<?xml version=\"1.0\"?><d:multistatus xmlns:d=\"DAV:\">{xml_items}</d:multistatus>");
                let _ = stream.write_all(
                    format!(
                        "HTTP/1.1 207 Multi-Status\r\nContent-Type: application/xml\r\nContent-Length: {}\r\n\r\n{}",
                        body.len(),
                        body
                    )
                    .as_bytes(),
                );
            }
            _ => {
                let _ = stream.write_all(b"HTTP/1.1 405 Method Not Allowed\r\nContent-Length: 0\r\n\r\n");
            }
        }
    }
}

#[test]
fn zima_webdav_encrypted_backup_restore_and_corruption() {
    let zima_root = temp_dir("zima-webdav");
    let port = start_webdav_server(zima_root.clone());
    let make = || {
        let http = Http1::new(TcpConnect(port), &format!("127.0.0.1:{port}"));
        let auth = DavAuth::Basic {
            user: "zima".into(),
            password: "zima-pass".into(),
        };
        PlaceBackend::new(WebDav::new(http, "http", "/dav/aftercare", auth))
    };
    run_backup_corrupt_restore_cycle(
        make,
        KdfParams {
            m_cost_kib: 64,
            t_cost: 1,
            p_cost: 1,
        },
        || tamper_largest_pack(&zima_root),
    );
    let _ = fs::remove_dir_all(&zima_root);
}

// ---- Minimal in-process SFTP v3 server for Zima-box SFTP test ----

struct InMemorySftpStream {
    root: PathBuf,
    out: VecDeque<u8>,
    inp: Vec<u8>,
    handles: BTreeMap<u32, SftpHandle>,
    next_handle: u32,
}

enum SftpHandle {
    File(PathBuf),
    Dir(Vec<(String, fs::Metadata)>),
}

impl InMemorySftpStream {
    fn new(root: PathBuf) -> Self {
        Self {
            root,
            out: VecDeque::new(),
            inp: Vec::new(),
            handles: BTreeMap::new(),
            next_handle: 1,
        }
    }
    fn resolve(&self, p: &str) -> PathBuf {
        let mut out = self.root.clone();
        for c in p.split('/').filter(|s| !s.is_empty() && *s != ".") {
            out.push(c);
        }
        out
    }
    fn pkt(&mut self, payload: &[u8]) {
        self.out.extend(&(payload.len() as u32).to_be_bytes());
        self.out.extend(payload);
    }
    fn status(&mut self, id: u32, code: u32) {
        let mut p = vec![101u8];
        p.extend(&id.to_be_bytes());
        p.extend(&code.to_be_bytes());
        p.extend(&0u32.to_be_bytes());
        p.extend(&0u32.to_be_bytes());
        self.pkt(&p);
    }
    fn attrs_bytes(m: &fs::Metadata) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend(&5u32.to_be_bytes()); // size + perms
        let sz = if m.is_dir() { 0 } else { m.len() };
        b.extend(&sz.to_be_bytes());
        let mode: u32 = if m.is_dir() { 0o040755 } else { 0o100644 };
        b.extend(&mode.to_be_bytes());
        b
    }
    fn pump(&mut self) {
        while self.inp.len() >= 4 {
            let n = u32::from_be_bytes(self.inp[..4].try_into().unwrap()) as usize;
            if self.inp.len() < 4 + n {
                break;
            }
            let body: Vec<u8> = self.inp.drain(..4 + n).skip(4).collect();
            let kind = body[0];
            let mut at = 1;
            let u32_at = |b: &[u8], i: &mut usize| -> u32 {
                let v = u32::from_be_bytes(b[*i..*i + 4].try_into().unwrap());
                *i += 4;
                v
            };
            let str_at = |b: &[u8], i: &mut usize| -> Vec<u8> {
                let l = u32::from_be_bytes(b[*i..*i + 4].try_into().unwrap()) as usize;
                *i += 4;
                let s = b[*i..*i + l].to_vec();
                *i += l;
                s
            };
            if kind == 1 {
                // INIT -> VERSION 3
                let mut v = vec![2u8];
                v.extend(&3u32.to_be_bytes());
                self.pkt(&v);
                continue;
            }
            let id = u32_at(&body, &mut at);
            match kind {
                3 => {
                    // OPEN
                    let path = String::from_utf8_lossy(&str_at(&body, &mut at)).into_owned();
                    let pflags = u32_at(&body, &mut at);
                    let hp = self.resolve(&path);
                    if pflags & 8 != 0 {
                        if let Some(par) = hp.parent() {
                            let _ = fs::create_dir_all(par);
                        }
                        if pflags & 0x20 != 0 && hp.exists() {
                            self.status(id, 4);
                            continue;
                        }
                        let _ = fs::write(&hp, &[]);
                    } else if !hp.exists() {
                        self.status(id, 2);
                        continue;
                    }
                    let h = self.next_handle;
                    self.next_handle += 1;
                    self.handles.insert(h, SftpHandle::File(hp));
                    let hs = h.to_be_bytes();
                    let mut p = vec![102u8];
                    p.extend(&id.to_be_bytes());
                    p.extend(&(hs.len() as u32).to_be_bytes());
                    p.extend(&hs);
                    self.pkt(&p);
                }
                4 => {
                    // CLOSE
                    let hs = str_at(&body, &mut at);
                    let h = u32::from_be_bytes(hs.try_into().unwrap());
                    self.handles.remove(&h);
                    self.status(id, 0);
                }
                5 => {
                    // READ
                    let hs = str_at(&body, &mut at);
                    let h = u32::from_be_bytes(hs.try_into().unwrap());
                    let hi = u32_at(&body, &mut at) as u64;
                    let lo = u32_at(&body, &mut at) as u64;
                    let off = (hi << 32 | lo) as usize;
                    let len = u32_at(&body, &mut at) as usize;
                    let Some(SftpHandle::File(fp)) = self.handles.get(&h) else {
                        self.status(id, 4);
                        continue;
                    };
                    let data = fs::read(fp).unwrap();
                    if off >= data.len() {
                        self.status(id, 1); // EOF
                    } else {
                        let slice = &data[off..(off + len).min(data.len())];
                        let mut p = vec![103u8];
                        p.extend(&id.to_be_bytes());
                        p.extend(&(slice.len() as u32).to_be_bytes());
                        p.extend(slice);
                        self.pkt(&p);
                    }
                }
                6 => {
                    // WRITE
                    let hs = str_at(&body, &mut at);
                    let h = u32::from_be_bytes(hs.try_into().unwrap());
                    let hi = u32_at(&body, &mut at) as u64;
                    let lo = u32_at(&body, &mut at) as u64;
                    let off = (hi << 32 | lo) as usize;
                    let data = str_at(&body, &mut at);
                    let Some(SftpHandle::File(fp)) = self.handles.get(&h) else {
                        self.status(id, 4);
                        continue;
                    };
                    let mut cur = fs::read(fp).unwrap_or_default();
                    if cur.len() < off + data.len() {
                        cur.resize(off + data.len(), 0);
                    }
                    cur[off..off + data.len()].copy_from_slice(&data);
                    fs::write(fp, cur).unwrap();
                    self.status(id, 0);
                }
                7 | 17 => {
                    // LSTAT / STAT
                    let path = String::from_utf8_lossy(&str_at(&body, &mut at)).into_owned();
                    let hp = self.resolve(&path);
                    match fs::metadata(&hp) {
                        Ok(m) => {
                            let mut p = vec![105u8];
                            p.extend(&id.to_be_bytes());
                            p.extend(&Self::attrs_bytes(&m));
                            self.pkt(&p);
                        }
                        Err(_) => self.status(id, 2),
                    }
                }
                11 => {
                    // OPENDIR
                    let path = String::from_utf8_lossy(&str_at(&body, &mut at)).into_owned();
                    let hp = self.resolve(&path);
                    let Ok(rd) = fs::read_dir(&hp) else {
                        self.status(id, 2);
                        continue;
                    };
                    let entries: Vec<_> = rd
                        .flatten()
                        .filter_map(|e| Some((e.file_name().to_string_lossy().into_owned(), e.metadata().ok()?)))
                        .collect();
                    let h = self.next_handle;
                    self.next_handle += 1;
                    self.handles.insert(h, SftpHandle::Dir(entries));
                    let hs = h.to_be_bytes();
                    let mut p = vec![102u8];
                    p.extend(&id.to_be_bytes());
                    p.extend(&(hs.len() as u32).to_be_bytes());
                    p.extend(&hs);
                    self.pkt(&p);
                }
                12 => {
                    // READDIR
                    let hs = str_at(&body, &mut at);
                    let h = u32::from_be_bytes(hs.try_into().unwrap());
                    let Some(SftpHandle::Dir(list)) = self.handles.get_mut(&h) else {
                        self.status(id, 4);
                        continue;
                    };
                    if list.is_empty() {
                        self.status(id, 1); // EOF
                    } else {
                        let items = core::mem::take(list);
                        let mut p = vec![104u8];
                        p.extend(&id.to_be_bytes());
                        p.extend(&(items.len() as u32).to_be_bytes());
                        for (name, m) in items {
                            p.extend(&(name.len() as u32).to_be_bytes());
                            p.extend(name.as_bytes());
                            p.extend(&(name.len() as u32).to_be_bytes());
                            p.extend(name.as_bytes());
                            p.extend(&Self::attrs_bytes(&m));
                        }
                        self.pkt(&p);
                    }
                }
                13 => {
                    // REMOVE
                    let path = String::from_utf8_lossy(&str_at(&body, &mut at)).into_owned();
                    let hp = self.resolve(&path);
                    self.status(id, if fs::remove_file(&hp).is_ok() { 0 } else { 2 });
                }
                14 => {
                    // MKDIR
                    let path = String::from_utf8_lossy(&str_at(&body, &mut at)).into_owned();
                    let hp = self.resolve(&path);
                    self.status(id, if fs::create_dir(&hp).is_ok() { 0 } else { 4 });
                }
                15 => {
                    // RMDIR
                    let path = String::from_utf8_lossy(&str_at(&body, &mut at)).into_owned();
                    let hp = self.resolve(&path);
                    self.status(id, if fs::remove_dir(&hp).is_ok() { 0 } else { 4 });
                }
                18 => {
                    // RENAME
                    let from = String::from_utf8_lossy(&str_at(&body, &mut at)).into_owned();
                    let to = String::from_utf8_lossy(&str_at(&body, &mut at)).into_owned();
                    let ok = fs::rename(self.resolve(&from), self.resolve(&to)).is_ok();
                    self.status(id, if ok { 0 } else { 4 });
                }
                _ => self.status(id, 8),
            }
        }
    }
}

struct SharedSftpStream(Arc<Mutex<InMemorySftpStream>>);
impl Stream for SharedSftpStream {
    fn write_all(&mut self, b: &[u8]) -> RemoteResult<()> {
        let mut s = self.0.lock().unwrap();
        s.inp.extend_from_slice(b);
        s.pump();
        Ok(())
    }
    fn read(&mut self, b: &mut [u8]) -> RemoteResult<usize> {
        let mut s = self.0.lock().unwrap();
        let n = b.len().min(s.out.len());
        for (dst, src) in b[..n].iter_mut().zip(s.out.drain(..n)) {
            *dst = src;
        }
        Ok(n)
    }
}

#[test]
fn zima_sftp_encrypted_backup_restore_and_corruption() {
    let sftp_root = temp_dir("zima-sftp");
    let make = || {
        let st = Arc::new(Mutex::new(InMemorySftpStream::new(sftp_root.clone())));
        PlaceBackend::new(Sftp::new(SharedSftpStream(st), "").unwrap())
    };
    run_backup_corrupt_restore_cycle(
        make,
        KdfParams {
            m_cost_kib: 64,
            t_cost: 1,
            p_cost: 1,
        },
        || tamper_largest_pack(&sftp_root),
    );
    let _ = fs::remove_dir_all(&sftp_root);
}
