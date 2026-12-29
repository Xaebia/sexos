// SPDX-License-Identifier: GPL-3.0-only
//! The engine's three doors onto folders, through `std::fs` (Files underneath):
//!
//! * [`DirStore`]: a repository in a folder (a USB disk under `/media`, or any folder
//!   the person granted this run);
//! * [`DirSource`]: a granted folder as the backup source;
//! * [`DirSink`]: a folder that restored files are written into, hashing what it writes.
//!
//! A folder the person granted is `@/absolute/path` to this run. Inside a snapshot the
//! same folder is `/absolute/path`, so `@` + snapshot path is where a file came from.
//!
//! The engine's own `FsBackend`/`FsSource`/`FsSink` lean on `fs::rename`,
//! `File::sync_all` and `File::set_modified`, which std's Hermit port (this target)
//! refuses; these use `sex_std::fs` for the first two and leave modified times as
//! Files sets them.
use crate::settings::RemoteDest;
#[cfg(target_os = "hermit")]
use crate::settings::{remote_keychain_entry, repo_keychain_entry, RemoteKind};
use aftercare_core::{
    Backend, Entry, Error, FileKind, Node, NodeKind, PlaceBackend, Sink, Source, Timestamp,
};
use loom_remote::http::Http1;
use loom_remote::sftp::Sftp;
#[cfg(target_os = "hermit")]
use loom_remote::webdav::Auth as DavAuth;
use loom_remote::webdav::WebDav;
#[cfg(target_os = "hermit")]
use loom_remote::Error as RemoteError;
use loom_remote::{Connect, Result as RemoteResult, Stream};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::fs;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::time::UNIX_EPOCH;

#[cfg(target_os = "hermit")]
mod os {
    use sex_std::fs::FileExt;
    pub fn rename(a: &str, b: &str) -> std::io::Result<()> { sex_std::fs::rename(a, b) }
    pub fn sync(f: &std::fs::File) -> std::io::Result<()> { f.fsync() }
    pub fn read_dir(p: &str) -> std::io::Result<Vec<std::fs::DirEntry>> { sex_std::fs::read_dir(p) }
}
#[cfg(not(target_os = "hermit"))]
mod os {
    pub fn rename(a: &str, b: &str) -> std::io::Result<()> { std::fs::rename(a, b) }
    pub fn sync(f: &std::fs::File) -> std::io::Result<()> { f.sync_all() }
    pub fn read_dir(p: &str) -> std::io::Result<Vec<std::fs::DirEntry>> { std::fs::read_dir(p)?.collect() }
}

/// One entry of a folder listing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Listed {
    pub name: String,
    pub dir: bool,
    pub size: u64,
    pub mtime: Option<Timestamp>,
}

pub fn join(dir: &str, name: &str) -> String {
    if dir.ends_with('/') { format!("{dir}{name}") } else { format!("{dir}/{name}") }
}

/// The folder holding `path` (`@/a/b` -> `@/a`, `/a` -> `/`).
pub fn parent(path: &str) -> String {
    match path.trim_end_matches('/').rfind('/') {
        Some(0) => "/".into(),
        Some(i) if path[..i].ends_with('@') => format!("{}/", &path[..i]),
        Some(i) => path[..i].into(),
        None => path.into(),
    }
}

/// A folder's entries, sorted by name. An empty folder is an empty list.
pub fn list(path: &str) -> io::Result<Vec<Listed>> {
    let mut out = Vec::new();
    for e in os::read_dir(path)? {
        let name = e.file_name().to_string_lossy().into_owned();
        let m = fs::metadata(join(path, &name))?;
        let mtime = m.modified().ok().and_then(|t| t.duration_since(UNIX_EPOCH).ok()).map(|d| Timestamp { secs: d.as_secs() as i64, nanos: d.subsec_nanos() });
        out.push(Listed { name, dir: m.is_dir(), size: if m.is_dir() { 0 } else { m.len() }, mtime });
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(out)
}

/// SHA-256 of a whole file, as lowercase hex.
#[cfg(test)]
pub fn sha256_file(path: &str) -> io::Result<String> {
    let mut f = fs::File::open(path)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 64 * 1024];
    loop {
        match f.read(&mut buf)? {
            0 => break,
            n => h.update(&buf[..n]),
        }
    }
    Ok(hex(&h.finalize()))
}

pub fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// Makes `rel`'s folders (`a/b/c`) inside `root`, which must exist.
fn make_dirs(root: &str, rel: &str, made: &mut BTreeSet<String>) -> io::Result<()> {
    let mut at = root.to_string();
    for part in rel.split('/').filter(|p| !p.is_empty()) {
        at = join(&at, part);
        if made.contains(&at) {
            continue;
        }
        match fs::create_dir(&at) {
            Ok(()) => {}
            Err(_) if fs::metadata(&at).is_ok_and(|m| m.is_dir()) => {}
            Err(e) => return Err(e),
        }
        made.insert(at.clone());
    }
    Ok(())
}

// ---- repository ----------------------------------------------------------------------

/// A repository in a folder, laid out as the engine's README describes.
pub struct DirStore {
    root: String,
    made: BTreeSet<String>,
}

fn be(e: io::Error, what: &str) -> Error {
    if e.kind() == io::ErrorKind::NotFound { Error::NotFound(what.into()) } else { Error::Backend(format!("{what}: {e}")) }
}

impl DirStore {
    /// Uses the folder `root` (which must exist).
    pub fn new(root: &str) -> DirStore {
        DirStore { root: root.trim_end_matches('/').to_string(), made: BTreeSet::new() }
    }
    /// Whether `root` already holds a repository.
    pub fn exists(root: &str) -> bool {
        fs::metadata(join(root, "config")).is_ok_and(|m| m.is_file())
    }
    fn path(&self, kind: FileKind, name: &str) -> String {
        join(&self.root, &kind.path(name))
    }
}

impl Backend for DirStore {
    fn put(&mut self, kind: FileKind, name: &str, data: &[u8]) -> Result<(), Error> {
        let rel = kind.path(name);
        if let Some((dir, _)) = rel.rsplit_once('/') {
            make_dirs(&self.root, dir, &mut self.made).map_err(|e| be(e, &join(&self.root, dir)))?;
        }
        let p = self.path(kind, name);
        let tmp = format!("{p}.tmp");
        let mut f = fs::File::create(&tmp).map_err(|e| be(e, &tmp))?;
        f.write_all(data).and_then(|_| os::sync(&f)).map_err(|e| be(e, &tmp))?;
        drop(f);
        os::rename(&tmp, &p).map_err(|e| be(e, &p))
    }
    fn get(&mut self, kind: FileKind, name: &str) -> Result<Vec<u8>, Error> {
        let p = self.path(kind, name);
        fs::read(&p).map_err(|e| be(e, &p))
    }
    fn get_range(&mut self, kind: FileKind, name: &str, offset: u64, len: u32) -> Result<Vec<u8>, Error> {
        let p = self.path(kind, name);
        let mut f = fs::File::open(&p).map_err(|e| be(e, &p))?;
        let mut buf = vec![0; len as usize];
        f.seek(SeekFrom::Start(offset)).and_then(|_| f.read_exact(&mut buf)).map_err(|e| be(e, &p))?;
        Ok(buf)
    }
    fn size(&mut self, kind: FileKind, name: &str) -> Result<u64, Error> {
        let p = self.path(kind, name);
        fs::metadata(&p).map(|m| m.len()).map_err(|e| be(e, &p))
    }
    fn list(&mut self, kind: FileKind) -> Result<Vec<String>, Error> {
        let files = |d: &str| -> Result<Vec<String>, Error> {
            match list(d) {
                Ok(v) => Ok(v.into_iter().filter(|e| !e.dir && !e.name.ends_with(".tmp")).map(|e| e.name).collect()),
                Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(Vec::new()),
                Err(e) => Err(be(e, d)),
            }
        };
        match kind {
            FileKind::Config => Ok(if DirStore::exists(&self.root) { vec!["config".into()] } else { vec![] }),
            FileKind::Pack => {
                let data = join(&self.root, "data");
                let mut out = Vec::new();
                match list(&data) {
                    Ok(v) => {
                        for d in v.into_iter().filter(|e| e.dir) {
                            out.extend(files(&join(&data, &d.name))?);
                        }
                    }
                    Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                    Err(e) => return Err(be(e, &data)),
                }
                Ok(out)
            }
            k => files(&join(&self.root, k.dir())),
        }
    }
    fn delete(&mut self, kind: FileKind, name: &str) -> Result<(), Error> {
        let p = self.path(kind, name);
        match fs::remove_file(&p) {
            Err(e) if e.kind() != io::ErrorKind::NotFound => Err(be(e, &p)),
            _ => Ok(()),
        }
    }
}

// ---- unified local + remote (SFTP / WebDAV) backend + Leeloo Keychain ---------------

pub struct BoxConnect(pub Box<dyn Connect>);

impl Connect for BoxConnect {
    fn connect(&mut self) -> RemoteResult<Box<dyn Stream>> {
        self.0.connect()
    }
}

/// Repository backend spanning local second disks (`/mnt/...`, `/media/...`) and
/// Zima remote targets (`sftp://`, `dav://`, `davs://`).
pub enum RepoBackend {
    Local(DirStore),
    WebDav(PlaceBackend<WebDav<Http1<BoxConnect>>>),
    Sftp(PlaceBackend<Sftp<Box<dyn Stream>>>),
}

impl RepoBackend {
    pub fn exists_for(dest: &str) -> bool {
        if RemoteDest::is_remote(dest) {
            false
        } else {
            DirStore::exists(dest)
        }
    }

    pub fn exists(&mut self) -> bool {
        match self {
            RepoBackend::Local(d) => d.list(FileKind::Config).is_ok_and(|v| !v.is_empty()),
            RepoBackend::WebDav(p) => p.exists(),
            RepoBackend::Sftp(p) => p.exists(),
        }
    }
}

impl Backend for RepoBackend {
    fn put(&mut self, kind: FileKind, name: &str, data: &[u8]) -> Result<(), Error> {
        match self {
            RepoBackend::Local(b) => b.put(kind, name, data),
            RepoBackend::WebDav(b) => b.put(kind, name, data),
            RepoBackend::Sftp(b) => b.put(kind, name, data),
        }
    }
    fn get(&mut self, kind: FileKind, name: &str) -> Result<Vec<u8>, Error> {
        match self {
            RepoBackend::Local(b) => b.get(kind, name),
            RepoBackend::WebDav(b) => b.get(kind, name),
            RepoBackend::Sftp(b) => b.get(kind, name),
        }
    }
    fn get_range(&mut self, kind: FileKind, name: &str, offset: u64, len: u32) -> Result<Vec<u8>, Error> {
        match self {
            RepoBackend::Local(b) => b.get_range(kind, name, offset, len),
            RepoBackend::WebDav(b) => b.get_range(kind, name, offset, len),
            RepoBackend::Sftp(b) => b.get_range(kind, name, offset, len),
        }
    }
    fn size(&mut self, kind: FileKind, name: &str) -> Result<u64, Error> {
        match self {
            RepoBackend::Local(b) => b.size(kind, name),
            RepoBackend::WebDav(b) => b.size(kind, name),
            RepoBackend::Sftp(b) => b.size(kind, name),
        }
    }
    fn list(&mut self, kind: FileKind) -> Result<Vec<String>, Error> {
        match self {
            RepoBackend::Local(b) => b.list(kind),
            RepoBackend::WebDav(b) => b.list(kind),
            RepoBackend::Sftp(b) => b.list(kind),
        }
    }
    fn delete(&mut self, kind: FileKind, name: &str) -> Result<(), Error> {
        match self {
            RepoBackend::Local(b) => b.delete(kind, name),
            RepoBackend::WebDav(b) => b.delete(kind, name),
            RepoBackend::Sftp(b) => b.delete(kind, name),
        }
    }
}

#[cfg(target_os = "hermit")]
pub fn save_repo_passphrase(dest: &str, passphrase: &str) -> Result<(), String> {
    let entry = repo_keychain_entry(dest);
    sex_std::sex_app::keychain::put_own("aftercare", &entry, "password", "localhost", dest, passphrase)
        .map_err(|e| format!("keychain status {e}"))
}

#[cfg(target_os = "hermit")]
pub fn load_repo_passphrase(dest: &str) -> Option<Vec<u8>> {
    let entry = repo_keychain_entry(dest);
    sex_std::sex_app::keychain::get_own(&entry).ok()
}

#[cfg(target_os = "hermit")]
pub fn save_remote_secret(dest: &str, secret: &str) -> Result<(), String> {
    let entry = remote_keychain_entry(dest);
    sex_std::sex_app::keychain::put_own("aftercare", &entry, "password", "localhost", dest, secret)
        .map_err(|e| format!("keychain status {e}"))
}

#[cfg(target_os = "hermit")]
pub fn load_remote_secret(dest: &str) -> Option<Vec<u8>> {
    let entry = remote_keychain_entry(dest);
    sex_std::sex_app::keychain::get_own(&entry).ok()
}

#[cfg(target_os = "hermit")]
pub mod remote_net {
    use super::*;
    use loom_remote::sftp::SshChannel;
    use rand_core::RngCore;
    use sex_std::sex_app::net::{self, Duplex};
    use sex_std::sex_app::Window;

    fn net_err(e: net::Error) -> RemoteError {
        let msg = core::str::from_utf8(net::message(e)).unwrap_or("network error");
        RemoteError::Transport(msg.into())
    }

    pub struct NetStream {
        win: *mut Window,
        d: Duplex,
        got: Vec<u8>,
        at: usize,
    }

    impl NetStream {
        pub fn open(win: *mut Window, host: &str, port: u16, tls: bool) -> RemoteResult<Self> {
            let w = unsafe { &mut *win };
            let mut d = Duplex::start(w, host, port, tls, Vec::new()).map_err(net_err)?;
            let mut got = Vec::new();
            while !d.ready() {
                if !d.poll(w, &mut got).map_err(net_err)? {
                    sex_std::sex_pdx::sys_yield();
                }
            }
            Ok(Self { win, d, got, at: 0 })
        }
    }

    impl Stream for NetStream {
        fn write_all(&mut self, bytes: &[u8]) -> RemoteResult<()> {
            let w = unsafe { &mut *self.win };
            self.d.send(w, bytes).map_err(net_err)
        }
        fn read(&mut self, buf: &mut [u8]) -> RemoteResult<usize> {
            let w = unsafe { &mut *self.win };
            let began = sex_std::sex_pdx::get_ticks();
            while self.at >= self.got.len() {
                self.got.clear();
                self.at = 0;
                match self.d.poll(w, &mut self.got) {
                    Ok(true) => {}
                    Ok(false) => {
                        if sex_std::sex_pdx::get_ticks().saturating_sub(began) > 60_000 {
                            return Err(RemoteError::Transport("remote timeout".into()));
                        }
                        sex_std::sex_pdx::sys_yield();
                    }
                    Err(net::Error::Failed) => return Ok(0),
                    Err(e) => return Err(net_err(e)),
                }
            }
            let n = (self.got.len() - self.at).min(buf.len());
            buf[..n].copy_from_slice(&self.got[self.at..self.at + n]);
            self.at += n;
            Ok(n)
        }
    }

    impl Drop for NetStream {
        fn drop(&mut self) {
            let w = unsafe { &mut *self.win };
            self.d.close(w);
        }
    }

    struct NetConnect {
        win: *mut Window,
        host: String,
        port: u16,
        tls: bool,
    }

    impl Connect for NetConnect {
        fn connect(&mut self) -> RemoteResult<Box<dyn Stream>> {
            Ok(Box::new(NetStream::open(self.win, &self.host, self.port, self.tls)?))
        }
    }

    fn verify_known_host(host: &str, port: u16, alg: &str, fp: &str) -> bool {
        let key = format!("{host}:{port}");
        let mut lines: Vec<String> = fs::read_to_string("known_hosts")
            .unwrap_or_default()
            .lines()
            .map(String::from)
            .collect();
        for l in &lines {
            let mut p = l.splitn(3, '\t');
            if let (Some(h), Some(a), Some(f)) = (p.next(), p.next(), p.next()) {
                if h == key {
                    return a == alg && f == fp;
                }
            }
        }
        lines.push(format!("{key}\t{alg}\t{fp}"));
        let _ = fs::write("known_hosts", lines.join("\n") + "\n");
        true
    }

    pub fn open_remote_backend(
        win: *mut Window,
        dest: &RemoteDest,
        mut secret: Option<Vec<u8>>,
        rng: Option<&mut crate::rng::HwRng>,
    ) -> Result<RepoBackend, Error> {
        let pw_str = secret
            .as_deref()
            .and_then(|b| core::str::from_utf8(b).ok())
            .unwrap_or("");
        let res = match dest.kind {
            RemoteKind::WebDav { tls } => {
                let auth = if dest.user.is_empty() {
                    DavAuth::None
                } else {
                    DavAuth::Basic {
                        user: dest.user.clone(),
                        password: pw_str.to_string(),
                    }
                };
                let authority = format!("{}:{}", dest.host, dest.port);
                let http = Http1::new(
                    BoxConnect(Box::new(NetConnect {
                        win,
                        host: dest.host.clone(),
                        port: dest.port,
                        tls,
                    })),
                    &authority,
                );
                let scheme = if tls { "https" } else { "http" };
                Ok(RepoBackend::WebDav(PlaceBackend::new(WebDav::new(
                    http,
                    scheme,
                    &dest.path,
                    auth,
                ))))
            }
            RemoteKind::Sftp => {
                let Some(rng) = rng else {
                    return Err(Error::Backend("hardware RNG required for SSH/SFTP".into()));
                };
                let mut seed = [0u8; 32];
                rng.fill_bytes(&mut seed);
                let mut counter = 0u64;
                let ssh_rng = Box::new(move |out: &mut [u8]| {
                    for chunk in out.chunks_mut(32) {
                        counter += 1;
                        let block: [u8; 32] = Sha256::new()
                            .chain_update(seed)
                            .chain_update(counter.to_le_bytes())
                            .finalize()
                            .into();
                        chunk.copy_from_slice(&block[..chunk.len()]);
                    }
                });
                let auths = vec![sex_ssh::Auth::Password(pw_str.to_string())];
                let client = sex_ssh::Client::new(
                    &dest.user,
                    auths,
                    Some(sex_ssh::Run::Subsystem("sftp".into())),
                    ssh_rng,
                );
                let conn = NetStream::open(win, &dest.host, dest.port, false)
                    .map_err(|e| Error::Backend(format!("sftp connect: {e:?}")))?;
                let (h, p) = (dest.host.clone(), dest.port);
                let chan = SshChannel::open(
                    client,
                    conn,
                    Box::new(move |alg, _blob, fp| verify_known_host(&h, p, alg, fp)),
                )
                .map_err(|e| Error::Backend(format!("sftp ssh: {e:?}")))?;
                let sftp = Sftp::new(Box::new(chan) as Box<dyn Stream>, &dest.path)
                    .map_err(|e| Error::Backend(format!("sftp init: {e:?}")))?;
                Ok(RepoBackend::Sftp(PlaceBackend::new(sftp)))
            }
        };
        if let Some(mut s) = secret.take() {
            leeloo_keychain::wipe(&mut s);
        }
        res
    }
}

// ---- source --------------------------------------------------------------------------

/// Files to back up: snapshot path `/x/y` is `prefix` + `/x/y` (`@/x/y` on SexOS).
pub struct DirSource {
    prefix: String,
    /// A modified time for files whose volume keeps none: a value no earlier snapshot
    /// holds, so such files are always read again (deduplication still stores nothing
    /// new for unchanged ones).
    unknown_mtime: Timestamp,
}

fn se(e: io::Error, p: &str) -> Error {
    Error::Source(format!("{p}: {e}"))
}

impl DirSource {
    pub fn new(prefix: &str, nonce: u32) -> DirSource {
        DirSource { prefix: prefix.to_string(), unknown_mtime: Timestamp { secs: -1, nanos: nonce % 1_000_000_000 } }
    }
    fn host(&self, path: &str) -> String {
        format!("{}{}", self.prefix, path)
    }
    fn entry(&self, l: Listed) -> Entry {
        let kind = if l.dir { NodeKind::Dir } else { NodeKind::File };
        Entry { name: l.name, kind, size: l.size, mtime: l.mtime.unwrap_or(self.unknown_mtime), mode: 0o644 }
    }
}

impl Source for DirSource {
    fn stat(&mut self, path: &str) -> Result<Entry, Error> {
        let p = self.host(path);
        let m = fs::metadata(&p).map_err(|e| se(e, &p))?;
        let mtime = m.modified().ok().and_then(|t| t.duration_since(UNIX_EPOCH).ok()).map(|d| Timestamp { secs: d.as_secs() as i64, nanos: d.subsec_nanos() });
        let name = path.rsplit('/').next().unwrap_or("").to_string();
        Ok(self.entry(Listed { name, dir: m.is_dir(), size: if m.is_dir() { 0 } else { m.len() }, mtime }))
    }
    fn list(&mut self, path: &str) -> Result<Vec<Entry>, Error> {
        let p = self.host(path);
        Ok(list(&p).map_err(|e| se(e, &p))?.into_iter().map(|l| self.entry(l)).collect())
    }
    fn read(&mut self, path: &str, offset: u64, buf: &mut [u8]) -> Result<usize, Error> {
        let p = self.host(path);
        let mut f = fs::File::open(&p).map_err(|e| se(e, &p))?;
        f.seek(SeekFrom::Start(offset)).map_err(|e| se(e, &p))?;
        let mut n = 0;
        while n < buf.len() {
            match f.read(&mut buf[n..]).map_err(|e| se(e, &p))? {
                0 => break,
                k => n += k,
            }
        }
        Ok(n)
    }
}

// ---- restore target ------------------------------------------------------------------

/// What a restore wrote: each file's path, length and SHA-256.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Written {
    pub path: String,
    pub bytes: u64,
    pub sha256: String,
}

/// Writes restored files into the folder `root`. A file already there is replaced.
pub struct DirSink {
    root: String,
    made: BTreeSet<String>,
    file: Option<(fs::File, Sha256, u64)>,
    pub written: Vec<Written>,
}

fn ke(e: io::Error, p: &str) -> Error {
    Error::Sink(format!("{p}: {e}"))
}

impl DirSink {
    pub fn new(root: &str) -> DirSink {
        DirSink { root: root.trim_end_matches('/').to_string(), made: BTreeSet::new(), file: None, written: Vec::new() }
    }
    fn host(&self, rel: &str) -> String {
        join(&self.root, rel)
    }
}

impl Sink for DirSink {
    fn create_dir(&mut self, path: &str, _node: &Node) -> Result<(), Error> {
        make_dirs(&self.root, path, &mut self.made).map_err(|e| ke(e, &self.host(path)))
    }
    fn begin_file(&mut self, path: &str, _node: &Node) -> Result<(), Error> {
        if let Some((dir, _)) = path.rsplit_once('/') {
            make_dirs(&self.root, dir, &mut self.made).map_err(|e| ke(e, &self.host(dir)))?;
        }
        let p = self.host(path);
        if fs::metadata(&p).is_ok_and(|m| m.is_file()) {
            fs::remove_file(&p).map_err(|e| ke(e, &p))?;
        }
        self.file = Some((fs::File::create(&p).map_err(|e| ke(e, &p))?, Sha256::new(), 0));
        Ok(())
    }
    fn write(&mut self, data: &[u8]) -> Result<(), Error> {
        let (f, h, n) = self.file.as_mut().ok_or_else(|| Error::Sink("write without a file".into()))?;
        f.write_all(data).map_err(|e| Error::Sink(e.to_string()))?;
        h.update(data);
        *n += data.len() as u64;
        Ok(())
    }
    fn end_file(&mut self, path: &str, _node: &Node) -> Result<(), Error> {
        let (f, h, n) = self.file.take().ok_or_else(|| Error::Sink("end without a file".into()))?;
        let p = self.host(path);
        os::sync(&f).map_err(|e| ke(e, &p))?;
        self.written.push(Written { path: p, bytes: n, sha256: hex(&h.finalize()) });
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aftercare_core::{BackupOptions, InitOptions, KdfParams, ParentChoice, Quiet, Repository};
    use rand_chacha::rand_core::SeedableRng;

    fn temp(tag: &str) -> String {
        let d = std::env::temp_dir().join(format!("aftercare-app-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d.to_string_lossy().into_owned()
    }

    #[test]
    fn paths() {
        assert_eq!(parent("@/data/src/a.txt"), "@/data/src");
        assert_eq!(parent("@/data"), "@/");
        assert_eq!(parent("/data"), "/");
        assert_eq!(join("@/", "data"), "@/data");
    }

    /// Back up a folder, delete a file, restore it in place and to another folder:
    /// the hashes match, the wrong password is refused, and a second backup reuses data.
    #[test]
    fn backup_delete_restore() {
        let base = temp("rt");
        let (src, repo_dir, other) = (join(&base, "src"), join(&base, "repo"), join(&base, "other"));
        for d in [&src, &repo_dir, &other] {
            fs::create_dir_all(d).unwrap();
        }
        fs::create_dir_all(join(&src, "docs")).unwrap();
        let big: Vec<u8> = (0..1_500_000u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8).collect();
        fs::write(join(&src, "docs/big.bin"), &big).unwrap();
        fs::write(join(&src, "notes.txt"), b"remember the milk\n").unwrap();
        fs::create_dir_all(join(&src, "empty")).unwrap();
        let want = sha256_file(&join(&src, "docs/big.bin")).unwrap();

        let mut rng = rand_chacha::ChaCha20Rng::seed_from_u64(7);
        let opts = InitOptions { kdf: KdfParams { m_cost_kib: 64, t_cost: 1, p_cost: 1 }, ..Default::default() };
        assert!(!DirStore::exists(&repo_dir));
        let mut repo = Repository::init(DirStore::new(&repo_dir), b"pw", &mut rng, &opts).unwrap();
        assert!(DirStore::exists(&repo_dir));
        // Snapshot paths are the source folder's absolute path; the prefix maps them to disk.
        let bo = BackupOptions { host: "sexos".into(), time: Timestamp::from_secs(1000), parent: ParentChoice::Latest, ..Default::default() };
        let (id, snap) = repo.backup(&mut DirSource::new("", 1), &[src.as_str()], &bo, &mut rng, &mut Quiet).unwrap();
        assert_eq!(snap.summary.files_new, 2);

        fs::remove_file(join(&src, "docs/big.bin")).unwrap();
        assert!(matches!(Repository::open(DirStore::new(&repo_dir), b"nope"), Err(Error::WrongPassword)));
        let mut repo = Repository::open(DirStore::new(&repo_dir), b"pw").unwrap();
        let mut sink = DirSink::new(&join(&src, "docs"));
        repo.restore(&id, &format!("{src}/docs/big.bin"), &mut sink, &mut Quiet).unwrap();
        assert_eq!(sink.written.len(), 1);
        assert_eq!(sink.written[0].sha256, want);
        assert_eq!(sha256_file(&join(&src, "docs/big.bin")).unwrap(), want);

        let mut sink = DirSink::new(&other);
        repo.restore(&id, &src, &mut sink, &mut Quiet).unwrap();
        assert_eq!(fs::read(join(&other, "src/notes.txt")).unwrap(), b"remember the milk\n");
        assert_eq!(sha256_file(&join(&other, "src/docs/big.bin")).unwrap(), want);
        assert!(fs::metadata(join(&other, "src/empty")).unwrap().is_dir());

        let bo2 = BackupOptions { time: Timestamp::from_secs(2000), ..bo };
        let (_, s2) = repo.backup(&mut DirSource::new("", 2), &[src.as_str()], &bo2, &mut rng, &mut Quiet).unwrap();
        // The restored file has a new modified time, so it is read again, but its data
        // is already stored: only the folder records change.
        assert_eq!((s2.summary.files_changed, s2.summary.bytes_added), (1, 0), "{:?}", s2.summary);
        assert!(repo.check(true).unwrap().is_ok());
        assert_eq!(repo.snapshots().unwrap().len(), 2);
        fs::remove_dir_all(&base).unwrap();
    }

    #[test]
    fn rule1_upgraded_machine_aftercare_conf_preserved() {
        let legacy_conf = "source=@/home/ann\n\
            destination=@/media/USB/aftercare\n\
            keep=last=10 daily=7 weekly=4 monthly=12\n\
            schedule=21:30\n\
            last-scheduled-day=20406\n";
        let s = crate::settings::Settings::parse(legacy_conf);
        assert_eq!(s.source.as_deref(), Some("@/home/ann"));
        assert_eq!(s.destination.as_deref(), Some("@/media/USB/aftercare"));
        assert_eq!(s.schedule, Some(21 * 60 + 30));
        assert_eq!(s.last_scheduled_day, Some(20_406));
        assert_eq!(s.format(), legacy_conf);
        assert!(!legacy_conf.contains("password") && !legacy_conf.contains("secret"));
    }
}
