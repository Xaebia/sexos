// SPDX-License-Identifier: GPL-3.0-only
//! std::fs implementations: a repository in a directory, a directory as a backup source,
//! and a directory as a restore target.

use crate::backend::{Backend, FileKind};
use crate::model::{Entry, Node, NodeKind, Sink, Source, Timestamp};
use crate::Error;
use std::fs;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

fn be(e: std::io::Error, what: &Path) -> Error {
    if e.kind() == std::io::ErrorKind::NotFound {
        Error::NotFound(what.display().to_string())
    } else {
        Error::Backend(format!("{}: {e}", what.display()))
    }
}

/// A repository in a host directory (a mounted USB disk, for example).
pub struct FsBackend {
    root: PathBuf,
}

impl FsBackend {
    /// Uses (and creates) `root`.
    pub fn new(root: impl Into<PathBuf>) -> Result<Self, Error> {
        let root = root.into();
        fs::create_dir_all(&root).map_err(|e| be(e, &root))?;
        Ok(FsBackend { root })
    }
    fn path(&self, kind: FileKind, name: &str) -> Result<PathBuf, Error> {
        if kind != FileKind::Config && !crate::is_valid_entry_name(name) {
            return Err(Error::Invalid(format!("invalid store file name: {name:?}")));
        }
        Ok(self.root.join(kind.path(name)))
    }
}

impl Backend for FsBackend {
    fn put(&mut self, kind: FileKind, name: &str, data: &[u8]) -> Result<(), Error> {
        let p = self.path(kind, name)?;
        if let Some(d) = p.parent() {
            fs::create_dir_all(d).map_err(|e| be(e, d))?;
        }
        let tmp = p.with_extension("tmp");
        let mut f = fs::File::create(&tmp).map_err(|e| be(e, &tmp))?;
        f.write_all(data).and_then(|_| f.sync_all()).map_err(|e| be(e, &tmp))?;
        fs::rename(&tmp, &p).map_err(|e| be(e, &p))
    }
    fn get(&mut self, kind: FileKind, name: &str) -> Result<Vec<u8>, Error> {
        let p = self.path(kind, name)?;
        fs::read(&p).map_err(|e| be(e, &p))
    }
    fn get_range(&mut self, kind: FileKind, name: &str, offset: u64, len: u32) -> Result<Vec<u8>, Error> {
        let p = self.path(kind, name)?;
        let mut f = fs::File::open(&p).map_err(|e| be(e, &p))?;
        let file_len = f.metadata().map_err(|e| be(e, &p))?.len();
        let end = offset
            .checked_add(len as u64)
            .ok_or_else(|| Error::Corrupt(format!("{}: range overflow", p.display())))?;
        if end > file_len {
            return Err(Error::Corrupt(format!("{}: range past end", p.display())));
        }
        let mut buf = vec![0; len as usize];
        f.seek(SeekFrom::Start(offset)).and_then(|_| f.read_exact(&mut buf)).map_err(|e| be(e, &p))?;
        Ok(buf)
    }
    fn size(&mut self, kind: FileKind, name: &str) -> Result<u64, Error> {
        let p = self.path(kind, name)?;
        fs::metadata(&p).map(|m| m.len()).map_err(|e| be(e, &p))
    }
    fn list(&mut self, kind: FileKind) -> Result<Vec<String>, Error> {
        let mut dirs = Vec::new();
        match kind {
            FileKind::Config => {
                return Ok(if self.root.join("config").exists() { vec!["config".into()] } else { vec![] })
            }
            FileKind::Pack => {
                let d = self.root.join("data");
                if let Ok(rd) = fs::read_dir(&d) {
                    for e in rd.flatten() {
                        dirs.push(e.path());
                    }
                }
            }
            k => dirs.push(self.root.join(k.dir())),
        }
        let mut out = Vec::new();
        for d in dirs {
            let Ok(rd) = fs::read_dir(&d) else { continue };
            for e in rd {
                let e = e.map_err(|e| be(e, &d))?;
                let n = e.file_name().to_string_lossy().into_owned();
                if !n.ends_with(".tmp") && e.path().is_file() {
                    out.push(n);
                }
            }
        }
        Ok(out)
    }
    fn delete(&mut self, kind: FileKind, name: &str) -> Result<(), Error> {
        let p = self.path(kind, name)?;
        match fs::remove_file(&p) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(be(e, &p)),
            _ => Ok(()),
        }
    }
}

fn ts(t: std::io::Result<SystemTime>) -> Timestamp {
    match t.ok().map(|t| t.duration_since(UNIX_EPOCH)) {
        Some(Ok(d)) => Timestamp { secs: d.as_secs() as i64, nanos: d.subsec_nanos() },
        Some(Err(e)) => Timestamp { secs: -(e.duration().as_secs() as i64), nanos: 0 },
        None => Timestamp::default(),
    }
}

fn se(e: std::io::Error, p: &Path) -> Error {
    Error::Source(format!("{}: {e}", p.display()))
}

/// A host directory as a backup source: source path `/x/y` is `root/x/y`.
pub struct FsSource {
    root: PathBuf,
    open_file: Option<(String, fs::File, u64)>,
}

impl FsSource {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        FsSource { root: root.into(), open_file: None }
    }
    fn host(&self, path: &str) -> Result<PathBuf, Error> {
        let comps = crate::path_components(path)?;
        let mut p = self.root.clone();
        for c in comps {
            p.push(c);
        }
        Ok(p)
    }
    fn entry(name: String, m: &fs::Metadata) -> Entry {
        let kind = if m.file_type().is_symlink() {
            NodeKind::Symlink
        } else if m.is_dir() {
            NodeKind::Dir
        } else {
            NodeKind::File
        };
        #[cfg(unix)]
        let mode = std::os::unix::fs::PermissionsExt::mode(&m.permissions());
        #[cfg(not(unix))]
        let mode = if m.permissions().readonly() { 0o444 } else { 0o644 };
        Entry { name, kind, size: if kind == NodeKind::File { m.len() } else { 0 }, mtime: ts(m.modified()), mode }
    }
}

impl Source for FsSource {
    fn stat(&mut self, path: &str) -> Result<Entry, Error> {
        let p = self.host(path)?;
        let m = fs::symlink_metadata(&p).map_err(|e| se(e, &p))?;
        let name = path.rsplit('/').next().unwrap_or("").to_string();
        Ok(Self::entry(name, &m))
    }
    fn list(&mut self, path: &str) -> Result<Vec<Entry>, Error> {
        let p = self.host(path)?;
        let mut out = Vec::new();
        for e in fs::read_dir(&p).map_err(|e| se(e, &p))? {
            let e = e.map_err(|e| se(e, &p))?;
            let m = e.metadata().map_err(|err| se(err, &e.path()))?;
            out.push(Self::entry(e.file_name().to_string_lossy().into_owned(), &m));
        }
        Ok(out)
    }
    fn read(&mut self, path: &str, offset: u64, buf: &mut [u8]) -> Result<usize, Error> {
        let mut cached = self.open_file.take();
        let (mut f, mut cur_off, p_for_err) = if offset > 0 {
            if let Some((cp, cf, co)) = cached.take() {
                if cp == path {
                    (cf, co, None)
                } else {
                    let p = self.host(path)?;
                    let f = fs::File::open(&p).map_err(|e| se(e, &p))?;
                    (f, 0, Some(p))
                }
            } else {
                let p = self.host(path)?;
                let f = fs::File::open(&p).map_err(|e| se(e, &p))?;
                (f, 0, Some(p))
            }
        } else {
            drop(cached);
            let p = self.host(path)?;
            let f = fs::File::open(&p).map_err(|e| se(e, &p))?;
            (f, 0, Some(p))
        };
        let err_path = |this: &FsSource, p_opt: &Option<PathBuf>| -> PathBuf {
            p_opt.clone().unwrap_or_else(|| this.host(path).unwrap_or_else(|_| PathBuf::from(path)))
        };
        if cur_off != offset {
            f.seek(SeekFrom::Start(offset)).map_err(|e| se(e, &err_path(self, &p_for_err)))?;
            cur_off = offset;
        }
        let mut n = 0;
        while n < buf.len() {
            match f.read(&mut buf[n..]).map_err(|e| se(e, &err_path(self, &p_for_err)))? {
                0 => break,
                k => n += k,
            }
        }
        cur_off += n as u64;
        if n == buf.len() && n > 0 {
            self.open_file = Some((path.to_string(), f, cur_off));
        }
        Ok(n)
    }
    fn read_link(&mut self, path: &str) -> Result<String, Error> {
        let p = self.host(path)?;
        fs::read_link(&p).map(|t| t.to_string_lossy().into_owned()).map_err(|e| se(e, &p))
    }
}

/// Platform `O_NOFOLLOW` flag for `OpenOptionsExt::custom_flags` on Unix, avoiding a `libc`
/// dependency while preventing kernel-level symlink following on the final path component.
#[cfg(unix)]
const O_NOFOLLOW: Option<i32> = {
    #[cfg(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd",
        target_os = "dragonfly",
    ))]
    {
        Some(0x0100)
    }
    #[cfg(all(
        any(target_os = "linux", target_os = "android"),
        any(
            target_arch = "x86",
            target_arch = "x86_64",
            target_arch = "riscv32",
            target_arch = "riscv64",
            target_arch = "mips",
            target_arch = "mips64",
            target_arch = "sparc",
            target_arch = "sparc64",
        )
    ))]
    {
        Some(0o400_000)
    }
    #[cfg(all(
        any(target_os = "linux", target_os = "android"),
        any(target_arch = "arm", target_arch = "aarch64", target_arch = "powerpc", target_arch = "powerpc64")
    ))]
    {
        Some(0o100_000)
    }
    #[cfg(not(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd",
        target_os = "dragonfly",
        all(
            any(target_os = "linux", target_os = "android"),
            any(
                target_arch = "x86",
                target_arch = "x86_64",
                target_arch = "riscv32",
                target_arch = "riscv64",
                target_arch = "mips",
                target_arch = "mips64",
                target_arch = "sparc",
                target_arch = "sparc64",
                target_arch = "arm",
                target_arch = "aarch64",
                target_arch = "powerpc",
                target_arch = "powerpc64",
            )
        )
    )))]
    {
        None
    }
};

#[cfg(unix)]
fn apply_no_follow(opts: &mut fs::OpenOptions) {
    use std::os::unix::fs::OpenOptionsExt;
    if let Some(flag) = O_NOFOLLOW {
        opts.custom_flags(flag);
    }
}

/// Parses a sink-relative `/`-separated path into validated single-component names.
/// Rejects empty paths, leading/trailing/double slashes, `.`, `..`, `\`, NUL, and control chars.
fn parse_rel_components(rel: &str) -> Result<Vec<&str>, Error> {
    if rel.is_empty() || rel.starts_with('/') || rel.ends_with('/') {
        return Err(Error::Sink(format!("invalid restore path: {rel:?}")));
    }
    let mut comps = Vec::new();
    for c in rel.split('/') {
        if !crate::is_valid_entry_name(c) {
            return Err(Error::Sink(format!("invalid restore path component {c:?} in {rel:?}")));
        }
        comps.push(c);
    }
    Ok(comps)
}

/// Verifies that a symlink target is a relative path that cannot escape the restore root,
/// returning the normalized path components relative to `root`.
///
/// Rejects:
/// - empty targets, absolute targets (`/...`), `\`, NUL, control characters, Windows drive prefixes;
/// - any `..` component appearing *after* a normal path component (prevents symlink-chaining
///   escapes such as `a/up -> ..` followed by `escape -> a/up/..`);
/// - leading `..` components that ascend past `root`.
fn validate_symlink_target<'a>(parents: &[&'a str], target: &'a str) -> Result<Vec<&'a str>, Error> {
    if target.is_empty()
        || target.starts_with('/')
        || target.bytes().any(|b| b == 0 || b == b'\\')
        || target.chars().any(|c| c.is_control())
    {
        return Err(Error::Sink(format!("refusing escaping or invalid symlink target: {target:?}")));
    }
    #[cfg(windows)]
    if target.contains(':') {
        return Err(Error::Sink(format!("refusing drive-qualified symlink target: {target:?}")));
    }
    let mut resolved: Vec<&str> = parents.to_vec();
    let mut seen_normal = false;
    for comp in target.split('/') {
        match comp {
            "" | "." => {}
            ".." => {
                if seen_normal {
                    return Err(Error::Sink(format!(
                        "refusing symlink target with '..' after path component: {target:?}"
                    )));
                }
                if resolved.pop().is_none() {
                    return Err(Error::Sink(format!("symlink target escapes restore root: {target:?}")));
                }
            }
            c => {
                if !crate::is_valid_entry_name(c) {
                    return Err(Error::Sink(format!(
                        "invalid symlink target component {c:?} in {target:?}"
                    )));
                }
                seen_normal = true;
                resolved.push(c);
            }
        }
    }
    Ok(resolved)
}

/// Restores into a host directory, jailed strictly under `root`. Symlinks are recreated on
/// Unix hosts only, and escaping symlink targets or traversal through any symlink component
/// inside `root` is refused.
pub struct FsSink {
    root: PathBuf,
    file: Option<(fs::File, PathBuf)>,
}

impl FsSink {
    pub fn new(root: impl Into<PathBuf>) -> Result<Self, Error> {
        let root = root.into();
        fs::create_dir_all(&root).map_err(|e| ke(e, &root))?;
        let root = fs::canonicalize(&root).map_err(|e| ke(e, &root))?;
        if !fs::metadata(&root).map_err(|e| ke(e, &root))?.is_dir() {
            return Err(Error::Sink(format!("{}: restore root is not a directory", root.display())));
        }
        Ok(FsSink { root, file: None })
    }

    /// Walks directory components below `self.root`, refusing any symlink or non-directory
    /// component. When `create` is true, missing directories are created one component at a time.
    fn resolve_dir(&self, components: &[&str], create: bool) -> Result<PathBuf, Error> {
        let mut cur = self.root.clone();
        for &c in components {
            cur.push(c);
            match fs::symlink_metadata(&cur) {
                Ok(m) => {
                    if m.file_type().is_symlink() {
                        return Err(Error::Sink(format!("{}: refusing to traverse symlink", cur.display())));
                    }
                    if !m.file_type().is_dir() {
                        return Err(Error::Sink(format!("{}: path component is not a directory", cur.display())));
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound && create => {
                    match fs::create_dir(&cur) {
                        Ok(()) => {}
                        Err(e2) if e2.kind() == std::io::ErrorKind::AlreadyExists => {
                            let m = fs::symlink_metadata(&cur).map_err(|err| ke(err, &cur))?;
                            if m.file_type().is_symlink() || !m.file_type().is_dir() {
                                return Err(Error::Sink(format!(
                                    "{}: refusing non-directory or symlink",
                                    cur.display()
                                )));
                            }
                        }
                        Err(e2) => return Err(ke(e2, &cur)),
                    }
                }
                Err(e) => return Err(ke(e, &cur)),
            }
        }
        Ok(cur)
    }

    /// Walks a resolved symlink target path inside `self.root` and refuses if any existing
    /// intermediate or final component is a symlink (blocks pre-existing symlink escapes like
    /// `root/pre -> /outside` followed by `escape -> pre/secret` or `escape -> pre`, as well
    /// as chained symlinks). Missing trailing components are allowed so forward-referenced
    /// symlinks created before their target file still restore cleanly.
    fn reject_symlink_in_target_path(&self, resolved: &[&str], target: &str) -> Result<(), Error> {
        let mut cur = self.root.clone();
        for &c in resolved {
            cur.push(c);
            match fs::symlink_metadata(&cur) {
                Ok(m) => {
                    if m.file_type().is_symlink() {
                        return Err(Error::Sink(format!(
                            "{}: refusing symlink target {target:?} traversing existing symlink",
                            cur.display()
                        )));
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => break,
                Err(e) => return Err(ke(e, &cur)),
            }
        }
        Ok(())
    }
}

fn ke(e: std::io::Error, p: &Path) -> Error {
    Error::Sink(format!("{}: {e}", p.display()))
}

fn systime(t: Timestamp) -> SystemTime {
    let nanos = t.nanos.min(999_999_999);
    if t.secs >= 0 {
        UNIX_EPOCH.checked_add(Duration::new(t.secs as u64, nanos)).unwrap_or(UNIX_EPOCH)
    } else {
        UNIX_EPOCH.checked_sub(Duration::from_secs(t.secs.unsigned_abs())).unwrap_or(UNIX_EPOCH)
    }
}

impl Sink for FsSink {
    fn create_dir(&mut self, path: &str, _node: &Node) -> Result<(), Error> {
        let comps = parse_rel_components(path)?;
        self.resolve_dir(&comps, true)?;
        Ok(())
    }
    fn finish_dir(&mut self, path: &str, node: &Node) -> Result<(), Error> {
        let comps = parse_rel_components(path)?;
        let p = self.resolve_dir(&comps, false)?;
        let mut opts = fs::OpenOptions::new();
        opts.read(true);
        #[cfg(unix)]
        apply_no_follow(&mut opts);
        if let Ok(d) = opts.open(&p) {
            let _ = d.set_modified(systime(node.mtime));
        }
        Ok(())
    }
    fn begin_file(&mut self, path: &str, _node: &Node) -> Result<(), Error> {
        self.file = None;
        let comps = parse_rel_components(path)?;
        let (leaf, parents) = comps.split_last().unwrap();
        let mut p = self.resolve_dir(parents, true)?;
        p.push(leaf);

        let f = match fs::symlink_metadata(&p) {
            Ok(m) => {
                if m.file_type().is_symlink() {
                    return Err(Error::Sink(format!("{}: refusing to overwrite symlink", p.display())));
                }
                if !m.file_type().is_file() {
                    return Err(Error::Sink(format!("{}: target is not a regular file", p.display())));
                }
                #[cfg(unix)]
                {
                    use std::os::unix::fs::MetadataExt;
                    if m.nlink() > 1 {
                        return Err(Error::Sink(format!(
                            "{}: refusing to overwrite hard-linked file",
                            p.display()
                        )));
                    }
                }
                let mut opts = fs::OpenOptions::new();
                opts.write(true).truncate(true);
                #[cfg(unix)]
                apply_no_follow(&mut opts);
                opts.open(&p).map_err(|e| ke(e, &p))?
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                let mut opts = fs::OpenOptions::new();
                opts.write(true).create_new(true);
                #[cfg(unix)]
                apply_no_follow(&mut opts);
                opts.open(&p).map_err(|e| ke(e, &p))?
            }
            Err(e) => return Err(ke(e, &p)),
        };
        let fm = f.metadata().map_err(|e| ke(e, &p))?;
        if !fm.is_file() {
            return Err(Error::Sink(format!("{}: opened target is not a regular file", p.display())));
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            if fm.nlink() > 1 {
                return Err(Error::Sink(format!(
                    "{}: refusing to overwrite hard-linked file",
                    p.display()
                )));
            }
        }
        self.file = Some((f, p));
        Ok(())
    }
    fn write(&mut self, data: &[u8]) -> Result<(), Error> {
        let (f, _) = self.file.as_mut().ok_or_else(|| Error::Sink("write without a file".into()))?;
        f.write_all(data).map_err(|e| Error::Sink(e.to_string()))
    }
    fn end_file(&mut self, path: &str, node: &Node) -> Result<(), Error> {
        parse_rel_components(path)?;
        let (f, p) = self.file.take().ok_or_else(|| Error::Sink("end without a file".into()))?;
        f.set_modified(systime(node.mtime)).map_err(|e| ke(e, &p))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            if node.mode & 0o777 != 0 {
                // Strip setuid/setgid/sticky bits on restore; only restore rwx bits.
                let _ = f.set_permissions(fs::Permissions::from_mode(node.mode & 0o777));
            }
        }
        Ok(())
    }
    fn symlink(&mut self, path: &str, node: &Node) -> Result<(), Error> {
        let comps = parse_rel_components(path)?;
        let (leaf, parents) = comps.split_last().unwrap();
        let resolved_target = validate_symlink_target(parents, &node.target)?;
        let mut p = self.resolve_dir(parents, true)?;
        self.reject_symlink_in_target_path(&resolved_target, &node.target)?;
        p.push(leaf);
        match fs::symlink_metadata(&p) {
            Ok(_) => {
                return Err(Error::Sink(format!(
                    "{}: refusing to overwrite existing path with symlink",
                    p.display()
                )));
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(ke(e, &p)),
        }
        #[cfg(unix)]
        std::os::unix::fs::symlink(&node.target, &p).map_err(|e| ke(e, &p))?;
        #[cfg(not(unix))]
        let _ = p;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BackupOptions, InitOptions, KdfParams, ParentChoice, Quiet, Repository};
    use rand_chacha::rand_core::SeedableRng;

    #[test]
    fn host_directory_roundtrip() {
        let base = std::env::temp_dir().join(format!("aftercare-fs-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let (src, repo_dir, out) = (base.join("src"), base.join("repo"), base.join("out"));
        fs::create_dir_all(src.join("home/ann/docs")).unwrap();
        let big: Vec<u8> = (0..3_000_000u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8).collect();
        fs::write(src.join("home/ann/docs/big.bin"), &big).unwrap();
        fs::write(src.join("home/ann/note.txt"), b"remember the milk").unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink("note.txt", src.join("home/ann/link")).unwrap();

        let mut rng = rand_chacha::ChaCha20Rng::seed_from_u64(42);
        let opts = InitOptions { kdf: KdfParams { m_cost_kib: 64, t_cost: 1, p_cost: 1 }, ..Default::default() };
        let mut repo = Repository::init(FsBackend::new(&repo_dir).unwrap(), b"pw", &mut rng, &opts).unwrap();
        let bo = BackupOptions { host: "h".into(), parent: ParentChoice::Latest, ..Default::default() };
        let (id, _) = repo.backup(&mut FsSource::new(&src), &["/home"], &bo, &mut rng, &mut Quiet).unwrap();
        assert!(repo_dir.join("config").is_file());
        assert!(fs::read_dir(repo_dir.join("data")).unwrap().count() >= 1);

        let mut repo = Repository::open(FsBackend::new(&repo_dir).unwrap(), b"pw").unwrap();
        assert!(repo.check(true).unwrap().is_ok());
        repo.restore(&id, "/home/ann", &mut FsSink::new(&out).unwrap(), &mut Quiet).unwrap();
        assert_eq!(fs::read(out.join("ann/docs/big.bin")).unwrap(), big);
        assert_eq!(fs::read(out.join("ann/note.txt")).unwrap(), b"remember the milk");
        let m1 = fs::metadata(src.join("home/ann/note.txt")).unwrap().modified().unwrap();
        let m2 = fs::metadata(out.join("ann/note.txt")).unwrap().modified().unwrap();
        assert_eq!(m1, m2);
        #[cfg(unix)]
        assert_eq!(fs::read_link(out.join("ann/link")).unwrap(), Path::new("note.txt"));
        fs::remove_dir_all(&base).unwrap();
    }

    fn temp_dir(tag: &str) -> PathBuf {
        let base = std::env::temp_dir().join(format!("aftercare-fs-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();
        base
    }

    fn file_node(name: &str, mode: u32) -> Node {
        Node {
            name: name.into(),
            kind: NodeKind::File,
            size: 4,
            mtime: Timestamp::from_secs(1_700_000_000),
            mode,
            content: Vec::new(),
            subtree: None,
            target: String::new(),
        }
    }

    fn dir_node(name: &str) -> Node {
        Node {
            name: name.into(),
            kind: NodeKind::Dir,
            size: 0,
            mtime: Timestamp::from_secs(1_700_000_000),
            mode: 0o755,
            content: Vec::new(),
            subtree: None,
            target: String::new(),
        }
    }

    fn link_node(name: &str, target: &str) -> Node {
        Node {
            name: name.into(),
            kind: NodeKind::Symlink,
            size: 0,
            mtime: Timestamp::from_secs(1_700_000_000),
            mode: 0o777,
            content: Vec::new(),
            subtree: None,
            target: target.into(),
        }
    }

    #[test]
    fn sink_rejects_path_traversal_and_bad_components() {
        let base = temp_dir("traversal");
        let root = base.join("root");
        let mut sink = FsSink::new(&root).unwrap();
        let n = file_node("x", 0o644);
        let d = dir_node("x");

        for bad in [
            "",
            ".",
            "..",
            "../outside.txt",
            "a/../../outside.txt",
            "/etc/passwd",
            "a//b",
            "a/./b",
            "a/",
            "a\\b",
            "a\0b",
            "a\nb",
        ] {
            assert!(
                matches!(sink.begin_file(bad, &n), Err(Error::Sink(_))),
                "begin_file must reject {bad:?}"
            );
            assert!(
                matches!(sink.create_dir(bad, &d), Err(Error::Sink(_))),
                "create_dir must reject {bad:?}"
            );
        }
        assert!(!base.join("outside.txt").exists());
        fs::remove_dir_all(&base).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn sink_blocks_symlink_then_write_escape_and_preexisting_symlink_overwrite() {
        let base = temp_dir("symlink-escape");
        let outside = base.join("outside");
        let root = base.join("root");
        fs::create_dir_all(&outside).unwrap();
        fs::create_dir_all(&root).unwrap();
        let victim = outside.join("victim.txt");
        fs::write(&victim, b"untouched").unwrap();

        let mut sink = FsSink::new(&root).unwrap();

        // 1. Escaping symlink targets (absolute or ascending past root) are refused.
        let abs_link = link_node("escape", &outside.to_string_lossy());
        assert!(matches!(sink.symlink("escape", &abs_link), Err(Error::Sink(_))));
        let rel_escape = link_node("escape", "../outside");
        assert!(matches!(sink.symlink("escape", &rel_escape), Err(Error::Sink(_))));
        let nested_escape = link_node("escape", "../../outside");
        assert!(matches!(sink.symlink("a/escape", &nested_escape), Err(Error::Sink(_))));

        // 2. Pre-existing directory symlink `root/escape -> outside` cannot be traversed for file,
        //    subdir, symlink creation, or finish_dir.
        std::os::unix::fs::symlink(&outside, root.join("escape")).unwrap();
        assert!(matches!(sink.begin_file("escape/pwned", &file_node("pwned", 0o644)), Err(Error::Sink(_))));
        assert!(!outside.join("pwned").exists());
        assert!(matches!(sink.create_dir("escape/subdir", &dir_node("subdir")), Err(Error::Sink(_))));
        assert!(!outside.join("subdir").exists());
        assert!(matches!(sink.create_dir("escape", &dir_node("escape")), Err(Error::Sink(_))));
        assert!(matches!(sink.finish_dir("escape", &dir_node("escape")), Err(Error::Sink(_))));
        assert!(matches!(sink.symlink("escape/link", &link_node("link", "x")), Err(Error::Sink(_))));
        assert!(!outside.join("link").exists());

        // 3. Even an allowed in-root relative symlink cannot be traversed by subsequent writes.
        sink.create_dir("real", &dir_node("real")).unwrap();
        sink.symlink("alias", &link_node("alias", "real")).unwrap();
        assert!(matches!(sink.begin_file("alias/pwned", &file_node("pwned", 0o644)), Err(Error::Sink(_))));
        assert!(!root.join("real/pwned").exists());

        // 4. Pre-existing file symlink `root/note.txt -> outside/victim.txt` must not be overwritten.
        std::os::unix::fs::symlink(&victim, root.join("note.txt")).unwrap();
        assert!(matches!(sink.begin_file("note.txt", &file_node("note.txt", 0o644)), Err(Error::Sink(_))));
        assert_eq!(fs::read(&victim).unwrap(), b"untouched");

        // 5. Replacing a pre-existing symlink or file with a symlink fails closed.
        assert!(matches!(sink.symlink("note.txt", &link_node("note.txt", "real")), Err(Error::Sink(_))));

        // 6. Hard-linked pre-existing file pointing outside root must not be overwritten in place.
        fs::hard_link(&victim, root.join("hardlinked.txt")).unwrap();
        assert!(matches!(
            sink.begin_file("hardlinked.txt", &file_node("hardlinked.txt", 0o644)),
            Err(Error::Sink(_))
        ));
        assert_eq!(fs::read(&victim).unwrap(), b"untouched");

        fs::remove_dir_all(&base).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn sink_blocks_symlink_chaining_and_preexisting_target_traversal() {
        let base = temp_dir("symlink-chain");
        let outside = base.join("outside");
        let root = base.join("root");
        fs::create_dir_all(&outside).unwrap();
        fs::create_dir_all(&root).unwrap();
        fs::write(outside.join("secret"), b"top-secret").unwrap();

        let mut sink = FsSink::new(&root).unwrap();

        // 1. Symlink-chaining escape: `a/up -> ..` (resolves to root), then `escape -> a/up/..`
        //    (syntactically depth 0->1->2->1, but on POSIX resolves to root/..).
        sink.create_dir("a", &dir_node("a")).unwrap();
        sink.symlink("a/up", &link_node("up", "..")).unwrap();
        assert!(matches!(sink.symlink("escape", &link_node("escape", "a/up/..")), Err(Error::Sink(_))));
        assert!(!root.join("escape").exists());
        // Even without trailing `..`, pointing through existing symlink `a/up` is rejected.
        assert!(matches!(sink.symlink("chain", &link_node("chain", "a/up/file")), Err(Error::Sink(_))));
        assert!(!root.join("chain").exists());
        // Any `..` after a normal component is rejected statically even before target exists.
        assert!(matches!(sink.symlink("nonexistent_chain", &link_node("x", "dir/sub/..")), Err(Error::Sink(_))));

        // 2. Pre-existing symlink `root/pre -> outside`, then `escape -> pre/secret` or `escape -> pre`.
        std::os::unix::fs::symlink(&outside, root.join("pre")).unwrap();
        assert!(matches!(sink.symlink("escape_secret", &link_node("escape_secret", "pre/secret")), Err(Error::Sink(_))));
        assert!(!root.join("escape_secret").exists());
        assert!(matches!(sink.symlink("escape_dir", &link_node("escape_dir", "pre")), Err(Error::Sink(_))));
        assert!(!root.join("escape_dir").exists());

        // 3. Safe relative symlinks (leading `..` only, no symlink traversal) still work.
        sink.create_dir("sub", &dir_node("sub")).unwrap();
        sink.symlink("sub/link", &link_node("link", "../file.txt")).unwrap();
        assert_eq!(fs::read_link(root.join("sub/link")).unwrap(), Path::new("../file.txt"));
        sink.begin_file("file.txt", &file_node("file.txt", 0o644)).unwrap();
        sink.write(b"safe").unwrap();
        sink.end_file("file.txt", &file_node("file.txt", 0o644)).unwrap();
        assert_eq!(fs::read(root.join("sub/link")).unwrap(), b"safe");

        fs::remove_dir_all(&base).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn nested_backup_restore_safe_relative_symlinks_and_setuid_strip() {
        use std::os::unix::fs::PermissionsExt;

        let base = temp_dir("nested-safe");
        let (src, repo_dir, out) = (base.join("src"), base.join("repo"), base.join("out"));
        fs::create_dir_all(src.join("proj/a/b")).unwrap();
        fs::write(src.join("proj/top.txt"), b"top-level").unwrap();
        fs::write(src.join("proj/a/b/leaf.txt"), b"leaf-data").unwrap();
        // Safe relative symlinks staying inside the restored root.
        std::os::unix::fs::symlink("../../top.txt", src.join("proj/a/b/to_top")).unwrap();
        std::os::unix::fs::symlink("leaf.txt", src.join("proj/a/b/to_leaf")).unwrap();

        let mut rng = rand_chacha::ChaCha20Rng::seed_from_u64(99);
        let opts = InitOptions { kdf: KdfParams { m_cost_kib: 64, t_cost: 1, p_cost: 1 }, ..Default::default() };
        let mut repo = Repository::init(FsBackend::new(&repo_dir).unwrap(), b"pw", &mut rng, &opts).unwrap();
        let bo = BackupOptions { host: "h".into(), parent: ParentChoice::None, ..Default::default() };
        let (id, _) = repo.backup(&mut FsSource::new(&src), &["/proj"], &bo, &mut rng, &mut Quiet).unwrap();

        repo.restore(&id, "/proj", &mut FsSink::new(&out).unwrap(), &mut Quiet).unwrap();
        assert_eq!(fs::read(out.join("proj/top.txt")).unwrap(), b"top-level");
        assert_eq!(fs::read(out.join("proj/a/b/leaf.txt")).unwrap(), b"leaf-data");
        assert_eq!(fs::read_link(out.join("proj/a/b/to_top")).unwrap(), Path::new("../../top.txt"));
        assert_eq!(fs::read_link(out.join("proj/a/b/to_leaf")).unwrap(), Path::new("leaf.txt"));
        assert_eq!(fs::read(out.join("proj/a/b/to_top")).unwrap(), b"top-level");

        // Verify setuid/setgid bits are stripped when restoring via FsSink.
        let mut sink = FsSink::new(&out).unwrap();
        let suid_node = file_node("suid.bin", 0o6755);
        sink.begin_file("suid.bin", &suid_node).unwrap();
        sink.write(b"exec").unwrap();
        sink.end_file("suid.bin", &suid_node).unwrap();
        let mode = fs::metadata(out.join("suid.bin")).unwrap().permissions().mode() & 0o7777;
        assert_eq!(mode, 0o0755);

        // Extreme timestamps must not panic FsSink.
        let mut extreme = file_node("extreme.txt", 0o644);
        extreme.mtime = Timestamp { secs: i64::MAX, nanos: u32::MAX };
        sink.begin_file("extreme.txt", &extreme).unwrap();
        sink.write(b"ok").unwrap();
        sink.end_file("extreme.txt", &extreme).unwrap();

        fs::remove_dir_all(&base).unwrap();
    }

    #[test]
    fn backend_and_source_reject_traversal_and_oom_range() {
        let base = temp_dir("backend-jail");
        let mut be = FsBackend::new(base.join("repo")).unwrap();
        assert!(matches!(be.put(FileKind::Key, "../escape", b"x"), Err(Error::Invalid(_))));
        assert!(matches!(be.get(FileKind::Key, "../escape"), Err(Error::Invalid(_))));
        assert!(matches!(be.delete(FileKind::Key, "../../escape"), Err(Error::Invalid(_))));
        assert!(matches!(be.get(FileKind::Pack, "a/b"), Err(Error::Invalid(_))));

        // Huge get_range length must fail before allocating.
        be.put(FileKind::Key, "tiny", b"abcd").unwrap();
        assert!(matches!(be.get_range(FileKind::Key, "tiny", 0, u32::MAX), Err(Error::Corrupt(_))));
        assert!(matches!(be.get_range(FileKind::Key, "tiny", u64::MAX, 4), Err(Error::Corrupt(_))));

        // FsSource must reject traversal paths.
        let mut src = FsSource::new(base.join("src"));
        assert!(matches!(src.stat("/../etc/passwd"), Err(Error::Invalid(_))));
        assert!(matches!(src.stat("relative/path"), Err(Error::Invalid(_))));

        fs::remove_dir_all(&base).unwrap();
    }
}
