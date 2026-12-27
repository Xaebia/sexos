//! Security and integrity regressions for tar hardlink resolution,
//! path sanitisation across separators/prefixes, and offset overflow guards.

use std::collections::BTreeMap;

use sex_archive::{no_progress, sanitize_path, Archive, EntryKind, Error, ExtractVisitor, Format, IoError};

fn tar_header(name: &str, size: u64, typeflag: u8, linkname: &str) -> Vec<u8> {
    let mut h = vec![0u8; 512];
    let nb = name.as_bytes();
    assert!(nb.len() <= 100);
    h[..nb.len()].copy_from_slice(nb);
    h[100..107].copy_from_slice(b"0000644");
    h[124..135].copy_from_slice(format!("{size:011o}").as_bytes());
    h[136..147].copy_from_slice(b"00000000000");
    h[156] = typeflag;
    let lb = linkname.as_bytes();
    assert!(lb.len() <= 100);
    h[157..157 + lb.len()].copy_from_slice(lb);
    h[257..263].copy_from_slice(b"ustar\0");
    h[263..265].copy_from_slice(b"00");
    seal_checksum(&mut h);
    h
}

fn tar_header_base256_size(name: &str, size: u64, typeflag: u8) -> Vec<u8> {
    let mut h = vec![0u8; 512];
    let nb = name.as_bytes();
    h[..nb.len()].copy_from_slice(nb);
    h[100..107].copy_from_slice(b"0000644");
    // GNU base-256 positive integer encoding: high bit set on byte 0.
    let mut field = [0u8; 12];
    field[4..12].copy_from_slice(&size.to_be_bytes());
    field[0] = 0x80;
    h[124..136].copy_from_slice(&field);
    h[136..147].copy_from_slice(b"00000000000");
    h[156] = typeflag;
    h[257..263].copy_from_slice(b"ustar\0");
    h[263..265].copy_from_slice(b"00");
    seal_checksum(&mut h);
    h
}

fn seal_checksum(h: &mut [u8]) {
    h[148..156].copy_from_slice(b"        ");
    let sum: u32 = h[..512].iter().map(|&b| b as u32).sum();
    h[148..155].copy_from_slice(format!("{sum:06o}\0").as_bytes());
}

enum RawMember<'a> {
    File(&'a str, &'a [u8]),
    Hardlink(&'a str, &'a str),
    Symlink(&'a str, &'a str),
}

fn pax_record(key: &str, val: &[u8]) -> Vec<u8> {
    let base = key.len() + val.len() + 3;
    let mut len = base + 1;
    loop {
        let digits = len.to_string().len();
        if base + digits == len {
            break;
        }
        len = base + digits;
    }
    let mut rec = format!("{len} {key}=").into_bytes();
    rec.extend_from_slice(val);
    rec.push(b'\n');
    rec
}

fn build_pax_header(records: &[(&str, &str)]) -> Vec<u8> {
    let mut data = Vec::new();
    for (k, v) in records {
        data.extend(pax_record(k, v.as_bytes()));
    }
    let mut out = tar_header("././@PaxHeader", data.len() as u64, b'x', "");
    out.extend_from_slice(&data);
    out.resize(out.len().div_ceil(512) * 512, 0);
    out
}

fn build_tar(members: &[RawMember<'_>]) -> Vec<u8> {
    let mut out = Vec::new();
    for m in members {
        match *m {
            RawMember::File(name, data) => {
                if name.contains('\0') {
                    out.extend(build_pax_header(&[("path", name)]));
                    out.extend(tar_header("placeholder", data.len() as u64, b'0', ""));
                } else {
                    out.extend(tar_header(name, data.len() as u64, b'0', ""));
                }
                out.extend_from_slice(data);
                out.resize(out.len().div_ceil(512) * 512, 0);
            }
            RawMember::Hardlink(name, target) => {
                if target.contains('\0') {
                    out.extend(build_pax_header(&[("linkpath", target)]));
                    out.extend(tar_header(name, 0, b'1', "placeholder"));
                } else {
                    out.extend(tar_header(name, 0, b'1', target));
                }
            }
            RawMember::Symlink(name, target) => {
                if target.contains('\0') {
                    out.extend(build_pax_header(&[("linkpath", target)]));
                    out.extend(tar_header(name, 0, b'2', "placeholder"));
                } else {
                    out.extend(tar_header(name, 0, b'2', target));
                }
            }
        }
    }
    out.resize(out.len() + 1024, 0);
    out
}

/// Minimal RFC 1952 gzip wrapping a single DEFLATE stored block (<= 65535 bytes).
fn gzip_stored(data: &[u8]) -> Vec<u8> {
    assert!(data.len() <= u16::MAX as usize);
    let mut out = vec![0x1f, 0x8b, 0x08, 0x00, 0, 0, 0, 0, 0x00, 0x03];
    let len = data.len() as u16;
    let nlen = !len;
    out.push(0x01); // BFINAL=1, BTYPE=00 (stored)
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(&nlen.to_le_bytes());
    out.extend_from_slice(data);
    out.extend_from_slice(&crc32fast::hash(data).to_le_bytes());
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out
}

#[derive(Default)]
struct Collector {
    begun: Vec<String>,
    ended: Vec<String>,
    files: BTreeMap<String, Vec<u8>>,
    cur: Option<String>,
    rejected: Vec<String>,
}

impl Collector {
    fn new() -> Self {
        Self::default()
    }
}

impl ExtractVisitor for Collector {
    fn begin(&mut self, _entry: &sex_archive::Entry, path: &str) -> bool {
        self.begun.push(path.to_string());
        self.cur = Some(path.to_string());
        self.files.insert(path.to_string(), Vec::new());
        true
    }
    fn data(&mut self, bytes: &[u8]) -> Result<(), IoError> {
        self.files.get_mut(self.cur.as_ref().unwrap()).unwrap().extend_from_slice(bytes);
        Ok(())
    }
    fn end(&mut self, _entry: &sex_archive::Entry) -> Result<(), IoError> {
        self.ended.push(self.cur.take().unwrap());
        Ok(())
    }
    fn rejected(&mut self, entry: &sex_archive::Entry) {
        self.rejected.push(entry.raw_path.clone());
    }
}

#[test]
fn sanitize_path_matrix() {
    let accepted = [
        ("./a//b/./c", "a/b/c"),
        ("a/b/", "a/b"),
        (r"a\b\c", "a/b/c"),
        (r"a\b\", "a/b"),
        (r".\a\.\b", "a/b"),
        (r"a/b\c", "a/b/c"),
        ("./", ""),
        (r".\", ""),
        ("..hidden", "..hidden"),
        ("foo...", "foo..."),
        ("Makefile.", "Makefile."),
    ];
    for (raw, want) in accepted {
        assert_eq!(sanitize_path(raw).unwrap(), want, "raw={raw:?}");
    }

    let rejected = [
        "../a",
        "a/../../b",
        "a/..",
        "/abs",
        "//server/share/x",
        r"/\evil",
        r"\/evil",
        r"..\evil",
        r"a\..\b",
        r"a/..\b",
        r"a\../b",
        r"a\..",
        r"\abs",
        r"\\server\share\x",
        r"\\?\C:\win",
        "C:/win",
        r"C:\win",
        "c:evil",
        r"./C:\win",
        r".\c:/win",
        "a\0b",
        "..",
        ".. ",
        ".. .",
        "...",
        "a/.. /b",
    ];
    for bad in rejected {
        assert!(matches!(sanitize_path(bad), Err(Error::UnsafePath(_))), "expected UnsafePath for {bad:?}");
    }
}

#[test]
fn tar_hardlink_to_unsafe_traversal_target_rejected() {
    let unsafe_targets = [
        "../secret.txt",
        "/etc/passwd",
        "a/../secret.txt",
        r"..\secret.txt",
        r"a\..\secret.txt",
        r"\\server\share\x",
        r"C:\windows\win.ini",
        "dir/..",
        "secret\0.txt",
        r"a/.. /secret.txt",
    ];

    for (idx, target) in unsafe_targets.iter().enumerate() {
        let link_name = format!("innocent_{idx}.txt");
        let tar = build_tar(&[
            RawMember::File(target, b"TOP_SECRET"),
            RawMember::Hardlink(&link_name, target),
            RawMember::File("good.txt", b"ok"),
        ]);
        let a = Archive::open(tar).unwrap();
        assert_eq!(a.format(), Format::Tar);
        assert!(!a.entries()[0].safe, "target entry must be unsafe: {target:?}");
        assert_eq!(a.entries()[1].kind, EntryKind::Hardlink);

        let mut sink = Vec::new();
        let err = a.extract(1, &mut sink, &mut no_progress).unwrap_err();
        assert!(matches!(err, Error::UnsafePath(_)), "target={target:?} got {err:?}");
        assert!(sink.is_empty(), "sink must stay empty for target={target:?}");

        let mut c = Collector::new();
        a.extract_all(&mut c, &mut no_progress).unwrap();
        assert_eq!(c.begun, vec!["good.txt"], "target={target:?}");
        assert_eq!(c.ended, vec!["good.txt"], "target={target:?}");
        assert_eq!(c.files.get("good.txt").map(Vec::as_slice), Some(&b"ok"[..]));
        assert!(!c.files.contains_key(&link_name), "leaked target={target:?}");
        assert_eq!(c.rejected, vec![target.to_string(), link_name], "target={target:?}");
    }
}

#[test]
fn tar_hardlink_empty_or_dot_target_rejected() {
    for target in ["", ".", "./", r".\"] {
        let tar = build_tar(&[
            RawMember::File("a.txt", b"data"),
            RawMember::Hardlink("badlink", target),
        ]);
        let a = Archive::open(tar).unwrap();
        let mut sink = Vec::new();
        let err = a.extract(1, &mut sink, &mut no_progress).unwrap_err();
        assert!(matches!(err, Error::UnsafePath(_)), "target={target:?} got {err:?}");
        assert!(sink.is_empty());

        let mut c = Collector::new();
        a.extract_all(&mut c, &mut no_progress).unwrap();
        assert!(c.begun.contains(&"a.txt".to_string()));
        assert!(!c.begun.contains(&"badlink".to_string()));
        assert_eq!(c.rejected, vec!["badlink".to_string()]);
    }
}

#[test]
fn tar_gz_hardlink_to_unsafe_target_rejected_without_begin() {
    let tar = build_tar(&[
        RawMember::File("../secret.txt", b"TOP_SECRET"),
        RawMember::Hardlink("innocent.txt", "../secret.txt"),
        RawMember::Hardlink("backslash_link.txt", r"a\..\secret.txt"),
        RawMember::File("good.txt", b"safe"),
    ]);
    let gz = gzip_stored(&tar);
    let a = Archive::open(gz).unwrap();
    assert_eq!(a.format(), Format::TarGz);

    let mut sink = Vec::new();
    assert!(matches!(a.extract(1, &mut sink, &mut no_progress), Err(Error::UnsafePath(_))));
    assert!(sink.is_empty());
    assert!(matches!(a.extract(2, &mut sink, &mut no_progress), Err(Error::UnsafePath(_))));
    assert!(sink.is_empty());

    let mut c = Collector::new();
    a.extract_all(&mut c, &mut no_progress).unwrap();
    assert_eq!(c.begun, vec!["good.txt"]);
    assert_eq!(c.ended, vec!["good.txt"]);
    assert_eq!(c.files.get("good.txt").map(Vec::as_slice), Some(&b"safe"[..]));
    assert_eq!(c.rejected, vec!["../secret.txt", "innocent.txt", "backslash_link.txt"]);
}

#[test]
fn tar_hardlink_valid_relative_and_backslash_targets_extract() {
    let tar = build_tar(&[
        RawMember::File("dir/file.txt", b"payload-1"),
        RawMember::Hardlink("link_dot", "./dir/file.txt"),
        RawMember::Hardlink("link_bs", r"dir\file.txt"),
    ]);
    for bytes in [tar.clone(), gzip_stored(&tar)] {
        let a = Archive::open(bytes).unwrap();
        for name in ["link_dot", "link_bs"] {
            let idx = a.find(name).unwrap();
            let mut sink = Vec::new();
            let ext = a.extract(idx, &mut sink, &mut no_progress).unwrap();
            assert_eq!(ext.path, name);
            assert_eq!(sink, b"payload-1");
        }
        let mut c = Collector::new();
        a.extract_all(&mut c, &mut no_progress).unwrap();
        assert!(c.rejected.is_empty());
        assert_eq!(c.files.get("link_dot").map(Vec::as_slice), Some(&b"payload-1"[..]));
        assert_eq!(c.files.get("link_bs").map(Vec::as_slice), Some(&b"payload-1"[..]));
    }
}

#[test]
fn tar_backslash_and_unc_paths_marked_unsafe() {
    let bad_names = [
        r"..\evil.txt",
        r"a\..\evil.txt",
        r"\etc\passwd",
        r"\\server\share\x",
        r"\\?\C:\win",
        "//server/share/x",
        r"/\evil",
        r"\/evil",
        r"C:\win",
        r".\C:\win",
        r"a/.. /b",
        "...",
    ];
    let mut members: Vec<RawMember<'_>> = bad_names.iter().map(|&n| RawMember::File(n, b"bad")).collect();
    members.push(RawMember::File(r"fine\name.txt", b"good"));
    let a = Archive::open(build_tar(&members)).unwrap();
    for i in 0..bad_names.len() {
        assert!(!a.entries()[i].safe, "must be unsafe: {:?}", bad_names[i]);
        let mut sink = Vec::new();
        assert!(matches!(a.extract(i, &mut sink, &mut no_progress), Err(Error::UnsafePath(_))));
        assert!(sink.is_empty());
    }
    let good = a.entries().last().unwrap();
    assert!(good.safe);
    assert_eq!(good.path, "fine/name.txt");
    let root: Vec<_> = a.list_dir("").unwrap().into_iter().map(|d| d.name).collect();
    assert_eq!(root, vec!["fine"]);
    let mut c = Collector::new();
    a.extract_all(&mut c, &mut no_progress).unwrap();
    assert_eq!(c.files.keys().collect::<Vec<_>>(), vec!["fine/name.txt"]);
    assert_eq!(c.rejected.len(), bad_names.len());
}

#[test]
fn tar_gnu_base256_size_overflow_rejected() {
    // u64::MAX - 511 is an exact multiple of 512 (pad == 0), so tar::scan passes
    // it straight to SrcReader::skip, where unchecked pos + (n - buffered) wraps to 0.
    let mut tar = tar_header_base256_size("huge.bin", u64::MAX - 511, b'0');
    tar.resize(tar.len() + 1024, 0);
    assert!(Archive::open(tar).is_err());
}

#[test]
fn tar_empty_normalized_non_dir_entries_rejected() {
    let tar = build_tar(&[
        RawMember::File(".", b"dot"),
        RawMember::File("", b"empty"),
        RawMember::File(r".\", b"bsdot"),
        RawMember::Hardlink("./", "good.txt"),
        RawMember::File("good.txt", b"ok"),
    ]);
    let a = Archive::open(tar).unwrap();
    assert_eq!(a.entries().len(), 5);
    assert_eq!(a.find(""), None);
    assert_eq!(a.find("/"), None);
    for i in 0..4 {
        assert!(!a.entries()[i].safe, "entry {i} ({:?}) must be unsafe", a.entries()[i].raw_path);
        let mut sink = Vec::new();
        assert!(matches!(a.extract(i, &mut sink, &mut no_progress), Err(Error::UnsafePath(_))));
        assert!(sink.is_empty());
    }
    let root: Vec<_> = a.list_dir("").unwrap().into_iter().map(|d| d.name).collect();
    assert_eq!(root, vec!["good.txt"]);
    let mut c = Collector::new();
    a.extract_all(&mut c, &mut no_progress).unwrap();
    assert_eq!(c.begun, vec!["good.txt"]);
    assert_eq!(c.ended, vec!["good.txt"]);
    assert_eq!(c.files.get("good.txt").map(Vec::as_slice), Some(&b"ok"[..]));
    assert_eq!(c.rejected, vec![".", "", r".\", "./"]);
}

#[test]
fn tar_hardlink_negative_kinds_rejected() {
    // Hardlink to symlink, shadowing symlink over an earlier file, missing target,
    // chained hardlinks (both unsafe and safe), and self-hardlink.
    let tar = build_tar(&[
        RawMember::File("real.txt", b"real"),
        RawMember::Symlink("sym", "real.txt"),
        RawMember::Hardlink("h_sym", "sym"),
        RawMember::File("tgt", b"old"),
        RawMember::Symlink("tgt", "/etc/passwd"),
        RawMember::Hardlink("h_shadow", "tgt"),
        RawMember::Hardlink("h_missing", "missing.txt"),
        RawMember::File("../secret.txt", b"TOP_SECRET"),
        RawMember::Hardlink("chain_b_unsafe", "../secret.txt"),
        RawMember::Hardlink("chain_a_unsafe", "chain_b_unsafe"),
        RawMember::Hardlink("chain_b_safe", "real.txt"),
        RawMember::Hardlink("chain_a_safe", "chain_b_safe"),
        RawMember::Hardlink("self_link", "self_link"),
    ]);
    let a = Archive::open(tar).unwrap();
    for (name, expect_unsafe) in [
        ("h_sym", false),
        // The shadowing symlink points outside the archive, so it is itself unsafe: fail closed.
        ("h_shadow", true),
        ("h_missing", false),
        ("chain_b_unsafe", true),
        ("chain_a_unsafe", true), // its target link is itself unsafe
        ("chain_a_safe", false),
        ("self_link", false),
    ] {
        // By raw name: a link whose own target escapes is itself unsafe and hidden from `find`.
        let idx = a.entries().iter().rposition(|e| e.raw_path == name).unwrap();
        let mut sink = Vec::new();
        let err = a.extract(idx, &mut sink, &mut no_progress).unwrap_err();
        if expect_unsafe {
            assert!(matches!(err, Error::UnsafePath(_)), "{name}: got {err:?}");
        } else {
            assert_eq!(err, Error::NotAFile, "{name}: got {err:?}");
        }
        assert!(sink.is_empty(), "{name}: sink must stay empty");
    }

    // In extract_all, a dangling/symlink/chained/self hardlink fails before visitor.begin.
    for single in [
        build_tar(&[RawMember::File("r", b"x"), RawMember::Symlink("s", "r"), RawMember::Hardlink("h", "s")]),
        build_tar(&[RawMember::Hardlink("h", "missing.txt")]),
        build_tar(&[RawMember::Hardlink("a", "a")]),
    ] {
        let arch = Archive::open(single).unwrap();
        let mut c = Collector::new();
        assert_eq!(arch.extract_all(&mut c, &mut no_progress), Err(Error::NotAFile));
        assert!(!c.begun.iter().any(|p| p == "h" || p == "a"));
    }
    // A hardlink to a member shadowed by an escaping symlink resolves to an unsafe
    // member: extract_all rejects the link and goes on, never opening it.
    let arch = Archive::open(build_tar(&[RawMember::File("t", b"old"), RawMember::Symlink("t", "/etc/passwd"), RawMember::Hardlink("h", "t")])).unwrap();
    let mut c = Collector::new();
    assert_eq!(arch.extract_all(&mut c, &mut no_progress), Ok(()));
    assert!(!c.begun.iter().any(|p| p == "h"));
    assert!(c.rejected.iter().any(|p| p == "h"), "{:?}", c.rejected);
}
