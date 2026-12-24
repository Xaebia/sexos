// SPDX-License-Identifier: GPL-3.0-only
//! btrfs, read only, against images Linux's own btrfs wrote (scripts/make_btrfs_fixture.sh,
//! which lists what each holds; the file contents are recomputed here exactly as
//! scripts/btrfs_fixture_data.py writes them).
extern crate sex_volumes as sv;
#[path = "volumes_common.rs"] mod common;
use sv::{Disk, Entry, Error, Format, Kind, Volume};

fn pattern(seed: u32, len: usize) -> Vec<u8> {
    let mut x = seed.wrapping_mul(0x9E37_79B9) | 1;
    let mut out = Vec::with_capacity(len + 4);
    while out.len() < len { x ^= x << 13; x ^= x >> 17; x ^= x << 5; out.extend_from_slice(&x.to_le_bytes()); }
    out.truncate(len);
    out
}
fn text(name: &str, lines: usize) -> Vec<u8> {
    (0..lines).map(|i| format!("{name} line {i}: the quick brown fox jumps {} times\n", i * 7 % 13)).collect::<String>().into_bytes()
}
fn mount(name: &str) -> (common::MemDisk, Box<dyn Volume>) {
    let mut d = common::fixture(name);
    let v = sv::probe(&mut d).unwrap();
    assert_eq!(v.format(), Format::Btrfs);
    (d, v)
}
fn read_all(v: &mut dyn Volume, d: &mut dyn Disk, path: &str) -> Vec<u8> {
    let size = v.stat(d, path.as_bytes()).unwrap().size as usize;
    let mut buf = vec![0xAA; size + 100];
    assert_eq!(v.read(d, path.as_bytes(), 0, &mut buf).unwrap(), size, "{path}");
    buf.truncate(size);
    buf
}
/// The file read in `chunk`-byte pieces from odd offsets, as a copy would.
fn read_chunked(v: &mut dyn Volume, d: &mut dyn Disk, path: &str, chunk: usize) -> Vec<u8> {
    let size = v.stat(d, path.as_bytes()).unwrap().size as usize;
    let mut out = Vec::new();
    let mut buf = vec![0; chunk];
    while out.len() < size {
        let n = v.read(d, path.as_bytes(), out.len() as u64, &mut buf).unwrap();
        assert!(n > 0, "{path}: short read at {}", out.len());
        out.extend_from_slice(&buf[..n]);
    }
    out
}
#[track_caller]
fn same(got: &[u8], want: &[u8], what: &str) {
    if let Some(i) = got.iter().zip(want).position(|(a, b)| a != b) { panic!("{what}: differs at {i}"); }
    assert_eq!(got.len(), want.len(), "{what}: length");
}
fn names(mut l: Vec<Entry>) -> Vec<(String, Kind, u64)> {
    l.sort_by(|a, b| a.name.cmp(&b.name));
    l.into_iter().map(|e| (e.name, e.kind, e.size)).collect()
}

#[test]
fn btrfs_root_and_metadata() {
    let (mut d, mut v) = mount("btrfs");
    assert_eq!(v.label(), "GAMES");
    assert!(v.read_only());
    let (total, free) = v.statfs(&mut d).unwrap();
    assert_eq!(total, 128 << 20);
    assert!(free > 0 && free < total);
    let root = names(v.list(&mut d, b"").unwrap());
    let want: Vec<(String, Kind)> = [("Grüße ünïcødé.txt", Kind::File), ("games", Kind::Dir), ("hello.txt", Kind::File), ("link", Kind::File),
        ("lzo", Kind::Dir), ("many", Kind::Dir), ("plain", Kind::Dir), ("snap", Kind::Dir), ("zlib", Kind::Dir), ("zstd", Kind::Dir)]
        .iter().map(|(n, k)| (n.to_string(), *k)).collect();
    assert_eq!(root.iter().map(|(n, k, _)| (n.clone(), *k)).collect::<Vec<_>>(), want, "the FIFO is left out");
    assert_eq!(read_all(&mut *v, &mut d, "hello.txt"), b"hello from btrfs\n");
    assert_eq!(read_all(&mut *v, &mut d, "Grüße ünïcødé.txt"), b"unicode\n");
    assert_eq!(read_all(&mut *v, &mut d, "link"), b"plain/big.bin", "a symlink reads as its target");
    let st = v.stat(&mut d, b"plain/big.bin").unwrap();
    assert_eq!((st.kind, st.size), (Kind::File, 300000));
    assert!(st.mtime > 1_700_000_000, "mtime {}", st.mtime);
    assert_eq!(v.stat(&mut d, b"plain").unwrap().kind, Kind::Dir);
}

/// The bytes `Volume::extents` points at, read from the bare disk.
fn read_extents(v: &mut dyn Volume, d: &mut dyn Disk, path: &str, offset: u64, len: u64) -> (usize, Vec<u8>) {
    let runs = v.extents(d, path.as_bytes(), offset, len).unwrap();
    let mut out = Vec::new();
    for (at, n) in &runs {
        let start = out.len();
        out.resize(start + *n as usize, 0);
        sv::read_bytes(d, *at, &mut out[start..]).unwrap();
    }
    assert!(out.len() as u64 <= len);
    (runs.len(), out)
}

#[test]
fn btrfs_extents_are_where_the_bytes_are() {
    let (mut d, mut v) = mount("btrfs");
    let (mut d, v) = (&mut d, &mut *v);
    for (path, whole) in [("plain/big.bin", true), ("plain/frag.bin", true), ("games/game.exe", true), ("snap/game.exe", true),
        ("plain/holey.bin", false), ("plain/prealloc.bin", false), ("zstd/mixed.bin", false), ("zlib/text.txt", false), ("lzo/small.txt", false), ("hello.txt", false)] {
        let want = read_all(v, d, path);
        for offset in (0..want.len() as u64).step_by(4096) {
            for len in [4096, 65536, 1 << 25] {
                let (_, got) = read_extents(v, &mut *d, path, offset, len);
                same(&got, &want[offset as usize..][..got.len()], path);
                if whole { assert_eq!(got.len() as u64, len.min(want.len() as u64 - offset), "{path} at {offset}"); }
            }
        }
        assert!(v.extents(d, path.as_bytes(), want.len() as u64, 4096).unwrap().is_empty());
    }
    assert!(read_extents(v, &mut *d, "plain/frag.bin", 0, 1 << 25).0 > 1, "in pieces on the disk");
    assert_eq!(read_extents(v, &mut *d, "plain/holey.bin", 0, 1 << 25).1.len(), 8192, "up to the hole");
    // Nothing of a compressed or inline file, or of reserved space, is on the disk as it is.
    for path in ["zlib/text.txt", "lzo/text.txt", "zstd/text.txt", "hello.txt", "plain/prealloc.bin"] {
        assert_eq!(v.extents(d, path.as_bytes(), 0, 1 << 20).unwrap(), [], "{path}");
    }
    assert_eq!(v.extents(d, b"plain", 0, 4096), Err(Error::Unsupported));
    assert_eq!(v.extents(d, b"link", 0, 4096), Err(Error::Unsupported));
}

#[test]
fn btrfs_plain_files() {
    let (mut d, mut v) = mount("btrfs");
    same(&read_all(&mut *v, &mut d, "plain/big.bin"), &pattern(1, 300000), "big");
    same(&read_chunked(&mut *v, &mut d, "plain/big.bin", 7777), &pattern(1, 300000), "big in pieces");
    let mut holey = vec![0u8; 600000];
    holey[..5000].copy_from_slice(&pattern(2, 5000));
    holey[300000..307000].copy_from_slice(&pattern(3, 7000));
    same(&read_all(&mut *v, &mut d, "plain/holey.bin"), &holey, "holey");
    same(&read_chunked(&mut *v, &mut d, "plain/holey.bin", 4099), &holey, "holey in pieces");
    let mut pre = vec![0u8; 65536];
    pre[8192..9192].copy_from_slice(&pattern(4, 1000));
    same(&read_all(&mut *v, &mut d, "plain/prealloc.bin"), &pre, "prealloc");
    same(&read_all(&mut *v, &mut d, "plain/frag.bin"), &pattern(5, 300 * 4096), "fragmented");
    same(&read_chunked(&mut *v, &mut d, "plain/frag.bin", 65536 + 3), &pattern(5, 300 * 4096), "fragmented in pieces");
    // Reads past the end and from the middle.
    let mut buf = [0u8; 10];
    assert_eq!(v.read(&mut d, b"plain/big.bin", 300000, &mut buf).unwrap(), 0);
    assert_eq!(v.read(&mut d, b"plain/big.bin", 299995, &mut buf).unwrap(), 5);
    assert_eq!(&buf[..5], &pattern(1, 300000)[299995..]);
}

#[test]
fn btrfs_compressed_files() {
    let (mut d, mut v) = mount("btrfs");
    for c in ["zlib", "lzo", "zstd"] {
        same(&read_all(&mut *v, &mut d, &format!("{c}/text.txt")), &text(c, 20000), c);
        same(&read_chunked(&mut *v, &mut d, &format!("{c}/text.txt"), 10007), &text(c, 20000), &format!("{c} in pieces"));
        same(&read_all(&mut *v, &mut d, &format!("{c}/small.txt")), &text(&format!("small-{c}"), 60), &format!("{c} small"));
    }
    let mut mixed = pattern(6, 100000);
    mixed.extend_from_slice(&text("mix", 5000));
    same(&read_all(&mut *v, &mut d, "zstd/mixed.bin"), &mixed, "mixed");
}

#[test]
fn btrfs_big_folder() {
    let (mut d, mut v) = mount("btrfs");
    let l = names(v.list(&mut d, b"many").unwrap());
    assert_eq!(l.len(), 600);
    for (i, (n, k, size)) in l.iter().enumerate() {
        assert_eq!(n, &format!("entry-{i:04}.txt"));
        assert_eq!((*k, *size), (Kind::File, format!("{i}\n").len() as u64));
    }
    for i in [0, 1, 377, 599] {
        assert_eq!(read_all(&mut *v, &mut d, &format!("many/entry-{i:04}.txt")), format!("{i}\n").into_bytes());
    }
    assert_eq!(v.stat(&mut d, b"many/entry-0600.txt").err(), Some(Error::NotFound));
}

#[test]
fn btrfs_subvolumes_and_snapshots() {
    let (mut d, mut v) = mount("btrfs");
    let games = names(v.list(&mut d, b"games").unwrap());
    assert_eq!(games.iter().map(|e| e.0.as_str()).collect::<Vec<_>>(), ["data", "game.exe", "nested", "new.txt"]);
    same(&read_all(&mut *v, &mut d, "games/game.exe"), &pattern(7, 20000), "game");
    same(&read_all(&mut *v, &mut d, "games/data/level1.pak"), &text("level", 3000), "level");
    assert_eq!(read_all(&mut *v, &mut d, "games/nested/n.txt"), b"nested\n");
    same(&read_all(&mut *v, &mut d, "games/new.txt"), &pattern(8, 20000), "new");
    // The snapshot was taken before new.txt; a nested subvolume isn't part of a snapshot.
    let snap = names(v.list(&mut d, b"snap").unwrap());
    assert!(snap.iter().all(|e| e.0 != "new.txt"), "{snap:?}");
    same(&read_all(&mut *v, &mut d, "snap/game.exe"), &pattern(7, 20000), "snap game");
    assert_eq!(v.list(&mut d, b"snap/nested").unwrap(), Vec::new());
}

#[test]
fn btrfs_default_subvolume_is_the_root() {
    let (mut d, mut v) = mount("btrfs-default");
    assert_eq!(v.label(), "LINUXROOT");
    let root = names(v.list(&mut d, b"").unwrap());
    assert_eq!(root.iter().map(|e| e.0.as_str()).collect::<Vec<_>>(), ["etc", "many"], "top.txt sits outside the default subvolume");
    assert_eq!(read_all(&mut *v, &mut d, "etc/os-release"), b"NAME=\"SexOS test\"\n");
    let many = names(v.list(&mut d, b"many").unwrap());
    assert_eq!(many.len(), 2000);
    for i in [0usize, 1234, 1999] {
        let n = format!("many/name-{i:05}-padding-to-make-items-longer");
        assert_eq!(read_all(&mut *v, &mut d, &n), format!("v{i}\n").into_bytes());
    }
}

#[test]
fn btrfs_errors_and_read_only() {
    let (mut d, mut v) = mount("btrfs");
    assert_eq!(v.stat(&mut d, b"nope").err(), Some(Error::NotFound));
    assert_eq!(v.list(&mut d, b"hello.txt").err(), Some(Error::NotDir));
    assert_eq!(v.read(&mut d, b"plain", 0, &mut [0; 4]).err(), Some(Error::IsDir));
    assert_eq!(v.stat(&mut d, b"link/x").err(), Some(Error::Unsupported), "a symlink mid-path isn't followed");
    assert_eq!(v.stat(&mut d, b"../x").err(), Some(Error::Name));
    let before = d.bytes.clone();
    assert_eq!(v.create(&mut d, b"x").err(), Some(Error::ReadOnly));
    assert_eq!(v.write(&mut d, b"hello.txt", 0, b"x").err(), Some(Error::ReadOnly));
    assert_eq!(v.remove(&mut d, b"hello.txt").err(), Some(Error::ReadOnly));
    assert_eq!(v.mkdir(&mut d, b"y").err(), Some(Error::ReadOnly));
    assert!(d.bytes == before);
}

#[test]
fn btrfs_refuses_unknown_features_and_survives_garbage() {
    // extent tree v2: refused. (Changing the superblock breaks its crc32c, so fix it.)
    let mut d = common::fixture("btrfs");
    let sb = 0x10000;
    d.bytes[sb + 0xBC + 1] |= 0x20;
    let c = !sv::btrfs::crc32c_raw(!0, &d.bytes[sb + 0x20..sb + 4096]);
    d.bytes[sb..sb + 4].copy_from_slice(&c.to_le_bytes());
    assert_eq!(sv::btrfs::Btrfs::mount(&mut d).err(), Some(Error::Unsupported));
    // A bad superblock checksum: not a volume we trust.
    let mut d = common::fixture("btrfs");
    d.bytes[sb + 0x12B] ^= 1;
    assert_eq!(sv::btrfs::Btrfs::mount(&mut d).err(), Some(Error::Corrupt));
    // Random bytes over the metadata: errors are fine, panics are not.
    let clean = common::fixture("btrfs").bytes;
    let mut d = common::fixture("btrfs");
    let len = clean.len();
    for seed in 0..200u32 {
        d.bytes.copy_from_slice(&clean);
        let noise = pattern(1000 + seed, 256);
        for x in noise.chunks(4) {
            let at = u32::from_le_bytes(x.try_into().unwrap()) as usize % len;
            d.bytes[at] = x[0];
        }
        if let Ok(mut v) = sv::btrfs::Btrfs::mount(&mut d) {
            for p in ["", "many", "zstd", "games", "snap"] { let _ = v.list(&mut d, p.as_bytes()); }
            let mut buf = vec![0; 200000];
            for p in ["zlib/text.txt", "lzo/text.txt", "zstd/text.txt", "plain/frag.bin", "zstd/small.txt"] { let _ = v.read(&mut d, p.as_bytes(), 1, &mut buf); }
        }
    }
}

#[test]
fn btrfs_name_hash_matches_linux() {
    // From a Linux-made image: the DIR_ITEM key of "hello.txt" carries this hash.
    let (mut d, mut v) = mount("btrfs");
    assert!(v.stat(&mut d, b"hello.txt").is_ok());
    // crc32c("123456789") is e3069283 (standard check value).
    assert_eq!(!sv::btrfs::crc32c_raw(!0, b"123456789"), 0xE306_9283);
}

#[test]
fn btrfs_on_usb_is_locked() {
    let mut d = common::fixture("btrfs");
    let before = d.bytes.clone();
    let mut found = sv::scan_guarded(&mut d, |k| k == "btrfs").unwrap();
    assert_eq!(found.len(), 1);
    let f = &mut found[0];
    let shadow = f.shadow.as_mut().expect("btrfs on USB is locked");
    let mut view = sv::Shadowed::new(&mut d, shadow);
    assert!(!f.volume.list(&mut view, b"").unwrap().is_empty());
    drop(view);
    assert!(d.bytes == before);
    let mut d2 = common::fixture("btrfs");
    assert_eq!(sv::diagnose::sniff(&mut d2), "btrfs");
}
