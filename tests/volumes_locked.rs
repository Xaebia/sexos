// SPDX-License-Identifier: GPL-3.0-only
//! Linux volumes on removable disks are mounted locked: through `Shadowed`, so neither
//! the mount (journal replay included) nor any later call writes the disk. And the probe
//! Files logs for a disk it can't mount says what is on it.
extern crate sex_volumes as sv;
#[path = "volumes_common.rs"] mod common;
use common::{run, temp, tool, MemDisk};
use sv::{Disk, Volume, SECTOR};

/// A disk that counts the writes and flushes that reach it.
struct Counting<'a> { d: &'a mut MemDisk, writes: usize }
impl Disk for Counting<'_> {
    fn sectors(&self) -> u64 { self.d.sectors() }
    fn read(&mut self, lba: u64, buf: &mut [u8]) -> sv::Result<()> { self.d.read(lba, buf) }
    fn write(&mut self, lba: u64, buf: &[u8]) -> sv::Result<()> { self.writes += 1; self.d.write(lba, buf) }
    fn flush(&mut self) -> sv::Result<()> { self.writes += 1; Ok(()) }
}
fn linux(kind: &str) -> bool { matches!(kind, "ext" | "btrfs") }

fn read_all(v: &mut dyn Volume, d: &mut dyn Disk, path: &str) -> Vec<u8> {
    let size = v.stat(d, path.as_bytes()).unwrap().size as usize;
    let mut buf = vec![0; size];
    assert_eq!(v.read(d, path.as_bytes(), 0, &mut buf).unwrap(), size, "{path}");
    buf
}

/// The ext4 fixture inside a GPT partition of type "Linux filesystem data".
fn gpt_with(fs: &MemDisk) -> MemDisk {
    let start = 2048u64;
    let len = fs.sectors();
    let mut d = MemDisk::new(start + len + 64);
    let total = d.sectors();
    // Protective MBR.
    d.bytes[446 + 4] = 0xEE;
    d.bytes[446 + 8..446 + 12].copy_from_slice(&1u32.to_le_bytes());
    d.bytes[446 + 12..446 + 16].copy_from_slice(&((total - 1).min(u32::MAX as u64) as u32).to_le_bytes());
    d.bytes[510] = 0x55;
    d.bytes[511] = 0xAA;
    let h = SECTOR;
    d.bytes[h..h + 8].copy_from_slice(b"EFI PART");
    d.bytes[h + 48..h + 56].copy_from_slice(&(total - 34).to_le_bytes());
    d.bytes[h + 72..h + 80].copy_from_slice(&2u64.to_le_bytes());
    d.bytes[h + 80..h + 84].copy_from_slice(&128u32.to_le_bytes());
    d.bytes[h + 84..h + 88].copy_from_slice(&128u32.to_le_bytes());
    let e = 2 * SECTOR;
    // 0fc63daf-8483-4772-8e79-3d69d8477de4, mixed endian as GPT stores it.
    d.bytes[e..e + 16].copy_from_slice(&[0xaf, 0x3d, 0xc6, 0x0f, 0x83, 0x84, 0x72, 0x47, 0x8e, 0x79, 0x3d, 0x69, 0xd8, 0x47, 0x7d, 0xe4]);
    d.bytes[e + 32..e + 40].copy_from_slice(&start.to_le_bytes());
    d.bytes[e + 40..e + 48].copy_from_slice(&(start + len - 1).to_le_bytes());
    for (k, c) in "games".encode_utf16().enumerate() { d.bytes[e + 56 + 2 * k..e + 58 + 2 * k].copy_from_slice(&c.to_le_bytes()); }
    let at = start as usize * SECTOR;
    d.bytes[at..at + fs.bytes.len()].copy_from_slice(&fs.bytes);
    d
}

#[test]
fn ext4_on_gpt_mounts_locked_and_is_never_written() {
    let fs = common::fixture("ext4");
    let mut d = gpt_with(&fs);
    let before = d.bytes.clone();
    let mut c = Counting { d: &mut d, writes: 0 };
    let mut found = sv::scan_guarded(&mut c, linux).unwrap();
    assert_eq!(found.len(), 1);
    let f = &mut found[0];
    assert_eq!(f.start, 2048);
    let shadow = f.shadow.as_mut().expect("ext4 on a removable disk is locked");
    let mut slice = sv::Slice { disk: &mut c, start: 2048, len: fs.sectors() };
    let mut view = sv::Shadowed::new(&mut slice, shadow);
    assert!(!f.volume.list(&mut view, b"").unwrap().is_empty());
    // Whatever the volume itself would allow, nothing reaches the disk.
    let _ = f.volume.create(&mut view, b"new.txt");
    let _ = f.volume.write(&mut view, b"new.txt", 0, b"hello");
    let _ = f.volume.sync(&mut view);
    drop(view);
    assert_eq!(c.writes, 0, "a locked volume wrote to the disk");
    assert!(d.bytes == before, "the disk changed");
    // FAT is not locked.
    let mut fat = common::fixture("fat32");
    assert!(sv::scan_guarded(&mut fat, linux).unwrap()[0].shadow.is_none());
}

#[test]
fn ext4_journal_replays_into_the_shadow_only() {
    let (Some(mkfs), Some(debugfs)) = (tool("mkfs.ext4"), tool("debugfs")) else { return };
    let seed = temp("locked-seed");
    let _ = std::fs::remove_dir_all(&seed);
    std::fs::create_dir_all(&seed).unwrap();
    std::fs::write(seed.join("kept.txt"), vec![b'o'; 4096]).unwrap();
    let path = temp("locked.img");
    let _ = std::fs::remove_file(&path);
    std::fs::File::create(&path).unwrap().set_len(32 << 20).unwrap();
    let p = path.to_str().unwrap();
    assert!(run(&mkfs, &["-q", "-F", "-b", "4096", "-d", seed.to_str().unwrap(), p]).status.success());
    let block: u64 = String::from_utf8_lossy(&run(&debugfs, &["-R", "bmap /kept.txt 0", p]).stdout).trim().parse().unwrap();
    std::fs::write(seed.join("new.blk"), vec![b'n'; 4096]).unwrap();
    std::fs::write(seed.join("cmds"), format!("jo\njw -b {block} {}\njc\n", seed.join("new.blk").to_str().unwrap())).unwrap();
    run(&debugfs, &["-w", "-f", seed.join("cmds").to_str().unwrap(), p]);
    let mut d = MemDisk::from_file(&path);
    let before = d.bytes.clone();
    let mut c = Counting { d: &mut d, writes: 0 };
    let mut found = sv::scan_guarded(&mut c, linux).unwrap();
    let f = &mut found[0];
    let shadow = f.shadow.as_mut().unwrap();
    assert!(shadow.sectors() > 0, "nothing was replayed");
    let mut view = sv::Shadowed::new(&mut c, shadow);
    assert_eq!(read_all(f.volume.as_mut(), &mut view, "kept.txt"), vec![b'n'; 4096], "reads don't see the replayed journal");
    drop(view);
    assert_eq!(c.writes, 0);
    assert!(d.bytes == before, "the replay reached the disk");
    let _ = std::fs::remove_file(&path);
    let _ = std::fs::remove_dir_all(&seed);
}

#[test]
fn probe_lines_name_the_table_type_and_filesystem() {
    let fs = common::fixture("ext4");
    let mut d = gpt_with(&fs);
    let lines = sv::diagnose::describe(&mut sv::NoWrite(&mut d));
    assert!(lines[0].starts_with("table=gpt"), "{lines:?}");
    assert!(lines[1].contains("type=0fc63daf-8483-4772-8e79-3d69d8477de4 (linux-data) name=games"), "{lines:?}");
    assert!(lines[1].contains("found=ext") && lines[1].contains("mounts=ext4") && lines[1].contains("incompat="), "{lines:?}");
    // A partition whose filesystem we can't read still says what it is.
    let mut odd = MemDisk::new(fs.sectors());
    odd.bytes[0..4].copy_from_slice(b"XFSB");
    let mut d = gpt_with(&odd);
    let lines = sv::diagnose::describe(&mut d);
    assert!(lines[1].contains("found=xfs") && lines[1].contains("mount_error=Unsupported"), "{lines:?}");
    assert_eq!(sv::diagnose::sniff(&mut common::fixture("ntfs")), "ntfs");
    assert_eq!(sv::diagnose::sniff(&mut common::fixture("exfat")), "exfat");
}
