use super::*;
use crate::MemDev;
use std::path::{Path, PathBuf};
use std::process::Command;

pub(crate) fn tool(name: &str) -> bool { Command::new(name).arg("--version").output().is_ok() }
pub(crate) fn run(cmd: &mut Command) -> String {
    let out = cmd.output().unwrap();
    assert!(out.status.success(), "{:?}: {}{}", cmd, String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    String::from_utf8_lossy(&out.stdout).into_owned()
}
pub(crate) fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sexdisk-install-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}
pub(crate) fn seeds(n: u8) -> Seeds { Seeds(core::array::from_fn(|i| [n.wrapping_add(i as u8 * 17); 16])) }

/// A boot image like make_boot_image.py builds: FAT, Limine, its menu, a kernel.
pub(crate) fn image(dir: &Path) -> Vec<u8> {
    let img = dir.join("boot.img");
    std::fs::write(&img, vec![0u8; 24576 * 512]).unwrap();
    run(Command::new("mformat").args(["-i"]).arg(&img).args(["-T", "24576", "-h", "64", "-s", "32", "-v", "SEXOS", "::"]));
    let cfg = dir.join("limine.cfg");
    std::fs::write(&cfg, "TIMEOUT=3\nSERIAL=yes\n\n:SexOS\n    PROTOCOL=limine\n    KERNEL_PATH=boot:///sexos-kernel\n    MODULE_PATH=boot:///servers/sexfiles\n    RESOLUTION=1280x800x32\n").unwrap();
    let efi = dir.join("BOOTX64.EFI");
    std::fs::write(&efi, (0..300_000u32).map(|i| (i * 7 % 251) as u8).collect::<Vec<_>>()).unwrap();
    let kernel = dir.join("sexos-kernel");
    std::fs::write(&kernel, b"kernel bytes").unwrap();
    for d in ["::/EFI", "::/EFI/BOOT"] { run(Command::new("mmd").arg("-i").arg(&img).arg(d)); }
    run(Command::new("mcopy").arg("-i").arg(&img).arg(&efi).arg("::/EFI/BOOT/BOOTX64.EFI"));
    run(Command::new("mcopy").arg("-i").arg(&img).arg(&cfg).arg("::/limine.cfg"));
    run(Command::new("mcopy").arg("-i").arg(&img).arg(&kernel).arg("::/sexos-kernel"));
    std::fs::read(&img).unwrap()
}

/// A disk as Windows leaves it: GPT, a FAT32 ESP with the Windows boot manager and a
/// fallback loader, a "Windows" partition full of data, and free space after it.
pub(crate) fn windows_disk(dir: &Path) -> (PathBuf, u64, u64) {
    let disk = dir.join("disk.img");
    std::fs::write(&disk, vec![0u8; 4 << 30 >> 1]).unwrap(); // 2 GiB
    run(Command::new("sgdisk").args(["-n1:2048:+100M", "-t1:ef00", "-c1:EFI system partition", "-n2:0:+50M", "-t2:0700", "-c2:Basic data partition"]).arg(&disk));
    let esp_off = 2048u64 * 512;
    let target = format!("{}@@{}", disk.display(), esp_off);
    run(Command::new("mformat").args(["-i", &target, "-F", "-T", &(100 * 2048).to_string(), "-v", "ESP", "::"]));
    let boot = dir.join("bootmgfw.efi");
    std::fs::write(&boot, b"windows boot manager").unwrap();
    for d in ["::/EFI", "::/EFI/Microsoft", "::/EFI/Microsoft/Boot", "::/EFI/Boot"] { run(Command::new("mmd").args(["-i", &target, d])); }
    run(Command::new("mcopy").args(["-i", &target]).arg(&boot).arg("::/EFI/Microsoft/Boot/bootmgfw.efi"));
    run(Command::new("mcopy").args(["-i", &target]).arg(&boot).arg("::/EFI/Boot/bootx64.efi"));
    // The Windows partition: recognisable bytes all through it.
    use std::io::{Seek, SeekFrom, Write};
    let mut f = std::fs::OpenOptions::new().write(true).open(&disk).unwrap();
    f.seek(SeekFrom::Start((2048 + 100 * 2048) * 512)).unwrap();
    f.write_all(&(0..50 * 1024 * 1024usize).map(|i| (i % 253) as u8 ^ 0x5A).collect::<Vec<_>>()).unwrap();
    (disk, 2048, 100 * 2048)
}

#[test]
fn installs_beside_windows_without_touching_it() {
    if !tool("sgdisk") || !tool("mformat") { return; }
    let dir = scratch("win");
    let img = image(&dir);
    let (path, esp_first, esp_sectors) = windows_disk(&dir);
    let before = std::fs::read(&path).unwrap();
    let mut d = MemDev(before.clone());
    let mut p = plan(&mut d, Mode::FreeSpace(None), &seeds(1)).unwrap();
    assert!(!p.new_table && !p.new_esp && !p.fallback_free);
    assert_eq!(p.esp, Extent { first: esp_first, sectors: esp_sectors });
    assert_eq!(p.others, vec![Other { name: "Windows".into(), loader: "/EFI/Microsoft/Boot/bootmgfw.efi".into() }]);
    let mut steps = Vec::new();
    let done = apply(&mut d, &mut p, &mut MemDev(img.clone()), &mut |s| steps.push(String::from(s))).unwrap();
    std::fs::write(&path, &d.0).unwrap();

    // The table is valid and keeps both Windows partitions where they were.
    let v = run(Command::new("sgdisk").arg("-v").arg(&path));
    assert!(v.contains("No problems found"), "{v}");
    let table = run(Command::new("sgdisk").arg("-p").arg(&path));
    assert!(table.contains("SexOS system A") && table.contains("Basic data partition"), "{table}");
    // Not one byte of the Windows partition changed.
    let win = (2048 + 100 * 2048) * 512..(2048 + 150 * 2048) * 512;
    assert!(d.0[win.clone()] == before[win], "Windows partition changed");
    // The ESP is clean, keeps Windows' files and has ours.
    let esp = format!("{}@@{}", path.display(), esp_first * 512);
    assert_eq!(run(Command::new("mtype").args(["-i", &esp, "::/EFI/Microsoft/Boot/bootmgfw.efi"])), "windows boot manager");
    assert_eq!(run(Command::new("mtype").args(["-i", &esp, "::/EFI/Boot/bootx64.efi"])), "windows boot manager");
    let esp_bytes = dir.join("esp.img");
    std::fs::write(&esp_bytes, &d.0[esp_first as usize * 512..(esp_first + esp_sectors) as usize * 512]).unwrap();
    if Path::new("/sbin/fsck.vfat").exists() { run(Command::new("/sbin/fsck.vfat").arg("-n").arg(&esp_bytes)); }
    let menu = run(Command::new("mtype").args(["-i", &esp, "::/EFI/BOOT/LIMINE.CFG"]));
    assert!(menu.starts_with(MENU_MARK));
    assert!(menu.contains(&format!("KERNEL_PATH=guid://{}/sexos-kernel", std::str::from_utf8(&p.slot_a_guid.text()).unwrap())), "{menu}");
    assert!(menu.contains(":Windows\n    PROTOCOL=efi_chainload\n    IMAGE_PATH=boot:///EFI/Microsoft/Boot/bootmgfw.efi"), "{menu}");
    assert_eq!(menu.len(), MENU_BYTES);
    // The menu's sectors are where apply said, for in-place rewrites.
    let at = done.menu.first_lba as usize * 512;
    assert_eq!(&d.0[at..at + MENU_MARK.len()], MENU_MARK.as_bytes());
    // Slot A holds the image; the store starts cleared; the probe now finds the store.
    let a = p.slot_a.first as usize * 512;
    assert!(d.0[a..a + img.len()] == img[..]);
    assert_eq!(probe::classify(&mut d).unwrap(), Layout::Sexos { first: p.store.first, sectors: p.store.sectors });
    // Installing again is refused: SexOS is already there.
    assert_eq!(plan(&mut d, Mode::FreeSpace(None), &seeds(2)).unwrap_err(), Error::Exists);
    // SexOS's own slots and store are listed as locked, never as replaceable, whatever their size.
    let (_, parts, _) = list_partitions(&mut d).unwrap();
    let ours: Vec<_> = parts.iter().filter(|q| q.kind == PartKind::SexOs).collect();
    assert_eq!(ours.len(), 3, "{parts:?}");
    for q in &ours {
        assert!(!q.replaceable, "{q:?}");
        assert_eq!(q.protect_reason, Some("SexOS system or store"));
        assert_eq!(plan(&mut d, Mode::ReplacePartition(q.index), &seeds(3)).unwrap_err(), Error::Invalid);
    }
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn whole_disk_and_sizes() {
    if !tool("sgdisk") || !tool("mformat") { return; }
    let dir = scratch("whole");
    let img = image(&dir);
    let mut d = MemDev(vec![0u8; 2 << 30]);
    let mut p = plan(&mut d, Mode::WholeDisk, &seeds(3)).unwrap();
    assert!(p.new_table && p.new_esp && p.fallback_free && p.others.is_empty());
    apply(&mut d, &mut p, &mut MemDev(img), &mut |_| {}).unwrap();
    let path = dir.join("whole.img");
    std::fs::write(&path, &d.0).unwrap();
    assert!(run(Command::new("sgdisk").arg("-v").arg(&path)).contains("No problems found"));
    let esp = format!("{}@@{}", path.display(), p.esp.first * 512);
    assert!(run(Command::new("mdir").args(["-i", &esp, "::/EFI/BOOT"])).contains("BOOTX64"));
    // A size choice; too little space is refused before anything is written.
    let mut small = MemDev(vec![0u8; 1 << 30]);
    assert_eq!(plan(&mut small, Mode::FreeSpace(None), &seeds(4)).unwrap_err(), Error::NoSpace);
    let mut e = MemDev(vec![0u8; 3 << 30]);
    let p = plan(&mut e, Mode::FreeSpace(Some(1200 * 2048)), &seeds(5)).unwrap();
    assert_eq!(p.store.sectors, 1200 * 2048);
    assert!(e.0.iter().all(|&b| b == 0), "planning wrote to the disk");
    // Another system's disk is never taken whole.
    let (win, _, _) = windows_disk(&dir);
    let mut w = MemDev(std::fs::read(&win).unwrap());
    assert_eq!(plan(&mut w, Mode::WholeDisk, &seeds(6)).unwrap_err(), Error::Exists);
    // A damaged primary table (readable only from its backup) is refused before any write.
    w.0[512 + 20] ^= 0xFF;
    let copy = w.0.clone();
    assert_eq!(plan(&mut w, Mode::FreeSpace(None), &seeds(7)).unwrap_err(), Error::Corrupt);
    assert!(w.0 == copy);
    std::fs::remove_dir_all(&dir).ok();
}

/// Pure-Rust FAT32 boot image (runs on any host without mformat/sgdisk).
fn pure_boot_image() -> Vec<u8> {
    let mut img = MemDev(vec![0u8; 40 << 20]); // 40 MiB FAT32
    fat::format_fat32(&mut img, b"SEXOS      ").unwrap();
    let f = Fat::open(&mut img).unwrap();
    f.mkdir_p(&mut img, "/EFI/BOOT").unwrap();
    let cfg = b"TIMEOUT=3\nSERIAL=yes\n\n:SexOS\n    PROTOCOL=limine\n    KERNEL_PATH=boot:///KERNEL\n";
    let efi: Vec<u8> = (0..65_536u32).map(|i| (i * 13 % 251) as u8).collect();
    f.write_file(&mut img, "/LIMINE.CFG", cfg).unwrap();
    f.write_file(&mut img, "/EFI/BOOT/BOOTX64.EFI", &efi).unwrap();
    f.write_file(&mut img, "/KERNEL", b"sexos-kernel-bytes").unwrap();
    img.0
}

struct FourOsLayout {
    esp: (u64, u64),
    msr: (u64, u64),
    windows: (u64, u64),
    void_os: (u64, u64),
    garuda: (u64, u64),
    tiny: (u64, u64),
}

/// Builds a simulated multi-boot NVMe GPT disk:
/// #1 ESP (40 MiB) + #2 MSR (16 MiB) + #3 Windows (64 MiB) + #4 Void (64 MiB)
/// + #5 Garuda (1700 MiB) + #6 Tiny Linux (64 MiB).
fn four_os_disk() -> (MemDev<Vec<u8>>, FourOsLayout) {
    let total_mib = 2048usize; // 2.0 GiB total
    let mut d = MemDev(vec![0u8; total_mib << 20]);
    let total = d.sectors();
    let mut g = Gpt::new_empty(total, Guid::random([0x11; 16])).unwrap();

    let mut cur = 2048u64; // 1 MiB
    let mut alloc_part = |mib: u64| -> (u64, u64) {
        let first = cur;
        let sectors = mib * 2048;
        cur += sectors;
        (first, sectors)
    };

    let esp = alloc_part(40);
    let msr = alloc_part(16);
    let windows = alloc_part(64);
    let void_os = alloc_part(64);
    let garuda = alloc_part(1700);
    let tiny = alloc_part(64);

    g.add(TYPE_ESP, Guid::random([0x21; 16]), esp.0, esp.1, "EFI system partition").unwrap();
    g.add(TYPE_MSR, Guid::random([0x22; 16]), msr.0, msr.1, "Microsoft reserved").unwrap();
    g.add(TYPE_BASIC_DATA, Guid::random([0x23; 16]), windows.0, windows.1, "Windows").unwrap();
    g.add(TYPE_LINUX_FS, Guid::random([0x24; 16]), void_os.0, void_os.1, "Void Linux").unwrap();
    g.add(TYPE_LINUX_FS, Guid::random([0x25; 16]), garuda.0, garuda.1, "Garuda Linux").unwrap();
    g.add(TYPE_LINUX_FS, Guid::random([0x26; 16]), tiny.0, tiny.1, "Tiny Boot").unwrap();
    g.write(&mut d).unwrap();

    // Format ESP with Windows + Void loaders (8.3 FAT names).
    {
        let mut w = Window::new(&mut d, esp.0, esp.1).unwrap();
        fat::format_fat32(&mut w, b"ESP        ").unwrap();
        let f = Fat::open(&mut w).unwrap();
        f.mkdir_p(&mut w, "/EFI/WIN").unwrap();
        f.write_file(&mut w, "/EFI/WIN/BOOTMGFW.EFI", b"windows-bootmgfw").unwrap();
        f.mkdir_p(&mut w, "/EFI/VOID").unwrap();
        f.write_file(&mut w, "/EFI/VOID/GRUBX64.EFI", b"void-grub").unwrap();
    }

    // Fill MSR, Windows, Void, Garuda, and Tiny with distinct recognizable patterns.
    let fill_part = |buf: &mut [u8], (first, sectors): (u64, u64), tag: u8| {
        let start = first as usize * SECTOR;
        let len = sectors as usize * SECTOR;
        for (i, b) in buf[start..start + len].iter_mut().enumerate() {
            *b = ((i as u8).wrapping_mul(31)) ^ tag;
        }
    };
    fill_part(&mut d.0, msr, 0xA1);
    fill_part(&mut d.0, windows, 0xB2);
    fill_part(&mut d.0, void_os, 0xC3);
    fill_part(&mut d.0, garuda, 0xD4);
    fill_part(&mut d.0, tiny, 0xE5);

    (d, FourOsLayout { esp, msr, windows, void_os, garuda, tiny })
}

#[test]
fn replace_partition_refuses_esp_msr_tiny_and_replaces_only_garuda() {
    let (mut d, lay) = four_os_disk();
    let before = d.0.clone();
    let before_gpt = Gpt::read(&mut d).unwrap();

    // 1. list_partitions accurately classifies all 6 partitions.
    let (total_sectors, parts, _free) = list_partitions(&mut d).unwrap();
    assert_eq!(total_sectors, d.sectors());
    assert_eq!(parts.len(), 6);
    assert_eq!(parts[0].kind, PartKind::Esp);
    assert!(!parts[0].replaceable);
    assert_eq!(parts[1].kind, PartKind::Msr);
    assert!(!parts[1].replaceable);
    assert_eq!(parts[2].kind, PartKind::Windows);
    assert!(!parts[2].replaceable); // 64 MiB < 1.5 GiB
    assert_eq!(parts[3].kind, PartKind::Linux);
    assert!(!parts[3].replaceable); // 64 MiB < 1.5 GiB
    assert_eq!(parts[4].kind, PartKind::Linux);
    assert_eq!(parts[4].name, "Garuda Linux");
    assert!(parts[4].replaceable);
    assert_eq!(parts[5].kind, PartKind::Linux);
    assert!(!parts[5].replaceable);

    // 2. Protected & invalid targets are refused with zero disk writes.
    assert_eq!(plan(&mut d, Mode::ReplacePartition(0), &seeds(10)).unwrap_err(), Error::Invalid);
    assert_eq!(plan(&mut d, Mode::ReplacePartition(1), &seeds(11)).unwrap_err(), Error::Invalid);
    assert_eq!(plan(&mut d, Mode::ReplacePartition(5), &seeds(12)).unwrap_err(), Error::NoSpace);
    assert_eq!(plan(&mut d, Mode::ReplacePartition(99), &seeds(13)).unwrap_err(), Error::NotFound);
    assert_eq!(d.0, before, "refused plans must not write a single byte");

    // 3. Plan replacing ONLY Partition #5 (index 4: Garuda Linux).
    let mut p = plan(&mut d, Mode::ReplacePartition(4), &seeds(14)).unwrap();
    assert!(!p.new_table && !p.new_esp);
    assert_eq!(p.esp, Extent { first: lay.esp.0, sectors: lay.esp.1 });
    let rep = p.replaced.as_ref().expect("replaced metadata present");
    assert_eq!(rep.index, 4);
    assert_eq!(rep.name, "Garuda Linux");
    assert_eq!(p.untouched.len(), 5);

    // Verify Slot A, Slot B, and Store lie strictly inside Garuda's LBA bounds and are 1 MiB aligned.
    let garuda_first = lay.garuda.0;
    let garuda_last = lay.garuda.0 + lay.garuda.1 - 1;
    assert_eq!(p.slot_a.first % ALIGN, 0);
    assert_eq!(p.slot_b.first % ALIGN, 0);
    assert_eq!(p.store.first % ALIGN, 0);
    assert!(p.slot_a.first >= garuda_first);
    assert_eq!(p.slot_b.first, p.slot_a.first + SLOT_SECTORS);
    assert_eq!(p.store.first, p.slot_b.first + SLOT_SECTORS);
    assert!(p.store.first + p.store.sectors - 1 <= garuda_last);

    // Verify describe() clearly states replaced partition and untouched partitions.
    let lines = describe(&p);
    assert!(lines.iter().any(|l| l.contains("REPLACES ONLY Partition #5 (Garuda Linux")), "{lines:?}");
    assert!(lines.iter().any(|l| l.contains("UNTOUCHED: #1 EFI system partition")), "{lines:?}");
    assert!(lines.iter().any(|l| l.contains("UNTOUCHED: #3 Windows")), "{lines:?}");
    assert!(lines.iter().any(|l| l.contains("UNTOUCHED: #4 Void Linux")), "{lines:?}");

    // 4. Execute atomic install.
    let img = pure_boot_image();
    let done = apply(&mut d, &mut p, &mut MemDev(img.clone()), &mut |_| {}).unwrap();
    assert_eq!(done.image_sectors as usize * SECTOR, img.len());

    // 5. Verify GPT entries for ESP, MSR, Windows, Void, and Tiny are byte-for-byte identical.
    let after_gpt = Gpt::read(&mut d).unwrap();
    after_gpt.check().unwrap();
    for keep_idx in [0usize, 1, 2, 3, 5] {
        assert_eq!(
            after_gpt.entries[keep_idx].raw, before_gpt.entries[keep_idx].raw,
            "GPT entry {keep_idx} was modified!"
        );
    }

    // 6. Verify every single on-disk data byte of MSR, Windows, Void, and Tiny is 100% untouched.
    let check_untouched = |name: &str, (first, sectors): (u64, u64)| {
        let start = first as usize * SECTOR;
        let end = start + sectors as usize * SECTOR;
        assert!(d.0[start..end] == before[start..end], "{name} partition data changed!");
    };
    check_untouched("MSR", lay.msr);
    check_untouched("Windows", lay.windows);
    check_untouched("Void Linux", lay.void_os);
    check_untouched("Tiny Boot", lay.tiny);

    // 7. Verify ESP kept Windows & Void bootloaders and gained SexOS Limine + menu.
    {
        let mut w = Window::new(&mut d, lay.esp.0, lay.esp.1).unwrap();
        let f = Fat::open(&mut w).unwrap();
        assert_eq!(f.read_file(&mut w, "/EFI/WIN/BOOTMGFW.EFI").unwrap(), b"windows-bootmgfw");
        assert_eq!(f.read_file(&mut w, "/EFI/VOID/GRUBX64.EFI").unwrap(), b"void-grub");
        let menu = f.read_file(&mut w, MENU_PATH).unwrap();
        assert!(menu.starts_with(MENU_MARK.as_bytes()));
        let menu_str = core::str::from_utf8(&menu).unwrap();
        assert!(menu_str.contains(":WIN"), "{menu_str}");
        assert!(menu_str.contains(":VOID"), "{menu_str}");
        assert!(f.find(&mut w, LOADER_PATH).is_ok());
    }

    // 8. Verify Slot A holds the boot image and probe::classify finds SexOS Store.
    let slot_a_off = p.slot_a.first as usize * SECTOR;
    assert!(d.0[slot_a_off..slot_a_off + img.len()] == img[..]);
    assert_eq!(
        probe::classify(&mut d).unwrap(),
        Layout::Sexos { first: p.store.first, sectors: p.store.sectors }
    );
}

#[test]
fn superblock_probe_detects_filesystems_labels_and_uuids() {
    // 16 MiB virtual GPT disk with 8 partitions covering ext4, ext3, ext2, btrfs, NTFS, FAT32, swap, and empty.
    let mut d = MemDev(vec![0u8; 16 << 20]);
    let total = d.sectors();
    let mut g = Gpt::new_empty(total, Guid::random([0xA1; 16])).unwrap();

    let mut cur = 2048u64; // 1 MiB
    let mut alloc_part = |mib: u64| -> (u64, u64) {
        let first = cur;
        let sectors = mib * 2048;
        cur += sectors;
        (first, sectors)
    };

    let p_ext4 = alloc_part(1);
    let p_btrfs = alloc_part(1);
    let p_ntfs = alloc_part(1);
    let p_fat32 = alloc_part(1);
    let p_swap = alloc_part(1);
    let p_empty = alloc_part(1);
    let p_ext3 = alloc_part(1);
    let p_ext2 = alloc_part(1);
    let p_exfat = alloc_part(1);

    g.add(TYPE_LINUX_FS, Guid::random([0xB1; 16]), p_ext4.0, p_ext4.1, "").unwrap();
    g.add(TYPE_LINUX_FS, Guid::random([0xB2; 16]), p_btrfs.0, p_btrfs.1, "").unwrap();
    g.add(TYPE_BASIC_DATA, Guid::random([0xB3; 16]), p_ntfs.0, p_ntfs.1, "Windows").unwrap();
    g.add(TYPE_ESP, Guid::random([0xB4; 16]), p_fat32.0, p_fat32.1, "ESP").unwrap();
    g.add(TYPE_LINUX_SWAP, Guid::random([0xB5; 16]), p_swap.0, p_swap.1, "").unwrap();
    g.add(TYPE_LINUX_FS, Guid::random([0xB6; 16]), p_empty.0, p_empty.1, "").unwrap();
    g.add(TYPE_LINUX_FS, Guid::random([0xB7; 16]), p_ext3.0, p_ext3.1, "").unwrap();
    g.add(TYPE_LINUX_FS, Guid::random([0xB8; 16]), p_ext2.0, p_ext2.1, "").unwrap();
    g.add(TYPE_BASIC_DATA, Guid::random([0xB9; 16]), p_exfat.0, p_exfat.1, "Ventoy").unwrap();
    g.write(&mut d).unwrap();

    // 1. ext4 at offset 1024: magic 0xEF53 (+56), compat (+92), incompat (+96 = EXTENTS 0x40), UUID (+104), label (+120).
    let ext4_off = p_ext4.0 as usize * SECTOR + 1024;
    d.0[ext4_off + 56..ext4_off + 58].copy_from_slice(&0xEF53u16.to_le_bytes());
    d.0[ext4_off + 92..ext4_off + 96].copy_from_slice(&0x0004u32.to_le_bytes());
    d.0[ext4_off + 96..ext4_off + 100].copy_from_slice(&0x0040u32.to_le_bytes());
    let ext4_uuid: [u8; 16] = [0xcd, 0x31, 0x84, 0x37, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
    d.0[ext4_off + 104..ext4_off + 120].copy_from_slice(&ext4_uuid);
    d.0[ext4_off + 120..ext4_off + 129].copy_from_slice(b"VoidLinux");

    // 2. btrfs at offset 65536: magic "_BHRfS_M" (+64), UUID (+0x20), label (+0x12B).
    let btrfs_off = p_btrfs.0 as usize * SECTOR + 65536;
    d.0[btrfs_off + 64..btrfs_off + 72].copy_from_slice(b"_BHRfS_M");
    let btrfs_uuid: [u8; 16] = [0x1a, 0x2b, 0x3c, 0x4d, 0xaa, 0xbb, 0xcc, 0xdd, 1, 2, 3, 4, 5, 6, 7, 8];
    d.0[btrfs_off + 0x20..btrfs_off + 0x30].copy_from_slice(&btrfs_uuid);
    d.0[btrfs_off + 0x12B..btrfs_off + 0x12B + 6].copy_from_slice(b"Garuda");

    // 3. NTFS at offset 0: "NTFS    " (+3).
    let ntfs_off = p_ntfs.0 as usize * SECTOR;
    d.0[ntfs_off + 3..ntfs_off + 11].copy_from_slice(b"NTFS    ");

    // 4. FAT32 at offset 0: "FAT32   " (+82), label (+71, 11 bytes).
    let fat32_off = p_fat32.0 as usize * SECTOR;
    d.0[fat32_off + 71..fat32_off + 82].copy_from_slice(b"SYSTEM_ESP ");
    d.0[fat32_off + 82..fat32_off + 90].copy_from_slice(b"FAT32   ");

    // 5. Linux swap at offset 4086: "SWAPSPACE2", UUID (+1036), label (+1052).
    let swap_off = p_swap.0 as usize * SECTOR;
    d.0[swap_off + 4086..swap_off + 4096].copy_from_slice(b"SWAPSPACE2");
    let swap_uuid: [u8; 16] = [0xde, 0xad, 0xbe, 0xef, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
    d.0[swap_off + 1036..swap_off + 1052].copy_from_slice(&swap_uuid);
    d.0[swap_off + 1052..swap_off + 1059].copy_from_slice(b"SWAP_X7");

    // 6. Empty partition: untouched zeroes.

    // 7. ext3 (HAS_JOURNAL = 0x04, no ext4 incompat).
    let ext3_off = p_ext3.0 as usize * SECTOR + 1024;
    d.0[ext3_off + 56..ext3_off + 58].copy_from_slice(&0xEF53u16.to_le_bytes());
    d.0[ext3_off + 92..ext3_off + 96].copy_from_slice(&0x0004u32.to_le_bytes());
    d.0[ext3_off + 120..ext3_off + 124].copy_from_slice(b"Old3");

    // 8. ext2 (no journal, no ext4 incompat).
    let ext2_off = p_ext2.0 as usize * SECTOR + 1024;
    d.0[ext2_off + 56..ext2_off + 58].copy_from_slice(&0xEF53u16.to_le_bytes());

    // 9. exFAT at offset 0: "EXFAT   " (+3).
    let exfat_off = p_exfat.0 as usize * SECTOR;
    d.0[exfat_off + 3..exfat_off + 11].copy_from_slice(b"EXFAT   ");

    let before = d.0.clone();
    let (_, parts, _) = list_partitions(&mut d).unwrap();
    // Superblock probe must be strictly read-only.
    assert!(d.0 == before, "list_partitions modified disk bytes!");
    assert_eq!(parts.len(), 9);

    assert_eq!(parts[0].fs_type, Some("ext4"));
    assert_eq!(parts[0].fs_label, "VoidLinux");
    assert_eq!(parts[0].fs_uuid, Some(ext4_uuid));
    assert_eq!(parts[0].short_uuid().as_deref(), Some("cd318437"));

    assert_eq!(parts[1].fs_type, Some("btrfs"));
    assert_eq!(parts[1].fs_label, "Garuda");
    assert_eq!(parts[1].fs_uuid, Some(btrfs_uuid));
    assert_eq!(parts[1].short_uuid().as_deref(), Some("1a2b3c4d"));

    assert_eq!(parts[2].fs_type, Some("ntfs"));
    assert_eq!(parts[2].fs_label, "");
    assert_eq!(parts[2].short_uuid(), None);

    assert_eq!(parts[3].fs_type, Some("fat32"));
    assert_eq!(parts[3].fs_label, "SYSTEM_ESP");

    assert_eq!(parts[4].fs_type, Some("swap"));
    assert_eq!(parts[4].fs_label, "SWAP_X7");
    assert_eq!(parts[4].short_uuid().as_deref(), Some("deadbeef"));

    assert_eq!(parts[5].fs_type, Some("empty"));
    assert_eq!(parts[5].fs_label, "");
    assert_eq!(parts[5].short_uuid(), None);

    assert_eq!(parts[6].fs_type, Some("ext3"));
    assert_eq!(parts[6].fs_label, "Old3");

    assert_eq!(parts[7].fs_type, Some("ext2"));
    assert_eq!(parts[7].fs_label, "");

    assert_eq!(parts[8].fs_type, Some("exfat"));
}

fn write_fake_sexfs_store(buf: &mut [u8], store_first: u64, version: u32, generation: u64) -> Vec<u8> {
    let sb_off = (store_first + STORE_BASE_LBA) as usize * SECTOR;
    let mut sb = [0u8; 64];
    sb[0..8].copy_from_slice(&SEXFS_MAGIC_SB.to_le_bytes());
    sb[8..16].copy_from_slice(&(version as u64).to_le_bytes());
    sb[16..24].copy_from_slice(&generation.to_le_bytes());
    sb[24..32].copy_from_slice(&2u64.to_le_bytes());
    sb[32..40].copy_from_slice(&10u64.to_le_bytes());
    sb[40..48].copy_from_slice(&65536u64.to_le_bytes());
    let sum = sexfs_checksum(&sb[..56]);
    sb[56..64].copy_from_slice(&sum.to_le_bytes());
    buf[sb_off..sb_off + 64].copy_from_slice(&sb);
    // User payload bytes inside /store after the superblocks.
    let user_off = sb_off + 64 * SECTOR;
    for i in 0..4096usize {
        buf[user_off + i] = ((i * 37) ^ 0xA5) as u8;
    }
    buf[store_first as usize * SECTOR..(store_first as usize + 4096 + STORE_BASE_LBA as usize) * SECTOR].to_vec()
}

fn installed_test_disk() -> (MemDev<Vec<u8>>, Plan, Vec<u8>, Vec<u8>) {
    let mut d = MemDev(vec![0u8; 2 << 30]);
    let mut p = plan(&mut d, Mode::WholeDisk, &seeds(77)).unwrap();
    let img = pure_boot_image();
    apply(&mut d, &mut p, &mut MemDev(img.clone()), &mut |_| {}).unwrap();
    let store_snap = write_fake_sexfs_store(&mut d.0, p.store.first, 2, 42);
    (d, p, img, store_snap)
}

#[test]
fn repair_detects_and_fixes_broken_esp_and_corrupt_limine_cfg_preserving_store() {
    let (mut d, p, _img, store_snap) = installed_test_disk();
    let store_range = p.store.first as usize * SECTOR..p.store.first as usize * SECTOR + store_snap.len();

    // Healthy disk needs no repair.
    let healthy = repair_plan(&mut d).unwrap();
    assert!(!healthy.needs_repair(), "{healthy:?}");
    assert_eq!(healthy.store_health, StoreHealth::Healthy { version: 2, generation: 42 });

    // 1. Corrupt LIMINE.CFG (bad # sexos-state + truncated) and delete /EFI/SEXOS/BOOTX64.EFI.
    {
        let mut esp = Window::new(&mut d, p.esp.first, p.esp.sectors).unwrap();
        let f = Fat::open(&mut esp).unwrap();
        f.write_file(&mut esp, MENU_PATH, b"# broken menu\nGARBAGE\n").unwrap();
        f.write_file(&mut esp, LOADER_PATH, &[0u8; 512]).unwrap();
    }
    let mut plan1 = repair_plan(&mut d).unwrap();
    assert!(plan1.needs_repair());
    assert!(!plan1.esp_health.fat_corrupt);
    assert!(!plan1.esp_health.menu_ok);
    assert!(!plan1.esp_health.loader_ok);
    assert!(!plan1.repair_slot_a && !plan1.repair_slot_b);

    let done1 = repair_apply(&mut d, &mut plan1, None::<&mut MemDev<Vec<u8>>>, &mut |_| {}).unwrap();
    assert!(done1.repaired_esp);
    assert!(!done1.repaired_gpt && !done1.repaired_slot_a && !done1.repaired_slot_b);
    assert!(d.0[store_range.clone()] == store_snap[..], "/store modified during ESP/menu repair!");
    assert!(!repair_plan(&mut d).unwrap().needs_repair());

    // 2. Wipe the entire ESP FAT32 boot sector (corrupt ESP filesystem) and repair from Slot A.
    let esp_off = p.esp.first as usize * SECTOR;
    d.0[esp_off..esp_off + 2048].fill(0xDE);
    let mut plan2 = repair_plan(&mut d).unwrap();
    assert!(plan2.esp_health.fat_corrupt);
    assert!(plan2.needs_repair());
    let done2 = repair_apply(&mut d, &mut plan2, None::<&mut MemDev<Vec<u8>>>, &mut |_| {}).unwrap();
    assert!(done2.repaired_esp);
    assert!(d.0[store_range] == store_snap[..], "/store modified during ESP reformat repair!");
    let post = repair_plan(&mut d).unwrap();
    assert!(!post.needs_repair());
    assert_eq!(post.store_health, StoreHealth::Healthy { version: 2, generation: 42 });
}

#[test]
fn repair_restores_broken_slot_a_from_healthy_slot_b_and_fixes_gpt_backup() {
    let (mut d, p, img, store_snap) = installed_test_disk();
    let store_range = p.store.first as usize * SECTOR..p.store.first as usize * SECTOR + store_snap.len();

    // Populate Slot B with a valid image (as after an OTA update) and point menu to Slot A with prev=2.
    {
        let mut slot_b_win = Window::new(&mut d, p.slot_b.first, p.slot_b.sectors).unwrap();
        let mut src = MemDev(img.clone());
        let mut buf = vec![0u8; 64 * SECTOR];
        let mut done = 0u64;
        while done < src.sectors() {
            let n = (src.sectors() - done).min(64) as usize;
            src.read(done, &mut buf[..n * SECTOR]).unwrap();
            slot_b_win.write(done, &buf[..n * SECTOR]).unwrap();
            done += n as u64;
        }
    }
    // Now corrupt Slot A's boot sector + kernel, and corrupt GPT backup header.
    let slot_a_off = p.slot_a.first as usize * SECTOR;
    d.0[slot_a_off..slot_a_off + 4096].fill(0x33);
    let last_lba_off = (d.sectors() as usize - 1) * SECTOR;
    d.0[last_lba_off + 24] ^= 0xFF;

    let mut rp = repair_plan(&mut d).unwrap();
    assert_eq!(rp.gpt_health, GptHealth::BackupCorrupt);
    assert!(matches!(rp.slot_a_health, SlotHealth::Corrupt(_)));
    assert_eq!(rp.slot_b_health, SlotHealth::Healthy);
    assert!(rp.repair_slot_a);
    assert!(!rp.repair_slot_b);

    let done = repair_apply(&mut d, &mut rp, None::<&mut MemDev<Vec<u8>>>, &mut |_| {}).unwrap();
    assert!(done.repaired_gpt);
    assert!(done.repaired_slot_a);
    assert!(!done.repaired_slot_b);

    // Slot A now matches the healthy Slot B image; GPT backup matches primary; /store untouched!
    assert_eq!(probe_slot(&mut d, p.slot_a).unwrap(), SlotHealth::Healthy);
    assert!(d.0[slot_a_off..slot_a_off + img.len()] == img[..]);
    assert!(d.0[store_range] == store_snap[..], "/store modified during Slot A + GPT repair!");
    let post = repair_plan(&mut d).unwrap();
    assert_eq!(post.gpt_health, GptHealth::Ok);
    assert!(!post.needs_repair());
}

#[test]
fn repair_restores_broken_slot_a_from_live_image_when_slot_b_empty() {
    let (mut d, p, img, store_snap) = installed_test_disk();
    let store_range = p.store.first as usize * SECTOR..p.store.first as usize * SECTOR + store_snap.len();

    // Corrupt Slot A + corrupt primary GPT + corrupt LIMINE.CFG.
    let slot_a_off = p.slot_a.first as usize * SECTOR;
    d.0[slot_a_off..slot_a_off + 4096].fill(0xAA);
    d.0[512 + 24] ^= 0xFF;
    {
        let mut esp = Window::new(&mut d, p.esp.first, p.esp.sectors).unwrap();
        let f = Fat::open(&mut esp).unwrap();
        f.write_file(&mut esp, MENU_PATH, b"bad").unwrap();
    }

    let mut rp = repair_plan(&mut d).unwrap();
    assert_eq!(rp.gpt_health, GptHealth::PrimaryCorrupt);
    assert!(rp.repair_slot_a);
    assert!(!rp.repair_slot_b);

    // Without live image or healthy sibling, repair_apply refuses cleanly without touching /store.
    assert_eq!(repair_apply(&mut d, &mut rp, None::<&mut MemDev<Vec<u8>>>, &mut |_| {}).unwrap_err(), Error::NotFound);
    assert!(d.0[store_range.clone()] == store_snap[..]);

    // With live image, repair_apply restores Slot A, ESP menu, and primary GPT while leaving /store untouched.
    let mut live_img = MemDev(img.clone());
    let done = repair_apply(&mut d, &mut rp, Some(&mut live_img), &mut |_| {}).unwrap();
    assert!(done.repaired_gpt && done.repaired_esp && done.repaired_slot_a);
    assert!(d.0[store_range] == store_snap[..], "/store modified during live-image repair!");
    assert!(!repair_plan(&mut d).unwrap().needs_repair());
}

#[test]
fn repair_from_backup_gpt_preserves_entire_store_extent_byte_for_byte() {
    let mut d = MemDev(vec![0u8; 2 << 30]);
    let mut p = plan(&mut d, Mode::WholeDisk, &seeds(88)).unwrap();
    let img = pure_boot_image();
    apply(&mut d, &mut p, &mut MemDev(img.clone()), &mut |_| {}).unwrap();

    // Fill the ENTIRE /store extent with a valid sexfs superblock + non-zero payload pattern.
    let store_start = p.store.first as usize * SECTOR;
    let store_len = p.store.sectors as usize * SECTOR;
    for (i, b) in d.0[store_start..store_start + store_len].iter_mut().enumerate() {
        *b = ((i.wrapping_mul(131)) ^ (i >> 9) ^ 0x5C) as u8;
    }
    let _ = write_fake_sexfs_store(&mut d.0, p.store.first, 2, 99);
    let full_store_before = d.0[store_start..store_start + store_len].to_vec();

    // Destroy primary GPT header AND primary GPT entry array (LBA 1..34), plus corrupt ESP LIMINE.CFG.
    d.0[SECTOR..34 * SECTOR].fill(0xAA);
    {
        let mut esp = Window::new(&mut d, p.esp.first, p.esp.sectors).unwrap();
        let f = Fat::open(&mut esp).unwrap();
        f.write_file(&mut esp, MENU_PATH, b"corrupt").unwrap();
    }

    let mut rp = repair_plan(&mut d).unwrap();
    assert_eq!(rp.gpt_health, GptHealth::PrimaryCorrupt);
    assert!(rp.esp_health.needs_repair());
    assert_eq!(rp.store_health, StoreHealth::Healthy { version: 2, generation: 99 });

    let done = repair_apply(&mut d, &mut rp, None::<&mut MemDev<Vec<u8>>>, &mut |_| {}).unwrap();
    assert!(done.repaired_gpt && done.repaired_esp);

    // Primary and backup GPT both valid again, and EVERY BYTE of /store extent is untouched.
    let after_gpt = Gpt::read(&mut d).unwrap();
    assert!(!after_gpt.from_backup);
    assert!(after_gpt.verify_backup(&mut d).unwrap());
    assert!(
        d.0[store_start..store_start + store_len] == full_store_before[..],
        "entire /store extent must be preserved byte-for-byte!"
    );
}

#[test]
fn repair_refuses_to_overwrite_currently_booted_active_slot() {
    let (mut d, p, img, store_snap) = installed_test_disk();
    let store_range = p.store.first as usize * SECTOR..p.store.first as usize * SECTOR + store_snap.len();

    // Corrupt Slot A while pretending the running kernel booted from Slot A.
    let slot_a_off = p.slot_a.first as usize * SECTOR;
    d.0[slot_a_off..slot_a_off + 4096].fill(0x22);
    let mut rp = repair_plan_for(&mut d, Some(crate::update::Slot::A)).unwrap();
    assert!(rp.repair_slot_a);
    assert_eq!(rp.would_overwrite_booted_slot(), Some(crate::update::Slot::A));

    let before_refuse = d.0.clone();
    let mut live_img = MemDev(img);
    assert_eq!(repair_apply(&mut d, &mut rp, Some(&mut live_img), &mut |_| {}).unwrap_err(), Error::Invalid);
    assert!(d.0 == before_refuse, "refused active-slot repair must not modify disk");
    assert!(d.0[store_range] == store_snap[..]);
}

#[test]
fn hardened_install_guards_overflows_io_errors_and_menu_injection() {
    struct ZeroDev(u64);
    impl BlockDev for ZeroDev {
        fn sectors(&self) -> u64 { self.0 }
        fn read(&mut self, lba: u64, buf: &mut [u8]) -> Result<(), Error> {
            if buf.len() % SECTOR != 0 { return Err(Error::Invalid); }
            let n = (buf.len() / SECTOR) as u64;
            if lba.checked_add(n).is_none_or(|e| e > self.0) { return Err(Error::Invalid); }
            buf.fill(0);
            Ok(())
        }
        fn write(&mut self, _: u64, _: &[u8]) -> Result<(), Error> { Err(Error::Io) }
    }

    // 1. FreeSpace(Some(u64::MAX)) and near-u64::MAX must return Invalid/NoSpace without panic.
    let mut blank = ZeroDev(4 * 1024 * 2048); // 4 GiB virtual blank disk
    assert_eq!(plan(&mut blank, Mode::FreeSpace(Some(u64::MAX)), &seeds(11)).unwrap_err(), Error::Invalid);
    assert_eq!(
        plan(&mut blank, Mode::FreeSpace(Some(u64::MAX - ALIGN + 1)), &seeds(11)).unwrap_err(),
        Error::NoSpace
    );

    // 2. aligned_inside near u64::MAX returns None without panic.
    assert_eq!(aligned_inside(u64::MAX, u64::MAX), None);
    assert_eq!(aligned_inside(u64::MAX - 5, u64::MAX), None);

    // 3. probe_store_sexfs must not truncate upper 32 bits of a future 64-bit version into v2.
    let store_sectors = STORE_BASE_LBA + 32;
    let mut store_dev = MemDev(vec![0u8; store_sectors as usize * SECTOR]);
    let sb_off = STORE_BASE_LBA as usize * SECTOR;
    let mut sb = [0u8; SECTOR];
    sb[0..8].copy_from_slice(&SEXFS_MAGIC_SB.to_le_bytes());
    let future_ver = (1u64 << 32) | (SEXFS_VERSION as u64);
    sb[8..16].copy_from_slice(&future_ver.to_le_bytes());
    sb[16..24].copy_from_slice(&7u64.to_le_bytes());
    let sum = sexfs_checksum(&sb[..56]);
    sb[56..64].copy_from_slice(&sum.to_le_bytes());
    store_dev.0[sb_off..sb_off + SECTOR].copy_from_slice(&sb);
    assert_eq!(
        probe_store_sexfs(&mut store_dev, Extent { first: 0, sectors: store_sectors }).unwrap(),
        StoreHealth::TooNew { version: u32::MAX }
    );

    // 4. Menu generation drops hostile loader paths with newlines/control chars and strips `:`/` ` prefix.
    let img_cfg = "TIMEOUT=3\n:SexOS\n    PROTOCOL=limine\n    KERNEL_PATH=boot:///kernel\n";
    let slot = Guid::random([9; 16]);
    let rendered = menu(
        img_cfg,
        slot,
        &[
            Other { name: String::from("Evil"), loader: String::from("/EFI/A.EFI\n:Injected\n    PROTOCOL=limine") },
            Other { name: String::from("::Windows"), loader: String::from("/EFI/Microsoft/Boot/bootmgfw.efi") },
            Other { name: String::from(": :WindowsSpaced"), loader: String::from("/EFI/Microsoft/Boot/alt.efi") },
            Other { name: String::from(": :"), loader: String::from("/EFI/BOOT/FALLBACK.EFI") },
        ],
    )
    .unwrap();
    let text = core::str::from_utf8(&rendered).unwrap();
    assert!(!text.contains(":Injected"), "injected entry leaked into menu:\n{text}");
    assert!(!text.contains("\n::"), "submenu header must never be injected:\n{text}");
    assert!(text.contains("\n:Windows\n"), "leading colons should be stripped:\n{text}");
    assert!(text.contains("\n:WindowsSpaced\n"), "alternating colon/space prefix must be stripped:\n{text}");
    assert!(text.contains("\n:Other\n"), "colon/space-only name must fall back to Other:\n{text}");

    // 5. compose rejects a submenu-only config (no top-level `:` entry).
    let submenu_only = "TIMEOUT=3\n::Submenu\n    PROTOCOL=limine\n";
    assert_eq!(
        compose(submenu_only, slot, &[], &crate::update::State::fresh()).unwrap_err(),
        Error::Corrupt
    );

    // 6. Error::Io during ESP fallback/directory probing must propagate, never silently set fallback_free.
    struct SparseDisk {
        total: u64,
        head: Vec<u8>,
        tail: Vec<u8>,
        fail_lba: Option<u64>,
    }
    impl BlockDev for SparseDisk {
        fn sectors(&self) -> u64 { self.total }
        fn read(&mut self, lba: u64, buf: &mut [u8]) -> Result<(), Error> {
            if buf.len() % SECTOR != 0 { return Err(Error::Invalid); }
            let n = (buf.len() / SECTOR) as u64;
            if lba.checked_add(n).is_none_or(|e| e > self.total) { return Err(Error::Invalid); }
            if let Some(f) = self.fail_lba {
                if lba <= f && f < lba + n { return Err(Error::Io); }
            }
            let head_secs = (self.head.len() / SECTOR) as u64;
            let tail_secs = (self.tail.len() / SECTOR) as u64;
            let tail_start = self.total - tail_secs;
            if lba + n <= head_secs {
                let s = lba as usize * SECTOR;
                buf.copy_from_slice(&self.head[s..s + buf.len()]);
            } else if lba >= tail_start {
                let s = (lba - tail_start) as usize * SECTOR;
                buf.copy_from_slice(&self.tail[s..s + buf.len()]);
            } else {
                buf.fill(0);
            }
            Ok(())
        }
        fn write(&mut self, lba: u64, buf: &[u8]) -> Result<(), Error> {
            if buf.len() % SECTOR != 0 { return Err(Error::Invalid); }
            let n = (buf.len() / SECTOR) as u64;
            if lba.checked_add(n).is_none_or(|e| e > self.total) { return Err(Error::Invalid); }
            let head_secs = (self.head.len() / SECTOR) as u64;
            let tail_secs = (self.tail.len() / SECTOR) as u64;
            let tail_start = self.total - tail_secs;
            if lba + n <= head_secs {
                let s = lba as usize * SECTOR;
                self.head[s..s + buf.len()].copy_from_slice(buf);
                Ok(())
            } else if lba >= tail_start {
                let s = (lba - tail_start) as usize * SECTOR;
                self.tail[s..s + buf.len()].copy_from_slice(buf);
                Ok(())
            } else {
                Err(Error::Io)
            }
        }
    }

    let esp_first = 2048u64;
    let esp_sectors = 40 * 2048u64; // 40 MiB FAT32 ESP
    let mut disk = SparseDisk {
        total: 4 * 1024 * 2048,
        head: vec![0u8; (esp_first + esp_sectors) as usize * SECTOR],
        tail: vec![0u8; 64 * SECTOR],
        fail_lba: None,
    };
    let mut g = Gpt::new_empty(disk.sectors(), Guid::random([15; 16])).unwrap();
    g.add(TYPE_ESP, Guid::random([16; 16]), esp_first, esp_sectors, "EFI").unwrap();
    g.write(&mut disk).unwrap();
    let boot_dir_lba = {
        let mut esp = Window::new(&mut disk, esp_first, esp_sectors).unwrap();
        fat::format_fat32(&mut esp, b"EFI SYSTEM ").unwrap();
        let f = Fat::open(&mut esp).unwrap();
        f.mkdir_p(&mut esp, "/EFI/BOOT").unwrap();
        f.write_file(&mut esp, FALLBACK_PATH, b"existing loader").unwrap();
        let boot_dir = f.find(&mut esp, "/EFI/BOOT").unwrap();
        esp_first + f.first_data_sector as u64 + (boot_dir.first_cluster as u64 - 2) * f.sectors_per_cluster as u64
    };
    // Sanity: without I/O error, plan succeeds with fallback_free == false.
    let ok_plan = plan(&mut disk, Mode::FreeSpace(None), &seeds(12)).unwrap();
    assert!(!ok_plan.fallback_free);
    // Inject Error::Io when reading /EFI/BOOT: plan() must return Error::Io (not fallback_free = true!).
    disk.fail_lba = Some(boot_dir_lba);
    assert_eq!(plan(&mut disk, Mode::FreeSpace(None), &seeds(12)).unwrap_err(), Error::Io);
    // And find_others() must propagate Error::Io on /EFI directory read failure.
    let efi_dir_lba = {
        disk.fail_lba = None;
        let mut esp = Window::new(&mut disk, esp_first, esp_sectors).unwrap();
        let f = Fat::open(&mut esp).unwrap();
        let efi_dir = f.find(&mut esp, "/EFI").unwrap();
        esp_first + f.first_data_sector as u64 + (efi_dir.first_cluster as u64 - 2) * f.sectors_per_cluster as u64
    };
    disk.fail_lba = Some(efi_dir_lba);
    let mut esp = Window::new(&mut disk, esp_first, esp_sectors).unwrap();
    let f = Fat::open(&mut esp).unwrap();
    assert_eq!(find_others(&f, &mut esp).unwrap_err(), Error::Io);
}



