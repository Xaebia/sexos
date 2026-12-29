// SPDX-License-Identifier: GPL-3.0-only
//! Installing SexOS beside whatever is already on a disk.
//!
//! The plan adds three partitions in free space (system slots A and B, and the SexOS
//! store), puts Limine on the EFI System partition the other systems already boot from,
//! and gives Limine's menu an entry for each system it finds there. Nothing that exists is
//! moved, resized or rewritten: the other systems' partitions are never written, and on
//! the shared ESP only new files are added (Limine in `\EFI\SEXOS`, its menu in
//! `\EFI\BOOT\LIMINE.CFG`, and Limine as the fallback loader only when there is none).
//!
//! Order matters for a failure half way: the slot image, the ESP files and the cleared
//! store come first, the partition table last. Until that last write the disk's table is
//! the one it had, and everything written so far sits in free space or in new ESP files.
use crate::fat::{self, Fat};
use crate::gpt::{
    Extent, Gpt, Guid, TYPE_BASIC_DATA, TYPE_ESP, TYPE_LINUX_FS, TYPE_LINUX_HOME,
    TYPE_LINUX_ROOT_X64, TYPE_LINUX_SWAP, TYPE_MSR, TYPE_SEXOS_BOOT, TYPE_SEXOS_DATA,
    TYPE_WINDOWS_RE,
};
use crate::probe::{self, Foreign, Layout};
use crate::{BlockDev, Error, Window, SECTOR};
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

const MIB: u64 = 2048;
/// Partitions start on 1 MiB boundaries, as every current partitioning tool does.
pub const ALIGN: u64 = MIB;
/// A new ESP, when the disk has none (a blank disk).
pub const ESP_SECTORS: u64 = 260 * MIB;
/// Each system slot holds one boot image: Limine's FAT volume with the kernel and services.
pub const SLOT_SECTORS: u64 = 256 * MIB;
/// The least store worth installing: the program store, DiskFS and a working filesystem.
pub const MIN_STORE_SECTORS: u64 = 1024 * MIB;
/// Minimum usable sectors required to safely replace a single partition with SexOS A/B + Store (1.5 GiB).
pub const MIN_REPLACE_SECTORS: u64 = 2 * SLOT_SECTORS + MIN_STORE_SECTORS;
/// The menu Limine reads, at a fixed size so updates can rewrite it in place.
pub const MENU_PATH: &str = "/EFI/BOOT/LIMINE.CFG";
/// A menu path on the EFI system partition itself rather than in a system slot.
pub const ESP_PATH_PREFIX: &str = "boot:///EFI/";
/// Where SexOS keeps firmware on the ESP (8.3 names only).
pub const ESP_FIRMWARE_DIR: &str = "/EFI/SEXOS";
pub const MENU_BYTES: usize = 64 * 1024;
/// Previous fixed menu size (16 KiB), accepted when updating already-installed disks.
pub const LEGACY_MENU_BYTES: usize = 16 * 1024;
pub const LOADER_PATH: &str = "/EFI/SEXOS/BOOTX64.EFI";
pub const FALLBACK_PATH: &str = "/EFI/BOOT/BOOTX64.EFI";
/// The first line of every menu SexOS writes; a menu without it belongs to someone else.
pub const MENU_MARK: &str = "# SexOS boot menu";
/// The store's start that is cleared, so Files formats it instead of reading old bytes:
/// past the DiskFS area, the program store and the old boot slot, into the filesystem.
pub const STORE_CLEAR_SECTORS: u64 = 131072 + 2048;
/// Places Limine looks for its menu before `\EFI\BOOT`: if another system put one there,
/// it would win, so the installer refuses rather than show the wrong menu.
const EARLIER_MENUS: [&str; 4] = ["/limine.cfg", "/limine/limine.cfg", "/boot/limine.cfg", "/boot/limine/limine.cfg"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Use free space, `Some(n)` sectors of it for the store or all of the largest run.
    FreeSpace(Option<u64>),
    /// A blank or SexOS-only disk: a new table over all of it.
    WholeDisk,
    /// Safely replace a single non-ESP/non-MSR GPT partition (0-based GPT entry index)
    /// with SexOS Slot A + Slot B + Store carved strictly inside that partition's LBA bounds.
    ReplacePartition(usize),
}

/// High-level partition classification for CLI and Candy GUI display.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PartKind {
    Esp,
    Msr,
    Windows,
    Linux,
    SexOs,
    Other,
}

impl PartKind {
    pub fn from_type(t: Guid) -> Self {
        if t == TYPE_ESP {
            Self::Esp
        } else if t == TYPE_MSR {
            Self::Msr
        } else if t == TYPE_BASIC_DATA || t == TYPE_WINDOWS_RE {
            Self::Windows
        } else if t == TYPE_LINUX_FS || t == TYPE_LINUX_ROOT_X64 || t == TYPE_LINUX_HOME || t == TYPE_LINUX_SWAP {
            Self::Linux
        } else if t == TYPE_SEXOS_BOOT || t == TYPE_SEXOS_DATA {
            Self::SexOs
        } else {
            Self::Other
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Esp => "ESP",
            Self::Msr => "MSR",
            Self::Windows => "Windows",
            Self::Linux => "Linux",
            Self::SexOs => "SexOS",
            Self::Other => "Other",
        }
    }

    /// Never offered for replacing: the ESP and MSR, and SexOS's own system slots and store
    /// (on the disk SexOS runs from, the store holds /bin and /data).
    pub const fn is_protected(self) -> bool {
        matches!(self, Self::Esp | Self::Msr | Self::SexOs)
    }
}

/// One existing GPT partition, inspected for `install parts` and the Candy GUI.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PartInfo {
    /// 0-based index in the GPT entry array (`#N` for users is `index + 1`).
    pub index: usize,
    pub kind: PartKind,
    pub name: String,
    pub first_lba: u64,
    pub sectors: u64,
    pub replaceable: bool,
    pub protect_reason: Option<&'static str>,
    /// Detected filesystem type from a read-only superblock probe (e.g. `"ext4"`, `"btrfs"`, `"ntfs"`, `"fat32"`, `"swap"`, `"empty"`).
    pub fs_type: Option<&'static str>,
    /// Volume label extracted from the filesystem superblock, if any.
    pub fs_label: String,
    /// 16-byte filesystem UUID from the superblock, if available.
    pub fs_uuid: Option<[u8; 16]>,
}

impl PartInfo {
    /// First 4 bytes of the filesystem UUID as 8 lowercase hex characters (e.g. `"cd318437"`).
    pub fn short_uuid(&self) -> Option<String> {
        let u = self.fs_uuid?;
        if u.iter().all(|&b| b == 0) {
            return None;
        }
        Some(format!("{:02x}{:02x}{:02x}{:02x}", u[0], u[1], u[2], u[3]))
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct FsProbe {
    fs_type: Option<&'static str>,
    fs_label: String,
    fs_uuid: Option<[u8; 16]>,
}

/// Extracts a printable, NUL- and whitespace-trimmed ASCII label from superblock bytes.
fn superblock_label(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    let mut s = String::new();
    for &b in &bytes[..end] {
        if (0x20..=0x7E).contains(&b) {
            s.push(b as char);
        }
    }
    String::from(s.trim())
}

/// Safe, read-only superblock probe for a single GPT partition.
fn probe_fs<D: BlockDev + ?Sized>(dev: &mut D, first_lba: u64, sectors: u64) -> FsProbe {
    if sectors == 0 {
        return FsProbe::default();
    }
    // Read up to the first 4 KiB (8 sectors) covering boot sector, ext2/3/4 superblock, and swap header.
    let head_sectors = sectors.min(8) as usize;
    let head_len = head_sectors * SECTOR;
    let mut head = [0u8; 4096];
    if dev.read(first_lba, &mut head[..head_len]).is_err() {
        return FsProbe::default();
    }

    // Read 1 KiB at offset 64 KiB (LBA +128) for btrfs superblock (magic at +64, UUID at +0x20, label at +0x12B..+0x22B).
    let mut at64k = [0u8; 1024];
    let have_64k = sectors >= 130 && first_lba.checked_add(128).is_some_and(|lba| dev.read(lba, &mut at64k).is_ok());

    // 1. ext2 / ext3 / ext4 (superblock at offset 1024).
    if head_len >= 2048 {
        let sb = &head[1024..2048];
        let magic = u16::from_le_bytes([sb[56], sb[57]]);
        if magic == 0xEF53 {
            let compat = u32::from_le_bytes([sb[92], sb[93], sb[94], sb[95]]);
            let incompat = u32::from_le_bytes([sb[96], sb[97], sb[98], sb[99]]);
            let ro_compat = u32::from_le_bytes([sb[100], sb[101], sb[102], sb[103]]);
            // EXT4_FEATURE_INCOMPAT_EXTENTS (0x40) | 64BIT (0x80) | FLEX_BG (0x200) or RO_COMPAT_HUGE_FILE (0x08).
            let fs_type = if (incompat & (0x0040 | 0x0080 | 0x0200)) != 0 || (ro_compat & 0x0008) != 0 {
                "ext4"
            } else if (compat & 0x0004) != 0 {
                // EXT3_FEATURE_COMPAT_HAS_JOURNAL (0x04).
                "ext3"
            } else {
                "ext2"
            };
            let mut uuid = [0u8; 16];
            uuid.copy_from_slice(&sb[104..120]);
            let fs_label = superblock_label(&sb[120..136]);
            return FsProbe {
                fs_type: Some(fs_type),
                fs_label,
                fs_uuid: Some(uuid),
            };
        }
    }

    // 2. btrfs (superblock at offset 65536).
    if have_64k && &at64k[64..72] == b"_BHRfS_M" {
        let mut uuid = [0u8; 16];
        uuid.copy_from_slice(&at64k[0x20..0x30]);
        let fs_label = superblock_label(&at64k[0x12B..0x12B + 256]);
        return FsProbe {
            fs_type: Some("btrfs"),
            fs_label,
            fs_uuid: Some(uuid),
        };
    }

    // 3. Linux swap (signature at offset 4086, UUID at 1036, label at 1052).
    if head_len >= 4096 && &head[4086..4096] == b"SWAPSPACE2" {
        let mut uuid = [0u8; 16];
        uuid.copy_from_slice(&head[1036..1052]);
        let fs_label = superblock_label(&head[1052..1068]);
        return FsProbe {
            fs_type: Some("swap"),
            fs_label,
            fs_uuid: Some(uuid),
        };
    }

    // 4. NTFS (offset 0: "NTFS    " at +3).
    if head_len >= 512 && &head[3..11] == b"NTFS    " {
        return FsProbe {
            fs_type: Some("ntfs"),
            fs_label: String::new(),
            fs_uuid: None,
        };
    }

    // 5. exFAT (offset 0: "EXFAT   " at +3).
    if head_len >= 512 && &head[3..11] == b"EXFAT   " {
        return FsProbe {
            fs_type: Some("exfat"),
            fs_label: String::new(),
            fs_uuid: None,
        };
    }

    // 6. FAT32 (offset 0: "FAT32   " at +82, label at +71, 11 bytes).
    if head_len >= 512 && &head[82..90] == b"FAT32   " {
        let mut fs_label = superblock_label(&head[71..82]);
        if fs_label == "NO NAME" {
            fs_label.clear();
        }
        return FsProbe {
            fs_type: Some("fat32"),
            fs_label,
            fs_uuid: None,
        };
    }

    // 7. FAT16 / FAT12 (offset 0: "FAT16   "/"FAT12   " at +54, label at +43, 11 bytes).
    if head_len >= 512 && (&head[54..62] == b"FAT16   " || &head[54..62] == b"FAT12   ") {
        let fs_type = if &head[54..62] == b"FAT16   " { "fat16" } else { "fat12" };
        let mut fs_label = superblock_label(&head[43..54]);
        if fs_label == "NO NAME" {
            fs_label.clear();
        }
        return FsProbe {
            fs_type: Some(fs_type),
            fs_label,
            fs_uuid: None,
        };
    }

    // 8. Empty (first 4 KiB and offset 64 KiB all zero).
    if head[..head_len].iter().all(|&b| b == 0) && (!have_64k || at64k.iter().all(|&b| b == 0)) {
        return FsProbe {
            fs_type: Some("empty"),
            fs_label: String::new(),
            fs_uuid: None,
        };
    }

    FsProbe::default()
}

/// Returns the 1 MiB-aligned usable extent strictly inside `[first_lba, last_lba]`.
fn aligned_inside(first_lba: u64, last_lba: u64) -> Option<Extent> {
    let aligned_first = first_lba.checked_next_multiple_of(ALIGN)?;
    let end_excl = last_lba.checked_add(1)?;
    if end_excl <= aligned_first {
        return None;
    }
    let sectors = (end_excl - aligned_first) / ALIGN * ALIGN;
    if sectors == 0 {
        return None;
    }
    Some(Extent { first: aligned_first, sectors })
}

fn entry_name_string(e: &crate::gpt::Entry) -> String {
    let mut buf = [0u8; 36];
    let n = e.name_ascii(&mut buf);
    if n == 0 {
        String::from("(unnamed)")
    } else {
        String::from(core::str::from_utf8(&buf[..n]).unwrap_or("(unnamed)"))
    }
}

/// Reads a GPT disk and returns `(total_sectors, partitions, aligned_free_runs)`.
pub fn list_partitions<D: BlockDev + ?Sized>(dev: &mut D) -> Result<(u64, Vec<PartInfo>, Vec<Extent>), Error> {
    let layout = probe::classify(dev)?;
    match layout {
        Layout::Foreign(Foreign::Gpt) | Layout::Sexos { .. } => {}
        _ => return Err(Error::Unsupported),
    }
    let gpt = Gpt::read(dev)?;
    if gpt.from_backup {
        return Err(Error::Corrupt);
    }
    gpt.check()?;
    let mut parts = Vec::new();
    for (index, e) in gpt.used() {
        let kind = PartKind::from_type(e.type_guid());
        let sectors = e.sectors();
        let usable = aligned_inside(e.first(), e.last()).map_or(0, |ex| ex.sectors);
        let protect_reason = if kind == PartKind::Esp {
            Some("EFI System Partition")
        } else if kind == PartKind::Msr {
            Some("Microsoft Reserved")
        } else if kind == PartKind::SexOs {
            Some("SexOS system or store")
        } else if sectors < MIN_REPLACE_SECTORS || usable < MIN_REPLACE_SECTORS {
            Some("smaller than 1.5 GiB")
        } else {
            None
        };
        let fs = probe_fs(dev, e.first(), sectors);
        parts.push(PartInfo {
            index,
            kind,
            name: entry_name_string(e),
            first_lba: e.first(),
            sectors,
            replaceable: protect_reason.is_none(),
            protect_reason,
            fs_type: fs.fs_type,
            fs_label: fs.fs_label,
            fs_uuid: fs.fs_uuid,
        });
    }
    let free = gpt.free(ALIGN);
    Ok((dev.sectors(), parts, free))
}

/// Metadata about the single partition being replaced in [`Mode::ReplacePartition`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReplacedPart {
    pub index: usize,
    pub kind: PartKind,
    pub name: String,
    pub first_lba: u64,
    pub last_lba: u64,
    pub sectors: u64,
}

/// Metadata about an existing partition that will remain untouched.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UntouchedPart {
    pub index: usize,
    pub kind: PartKind,
    pub name: String,
    pub sectors: u64,
}

/// Another system Limine's menu will start.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Other { pub name: String, pub loader: String }

#[derive(Clone, Debug)]
pub struct Plan {
    pub gpt: Gpt,
    pub new_table: bool,
    pub esp: Extent,
    pub new_esp: bool,
    pub slot_a: Extent,
    pub slot_b: Extent,
    pub store: Extent,
    pub slot_a_guid: Guid,
    pub slot_b_guid: Guid,
    pub store_guid: Guid,
    pub others: Vec<Other>,
    /// The ESP has no fallback loader: Limine goes there too, so firmware finds it unasked.
    pub fallback_free: bool,
    /// Present when planning [`Mode::ReplacePartition`].
    pub replaced: Option<ReplacedPart>,
    /// Existing partitions preserved byte-for-byte on the disk.
    pub untouched: Vec<UntouchedPart>,
}

/// Entropy for the new disk and partition GUIDs.
pub struct Seeds(pub [[u8; 16]; 5]);

pub fn plan<D: BlockDev + ?Sized>(dev: &mut D, mode: Mode, seeds: &Seeds) -> Result<Plan, Error> {
    let layout = probe::classify(dev)?;
    let total = dev.sectors();
    let (mut gpt, new_table) = match (mode, layout) {
        (Mode::WholeDisk, Layout::Blank | Layout::LegacySexos) => (Gpt::new_empty(total, Guid::random(seeds.0[0]))?, true),
        (Mode::WholeDisk, _) => return Err(Error::Exists),
        (Mode::FreeSpace(_), Layout::Foreign(Foreign::Gpt)) => (Gpt::read(dev)?, false),
        (Mode::FreeSpace(_), Layout::Sexos { .. }) => return Err(Error::Exists),
        (Mode::FreeSpace(_), Layout::Blank | Layout::LegacySexos) => (Gpt::new_empty(total, Guid::random(seeds.0[0]))?, true),
        (Mode::FreeSpace(_), _) => return Err(Error::Unsupported),
        (Mode::ReplacePartition(_), Layout::Foreign(Foreign::Gpt)) => (Gpt::read(dev)?, false),
        // On a SexOS disk, naming one of SexOS's own partitions says so first (it is
        // protected, like the ESP); any other partition there is refused as Exists.
        (Mode::ReplacePartition(idx), Layout::Sexos { .. }) => {
            let gpt = Gpt::read(dev)?;
            let ours = gpt.entries.get(idx).filter(|e| e.is_used()).is_some_and(|e| PartKind::from_type(e.type_guid()).is_protected());
            return Err(if ours { Error::Invalid } else { Error::Exists });
        }
        (Mode::ReplacePartition(_), _) => return Err(Error::Unsupported),
    };
    // A table recovered from its backup would need repairing first; that is the other
    // system's tools' job, and refusing here is before any write.
    if gpt.from_backup { return Err(Error::Corrupt); }
    gpt.check()?;
    let existing_esp = if new_table { None } else { gpt.find_type(TYPE_ESP).next().map(|e| Extent { first: e.first(), sectors: e.sectors() }) };
    let (esp, new_esp, slot_a, slot_b, store, replaced, untouched) = match mode {
        Mode::ReplacePartition(idx) => {
            let Some(target) = gpt.entries.get(idx).filter(|e| e.is_used()) else {
                return Err(Error::NotFound);
            };
            let kind = PartKind::from_type(target.type_guid());
            if kind.is_protected() {
                return Err(Error::Invalid);
            }
            let target_first = target.first();
            let target_last = target.last();
            let target_sectors = target.sectors();
            if target_sectors < MIN_REPLACE_SECTORS {
                return Err(Error::NoSpace);
            }
            let inner = aligned_inside(target_first, target_last).ok_or(Error::NoSpace)?;
            if inner.sectors < MIN_REPLACE_SECTORS {
                return Err(Error::NoSpace);
            }
            let replaced = ReplacedPart {
                index: idx,
                kind,
                name: entry_name_string(target),
                first_lba: target_first,
                last_lba: target_last,
                sectors: target_sectors,
            };
            let untouched: Vec<UntouchedPart> = gpt
                .used()
                .filter(|(i, _)| *i != idx)
                .map(|(i, e)| UntouchedPart {
                    index: i,
                    kind: PartKind::from_type(e.type_guid()),
                    name: entry_name_string(e),
                    sectors: e.sectors(),
                })
                .collect();
            let (esp, new_esp, base, usable) = match existing_esp {
                Some(e) => (e, false, inner.first, inner.sectors),
                None => {
                    if inner.sectors < ESP_SECTORS + MIN_REPLACE_SECTORS {
                        return Err(Error::NoSpace);
                    }
                    (
                        Extent { first: inner.first, sectors: ESP_SECTORS },
                        true,
                        inner.first + ESP_SECTORS,
                        inner.sectors - ESP_SECTORS,
                    )
                }
            };
            let slot_a = Extent { first: base, sectors: SLOT_SECTORS };
            let slot_b = Extent { first: base + SLOT_SECTORS, sectors: SLOT_SECTORS };
            let store = Extent { first: base + 2 * SLOT_SECTORS, sectors: usable - 2 * SLOT_SECTORS };
            // Remove ONLY the target partition entry; every other entry stays at its exact index and bytes.
            gpt.remove(idx)?;
            (esp, new_esp, slot_a, slot_b, store, Some(replaced), untouched)
        }
        Mode::FreeSpace(_) | Mode::WholeDisk => {
            let untouched: Vec<UntouchedPart> = if new_table {
                Vec::new()
            } else {
                gpt.used()
                    .map(|(i, e)| UntouchedPart {
                        index: i,
                        kind: PartKind::from_type(e.type_guid()),
                        name: entry_name_string(e),
                        sectors: e.sectors(),
                    })
                    .collect()
            };
            let mut free = gpt.free(ALIGN);
            let mut take = |sectors: u64| -> Result<Extent, Error> {
                let run = free.iter_mut().filter(|r| r.sectors >= sectors).min_by_key(|r| r.first).ok_or(Error::NoSpace)?;
                let got = Extent { first: run.first, sectors };
                run.first += sectors; run.sectors -= sectors;
                Ok(got)
            };
            let (esp, new_esp) = match existing_esp { Some(e) => (e, false), None => (take(ESP_SECTORS)?, true) };
            // Slots and store go together in the largest free run.
            let need_store = match mode {
                Mode::FreeSpace(Some(n)) => n.checked_next_multiple_of(ALIGN).ok_or(Error::Invalid)?,
                _ => MIN_STORE_SECTORS,
            };
            if need_store < MIN_STORE_SECTORS { return Err(Error::Invalid); }
            let need_total = (2 * SLOT_SECTORS).checked_add(need_store).ok_or(Error::NoSpace)?;
            free.sort_by(|a, b| b.sectors.cmp(&a.sectors));
            let run = *free.first().ok_or(Error::NoSpace)?;
            if run.sectors < need_total { return Err(Error::NoSpace); }
            let slot_a = Extent { first: run.first, sectors: SLOT_SECTORS };
            let slot_b = Extent { first: run.first + SLOT_SECTORS, sectors: SLOT_SECTORS };
            let store_sectors = match mode { Mode::FreeSpace(Some(_)) => need_store, _ => run.sectors - 2 * SLOT_SECTORS };
            let store = Extent { first: run.first + 2 * SLOT_SECTORS, sectors: store_sectors };
            (esp, new_esp, slot_a, slot_b, store, None, untouched)
        }
    };
    let (slot_a_guid, slot_b_guid, store_guid) = (Guid::random(seeds.0[1]), Guid::random(seeds.0[2]), Guid::random(seeds.0[3]));
    if new_esp { gpt.add(TYPE_ESP, Guid::random(seeds.0[4]), esp.first, esp.sectors, "EFI system partition")?; }
    gpt.add(TYPE_SEXOS_BOOT, slot_a_guid, slot_a.first, slot_a.sectors, "SexOS system A")?;
    gpt.add(TYPE_SEXOS_BOOT, slot_b_guid, slot_b.first, slot_b.sectors, "SexOS system B")?;
    gpt.add(TYPE_SEXOS_DATA, store_guid, store.first, store.sectors, "SexOS")?;
    gpt.check()?;
    let (others, fallback_free) = if new_esp { (Vec::new(), true) } else {
        let mut w = Window::new(dev, esp.first, esp.sectors)?;
        let f = Fat::open(&mut w)?;
        for path in EARLIER_MENUS {
            match f.find(&mut w, path) {
                Ok(_) => return Err(Error::Exists),
                Err(Error::NotFound) => {}
                Err(e) => return Err(e),
            }
        }
        match f.read_file(&mut w, MENU_PATH) {
            Ok(menu) if !menu.starts_with(MENU_MARK.as_bytes()) => return Err(Error::Exists),
            Ok(_) | Err(Error::NotFound) => {}
            Err(e) => return Err(e),
        }
        let fallback_free = match f.find(&mut w, FALLBACK_PATH) {
            Ok(_) => false,
            Err(Error::NotFound) => true,
            Err(e) => return Err(e),
        };
        (find_others(&f, &mut w)?, fallback_free)
    };
    Ok(Plan { gpt, new_table, esp, new_esp, slot_a, slot_b, store, slot_a_guid, slot_b_guid, store_guid, others, fallback_free, replaced, untouched })
}

/// The systems already on an ESP, by the loaders they leave in `\EFI`.
pub fn find_others<D: BlockDev + ?Sized>(f: &Fat, dev: &mut D) -> Result<Vec<Other>, Error> {
    let mut out = Vec::new();
    let dirs = match f.list(dev, "/EFI") {
        Ok(d) => d,
        Err(Error::Io) => return Err(Error::Io),
        Err(_) => return Ok(out),
    };
    for d in dirs.iter().filter(|d| d.is_dir && d.name != "." && d.name != "..") {
        let upper = d.name.to_ascii_uppercase();
        if upper == "BOOT" || upper == "SEXOS" { continue; }
        let dir = format!("/EFI/{}", d.name);
        let files = match f.list(dev, &dir) {
            Ok(v) => v,
            Err(Error::Io) => return Err(Error::Io),
            Err(_) => continue,
        };
        let has = |n: &str| files.iter().find(|e| !e.is_dir && e.name.eq_ignore_ascii_case(n)).map(|e| format!("{dir}/{}", e.name));
        let (name, loader) = if upper == "MICROSOFT" {
            let boot = match f.list(dev, &format!("{dir}/Boot")) {
                Ok(v) => v,
                Err(Error::Io) => return Err(Error::Io),
                Err(_) => continue,
            };
            match boot.iter().find(|e| e.name.eq_ignore_ascii_case("bootmgfw.efi")) {
                Some(e) => (String::from("Windows"), format!("{dir}/Boot/{}", e.name)),
                None => continue,
            }
        } else if let Some(l) = has("shimx64.efi").or_else(|| has("grubx64.efi")) {
            (d.name.clone(), l)
        } else if let Some(l) = has("systemd-bootx64.efi") {
            (String::from("Linux (systemd-boot)"), l)
        } else if let Some(e) = files.iter().find(|e| !e.is_dir && e.name.to_ascii_uppercase().ends_with(".EFI")) {
            (d.name.clone(), format!("{dir}/{}", e.name))
        } else { continue };
        out.push(Other { name, loader });
        if out.len() == 8 { break; }
    }
    match f.find(dev, FALLBACK_PATH) {
        Ok(e) if out.is_empty() && !e.is_dir => {
            out.push(Other { name: String::from("Other system"), loader: String::from(FALLBACK_PATH) });
        }
        Err(Error::Io) => return Err(Error::Io),
        _ => {}
    }
    Ok(out)
}

fn format_other_entry(o: &Other) -> Option<String> {
    if !o.loader.starts_with('/') || !o.loader.chars().all(|c| c.is_ascii_graphic() || c == ' ') {
        return None;
    }
    let cleaned: String = o.name.chars().filter(|c| c.is_ascii_graphic() || *c == ' ').collect();
    let trimmed = cleaned.trim_start_matches([':', ' ']).trim_end();
    let name = if trimmed.is_empty() { "Other" } else { trimmed };
    Some(format!(":{name}\n    PROTOCOL=efi_chainload\n    IMAGE_PATH=boot://{}\n\n", o.loader))
}

/// Limine's menu for slot `slot` of an image whose own menu is `image_cfg`: the image's
/// entries with `boot:///` pointed at the slot's partition, then the other systems.
/// Padded with a comment to exactly [`MENU_BYTES`] so it can be rewritten in place.
pub fn menu(image_cfg: &str, slot: Guid, others: &[Other]) -> Result<Vec<u8>, Error> {
    let blocks: Vec<String> = others.iter().filter_map(format_other_entry).collect();
    compose(image_cfg, slot, &blocks, &crate::update::State::fresh())
}

/// The menu text: `image_cfg`'s entries aimed at `slot`, then `extra` entries as written,
/// with `state` and the default entry it implies at the top, padded to [`MENU_BYTES`].
pub fn compose(image_cfg: &str, slot: Guid, extra: &[String], state: &crate::update::State) -> Result<Vec<u8>, Error> {
    let target = format!("guid://{}/", core::str::from_utf8(&slot.text()).unwrap());
    let mut out = String::new();
    out.push_str(MENU_MARK);
    out.push_str(". Written by SexOS install; SexOS rewrites it in place.\n");
    out.push_str(&state.line());
    out.push_str(&format!("DEFAULT_ENTRY={}\n", state.default_entry()));
    let mut entries = false;
    for line in image_cfg.lines() {
        let t = line.trim_start();
        if t.starts_with(':') && !t.starts_with("::") { entries = true; }
        if !entries && (t.starts_with("DEFAULT_ENTRY") || t.starts_with('#')) { continue; }
        if t.contains("boot.img") { continue; }
        // `boot:///EFI/...` names a file on the ESP Limine started from (firmware too big for
        // a slot, e.g. the NVIDIA GSP pack): it stays as it is. Everything else is the slot's.
        if line.contains(ESP_PATH_PREFIX) { out.push_str(line); } else { out.push_str(&line.replace("boot:///", &target)); }
        out.push('\n');
    }
    if !entries { return Err(Error::Corrupt); }
    for b in extra { out.push_str(b); }
    pad(out.into_bytes())
}

/// Fills a menu out to its fixed size with one comment line.
pub(crate) fn pad(bytes: Vec<u8>) -> Result<Vec<u8>, Error> {
    pad_to(bytes, MENU_BYTES)
}

/// Fills a menu out to `target` bytes with one comment line.
pub(crate) fn pad_to(mut bytes: Vec<u8>, target: usize) -> Result<Vec<u8>, Error> {
    if bytes.len() + 2 > target { return Err(Error::NoSpace); }
    bytes.push(b'#');
    bytes.resize(target - 1, b' ');
    bytes.push(b'\n');
    Ok(bytes)
}

/// What the installer did, for the caller to report.
#[derive(Clone, Copy, Debug)]
pub struct Done { pub menu: fat::Extent, pub image_sectors: u64 }

/// Carries out a plan with `image` (a SexOS boot image: FAT with Limine, its menu, the
/// kernel and services). `progress` hears each step's name.
pub fn apply<D: BlockDev + ?Sized, I: BlockDev + ?Sized>(dev: &mut D, plan: &mut Plan, image: &mut I, progress: &mut dyn FnMut(&str)) -> Result<Done, Error> {
    // What the image brings: its menu and Limine itself.
    let img = Fat::open(image)?;
    let image_cfg = img.read_file(image, "/limine.cfg")?;
    let loader = img.read_file(image, FALLBACK_PATH)?;
    let image_cfg = core::str::from_utf8(&image_cfg).map_err(|_| Error::Corrupt)?;
    let menu = menu(image_cfg, plan.slot_a_guid, &plan.others)?;
    let image_sectors = image.sectors();
    if image_sectors > plan.slot_a.sectors { return Err(Error::NoSpace); }

    progress("system slot A");
    copy(image, dev, plan.slot_a.first, image_sectors)?;
    progress("clearing the store");
    zero(dev, plan.store.first, STORE_CLEAR_SECTORS.min(plan.store.sectors))?;
    // Slot B starts empty: no stale boot sector from whatever the space held.
    zero(dev, plan.slot_b.first, 64)?;
    if plan.new_table {
        // A new table over an old layout: clear the backup area before anything reads it.
        let backup_clear = dev.sectors().checked_sub(34).ok_or(Error::NoSpace)?;
        zero(dev, 0, 34)?;
        zero(dev, backup_clear, 34)?;
    }
    let mut esp = Window::new(dev, plan.esp.first, plan.esp.sectors)?;
    if plan.new_esp {
        progress("formatting the EFI system partition");
        fat::format_fat32(&mut esp, b"EFI SYSTEM ")?;
    }
    progress("adding Limine to the EFI system partition");
    let f = Fat::open(&mut esp)?;
    f.mkdir_p(&mut esp, "/EFI/SEXOS")?;
    f.write_file(&mut esp, LOADER_PATH, &loader)?;
    f.mkdir_p(&mut esp, "/EFI/BOOT")?;
    if plan.fallback_free { f.write_file(&mut esp, FALLBACK_PATH, &loader)?; }
    let at = f.write_file(&mut esp, MENU_PATH, &menu)?;
    let menu_lba = at.first_lba.checked_add(plan.esp.first).ok_or(Error::Corrupt)?;
    let menu_at = fat::Extent { first_lba: menu_lba, sectors: at.sectors };
    progress("writing the partition table");
    plan.gpt.write(dev)?;
    Ok(Done { menu: menu_at, image_sectors })
}

const CHUNK: usize = 256;
fn copy<S: BlockDev + ?Sized, D: BlockDev + ?Sized>(src: &mut S, dst: &mut D, at: u64, sectors: u64) -> Result<(), Error> {
    let mut buf = vec![0u8; CHUNK * SECTOR];
    let mut done = 0;
    while done < sectors {
        let n = (sectors - done).min(CHUNK as u64) as usize;
        let dst_lba = at.checked_add(done).ok_or(Error::Invalid)?;
        src.read(done, &mut buf[..n * SECTOR])?;
        dst.write(dst_lba, &buf[..n * SECTOR])?;
        done += n as u64;
    }
    Ok(())
}
fn zero<D: BlockDev + ?Sized>(dst: &mut D, at: u64, sectors: u64) -> Result<(), Error> {
    let buf = vec![0u8; CHUNK * SECTOR];
    let mut done = 0;
    while done < sectors {
        let n = (sectors - done).min(CHUNK as u64) as usize;
        let dst_lba = at.checked_add(done).ok_or(Error::Invalid)?;
        dst.write(dst_lba, &buf[..n * SECTOR])?;
        done += n as u64;
    }
    Ok(())
}

/// The plan in words, one line each, for Spindle and the installer window.
pub fn describe(plan: &Plan) -> Vec<String> {
    let gib = |s: u64| if s < 2048 * 1024 { format!("{} MiB", s / 2048) } else { format!("{}.{} GiB", s / (2048 * 1024), s % (2048 * 1024) * 10 / (2048 * 1024)) };
    let mut out = Vec::new();
    if let Some(ref rep) = plan.replaced {
        out.push(format!(
            "REPLACES ONLY Partition #{} ({}, {}, {}) with SexOS A/B + Store",
            rep.index + 1,
            rep.name,
            rep.kind.label(),
            gib(rep.sectors)
        ));
    } else {
        out.push(if plan.new_table { String::from("New partition table over the whole disk") } else { String::from("Keeps every existing partition; uses free space only") });
    }
    out.push(format!("EFI system partition: {} ({})", if plan.new_esp { "new" } else { "shared, files added in \\EFI\\SEXOS" }, gib(plan.esp.sectors)));
    out.push(format!("SexOS system A and B: {} each", gib(plan.slot_a.sectors)));
    out.push(format!("SexOS store: {}", gib(plan.store.sectors)));
    if plan.replaced.is_some() {
        for u in &plan.untouched {
            out.push(format!("UNTOUCHED: #{} {} ({}, {})", u.index + 1, u.name, u.kind.label(), gib(u.sectors)));
        }
    }
    for o in &plan.others { out.push(format!("Boot menu keeps: {} ({})", o.name, o.loader)); }
    out
}

const STORE_BASE_LBA: u64 = 131072;
const SEXFS_BLOCK_SECTORS: u64 = 8;
const SEXFS_MAGIC_SB: u64 = 0x3142_5346_5845_53; // "SEXFSB1"
const SEXFS_VERSION: u32 = 2;

fn sexfs_checksum(data: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64 ^ data.len() as u64;
    let mut chunks = data.chunks_exact(8);
    for c in &mut chunks {
        h = (h ^ u64::from_le_bytes(c.try_into().unwrap()))
            .wrapping_mul(0x0000_0100_0000_01B3)
            .rotate_left(29);
    }
    for b in chunks.remainder() {
        h = (h ^ *b as u64).wrapping_mul(0x0000_0100_0000_01B3);
    }
    h ^ (h >> 31)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotHealth {
    Healthy,
    Empty,
    Corrupt(&'static str),
}

impl SlotHealth {
    pub const fn is_healthy(self) -> bool {
        matches!(self, Self::Healthy)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StoreHealth {
    Healthy { version: u32, generation: u64 },
    TooNew { version: u32 },
    Corrupt,
    Unformatted,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GptHealth {
    Ok,
    PrimaryCorrupt,
    BackupCorrupt,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EspHealth {
    pub fat_corrupt: bool,
    pub loader_ok: bool,
    pub fallback_needs_write: bool,
    pub menu_ok: bool,
    pub menu_state: Option<crate::update::State>,
    pub others: Vec<Other>,
}

impl EspHealth {
    pub const fn needs_repair(&self) -> bool {
        self.fat_corrupt || !self.loader_ok || self.fallback_needs_write || !self.menu_ok
    }
}

#[derive(Clone, Debug)]
pub struct RepairPlan {
    pub gpt: Gpt,
    pub gpt_health: GptHealth,
    pub esp: Extent,
    pub esp_health: EspHealth,
    pub slot_a: (Extent, Guid),
    pub slot_b: (Extent, Guid),
    pub slot_a_health: SlotHealth,
    pub slot_b_health: SlotHealth,
    pub store: Extent,
    pub store_health: StoreHealth,
    pub repair_slot_a: bool,
    pub repair_slot_b: bool,
    pub target_active: crate::update::Slot,
    /// Currently booted system slot (when running from the installed disk); `repair_apply`
    /// refuses to overwrite this active slot.
    pub booted_slot: Option<crate::update::Slot>,
}

impl RepairPlan {
    pub fn needs_repair(&self) -> bool {
        self.gpt_health != GptHealth::Ok
            || self.esp_health.needs_repair()
            || self.repair_slot_a
            || self.repair_slot_b
    }

    pub fn would_overwrite_booted_slot(&self) -> Option<crate::update::Slot> {
        match self.booted_slot {
            Some(crate::update::Slot::A) if self.repair_slot_a => Some(crate::update::Slot::A),
            Some(crate::update::Slot::B) if self.repair_slot_b => Some(crate::update::Slot::B),
            _ => None,
        }
    }

    /// Resolves which slot (`A` or `B`) the running kernel came from using `BOOT_FACTS_SLOT`,
    /// without relying on `LIMINE.CFG` (which may itself be corrupt during repair).
    pub fn booted_slot_from_facts(&self, facts: &[u8]) -> Option<crate::update::Slot> {
        if facts.len() < 16 {
            return None;
        }
        (0..=facts.len() - 16).step_by(4).find_map(|at| {
            let g = Guid(facts[at..at + 16].try_into().ok()?);
            if g.is_zero() {
                None
            } else if g == self.slot_a.1 {
                Some(crate::update::Slot::A)
            } else if g == self.slot_b.1 {
                Some(crate::update::Slot::B)
            } else {
                None
            }
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RepairDone {
    pub repaired_gpt: bool,
    pub repaired_esp: bool,
    pub repaired_slot_a: bool,
    pub repaired_slot_b: bool,
}

pub(crate) fn parse_kernel_path(cfg: &str) -> Option<String> {
    for line in cfg.lines() {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix("KERNEL_PATH=") {
            let val = rest.split('#').next().unwrap_or(rest).trim();
            if let Some(rel) = val.strip_prefix("boot:///") {
                return Some(format!("/{rel}"));
            }
            if val.starts_with('/') {
                return Some(String::from(val));
            }
        }
    }
    None
}

fn fat_file_readable<D: BlockDev + ?Sized>(f: &Fat, dev: &mut D, path: &str, min_bytes: u64) -> Result<bool, Error> {
    let of = match f.open_file(dev, path) {
        Ok(o) => o,
        Err(Error::Io) => return Err(Error::Io),
        Err(_) => return Ok(false),
    };
    if of.size < min_bytes || of.size == 0 {
        return Ok(false);
    }
    let mut head = [0u8; 4096];
    let take = (of.size as usize).min(head.len());
    let got = match f.read_at(dev, &of, 0, &mut head[..take]) {
        Ok(n) => n,
        Err(Error::Io) => return Err(Error::Io),
        Err(_) => return Ok(false),
    };
    if got == 0 {
        return Ok(false);
    }
    let blank = head[..got].iter().all(|&b| b == 0) || head[..got].iter().all(|&b| b == 0xFF);
    Ok(!blank)
}

/// Inspects a system slot (`Slot A` or `Slot B`) read-only to verify its FAT32 volume,
/// `/limine.cfg`, `/EFI/BOOT/BOOTX64.EFI`, and referenced kernel file are readable.
pub fn probe_slot<D: BlockDev + ?Sized>(dev: &mut D, slot: Extent) -> Result<SlotHealth, Error> {
    if slot.sectors == 0 {
        return Ok(SlotHealth::Corrupt("zero-length slot"));
    }
    let mut s0 = [0u8; SECTOR];
    dev.read(slot.first, &mut s0)?;
    if s0.iter().all(|&b| b == 0) {
        return Ok(SlotHealth::Empty);
    }
    let mut win = Window::new(dev, slot.first, slot.sectors)?;
    let f = match Fat::open(&mut win) {
        Ok(f) => f,
        Err(Error::Io) => return Err(Error::Io),
        Err(_) => return Ok(SlotHealth::Corrupt("no FAT32 filesystem")),
    };
    let cfg_bytes = match f.read_file(&mut win, "/limine.cfg") {
        Ok(b) => b,
        Err(Error::Io) => return Err(Error::Io),
        Err(_) => return Ok(SlotHealth::Corrupt("missing /limine.cfg")),
    };
    let Ok(cfg) = core::str::from_utf8(&cfg_bytes) else {
        return Ok(SlotHealth::Corrupt("invalid /limine.cfg UTF-8"));
    };
    let has_entry = cfg.lines().any(|l| {
        let t = l.trim_start();
        t.starts_with(':') && !t.starts_with("::")
    });
    let Some(kernel_path) = parse_kernel_path(cfg) else {
        return Ok(SlotHealth::Corrupt("/limine.cfg lacks KERNEL_PATH"));
    };
    if !has_entry {
        return Ok(SlotHealth::Corrupt("/limine.cfg lacks menu entry"));
    }
    if !fat_file_readable(&f, &mut win, FALLBACK_PATH, 1)? {
        return Ok(SlotHealth::Corrupt("missing or corrupt /EFI/BOOT/BOOTX64.EFI"));
    }
    if !fat_file_readable(&f, &mut win, &kernel_path, 1)? {
        return Ok(SlotHealth::Corrupt("missing or corrupt kernel image"));
    }
    Ok(SlotHealth::Healthy)
}

/// Read-only inspection of the `sexfs` superblocks inside `store` (`TYPE_SEXOS_DATA`).
pub fn probe_store_sexfs<D: BlockDev + ?Sized>(dev: &mut D, store: Extent) -> Result<StoreHealth, Error> {
    if store.sectors < STORE_BASE_LBA + 2 * SEXFS_BLOCK_SECTORS {
        return Ok(StoreHealth::Unformatted);
    }
    let mut sb = [0u8; SECTOR];
    let mut saw_magic = false;
    let mut saw_newer: Option<u32> = None;
    let mut best: Option<(u32, u64)> = None;
    for slot in 0..2u64 {
        let lba = store
            .first
            .checked_add(STORE_BASE_LBA)
            .and_then(|b| b.checked_add(slot * SEXFS_BLOCK_SECTORS))
            .ok_or(Error::Corrupt)?;
        dev.read(lba, &mut sb)?;
        let magic = u64::from_le_bytes(sb[0..8].try_into().unwrap());
        if magic != SEXFS_MAGIC_SB {
            continue;
        }
        saw_magic = true;
        let sum = u64::from_le_bytes(sb[56..64].try_into().unwrap());
        if sexfs_checksum(&sb[..56]) != sum {
            continue;
        }
        let version_u64 = u64::from_le_bytes(sb[8..16].try_into().unwrap());
        let version = u32::try_from(version_u64).unwrap_or(u32::MAX);
        let generation = u64::from_le_bytes(sb[16..24].try_into().unwrap());
        if version > SEXFS_VERSION {
            saw_newer = Some(saw_newer.map_or(version, |v| v.max(version)));
            continue;
        }
        if version == 1 || version == SEXFS_VERSION {
            if best.is_none_or(|(_, g)| generation > g) {
                best = Some((version, generation));
            }
        }
    }
    Ok(if let Some((version, generation)) = best {
        StoreHealth::Healthy { version, generation }
    } else if let Some(version) = saw_newer {
        StoreHealth::TooNew { version }
    } else if saw_magic {
        StoreHealth::Corrupt
    } else {
        StoreHealth::Unformatted
    })
}

fn menu_is_valid(menu: &[u8], slot_a: Guid, slot_b: Guid) -> Option<crate::update::State> {
    if menu.len() != MENU_BYTES && menu.len() != LEGACY_MENU_BYTES {
        return None;
    }
    let st = crate::update::State::parse(menu).ok()?;
    let text = core::str::from_utf8(menu).ok()?;
    let entries: Vec<&str> = text
        .lines()
        .filter(|l| {
            let t = l.trim_start();
            t.starts_with(':') && !t.starts_with("::")
        })
        .collect();
    if entries.is_empty() {
        return None;
    }
    let default_entry = text.lines().find_map(|l| l.strip_prefix("DEFAULT_ENTRY="))?.trim().parse::<u32>().ok()?;
    if default_entry == 0 || default_entry > entries.len() as u32 {
        return None;
    }
    let active_guid = match st.current {
        crate::update::Slot::A => slot_a,
        crate::update::Slot::B => slot_b,
    };
    let active_mark = format!("guid://{}/", core::str::from_utf8(&active_guid.text()).unwrap());
    if !text.contains(&active_mark) {
        return None;
    }
    if st.prev != 0 {
        if st.prev > entries.len() as u32 {
            return None;
        }
        let sib_guid = match st.current.other() {
            crate::update::Slot::A => slot_a,
            crate::update::Slot::B => slot_b,
        };
        let sib_mark = format!("guid://{}/", core::str::from_utf8(&sib_guid.text()).unwrap());
        if !text.contains(&sib_mark) {
            return None;
        }
    }
    Some(st)
}

fn probe_esp<D: BlockDev + ?Sized>(dev: &mut D, esp: Extent, slot_a: Guid, slot_b: Guid) -> Result<EspHealth, Error> {
    let mut win = Window::new(dev, esp.first, esp.sectors)?;
    let f = match Fat::open(&mut win) {
        Ok(f) => f,
        Err(Error::Io) => return Err(Error::Io),
        Err(_) => {
            return Ok(EspHealth {
                fat_corrupt: true,
                loader_ok: false,
                fallback_needs_write: true,
                menu_ok: false,
                menu_state: None,
                others: Vec::new(),
            })
        }
    };
    let others = find_others(&f, &mut win)?;
    let loader_ok = fat_file_readable(&f, &mut win, LOADER_PATH, 512)?;
    let fallback_ok = fat_file_readable(&f, &mut win, FALLBACK_PATH, 512)?;
    let fallback_missing = match f.find(&mut win, FALLBACK_PATH) {
        Ok(_) => false,
        Err(Error::Io) => return Err(Error::Io),
        Err(_) => true,
    };
    let fallback_needs_write = !fallback_ok && (fallback_missing || others.is_empty());
    let menu_bytes = match f.read_file(&mut win, MENU_PATH) {
        Ok(b) => Some(b),
        Err(Error::Io) => return Err(Error::Io),
        Err(_) => None,
    };
    let parsed = menu_bytes.as_deref().and_then(|m| menu_is_valid(m, slot_a, slot_b));
    let menu_state = menu_bytes.as_deref().and_then(|m| crate::update::State::parse(m).ok());
    Ok(EspHealth {
        fat_corrupt: false,
        loader_ok,
        fallback_needs_write,
        menu_ok: parsed.is_some(),
        menu_state,
        others,
    })
}

/// Scans GPT (primary + backup), ESP (`BOOTX64.EFI`, `LIMINE.CFG`), Slot A, Slot B, and
/// `/store` (`sexfs`) without modifying any sector.
pub fn repair_plan<D: BlockDev + ?Sized>(dev: &mut D) -> Result<RepairPlan, Error> {
    let gpt = Gpt::read(dev)?;
    gpt.check()?;
    let gpt_health = if gpt.from_backup {
        GptHealth::PrimaryCorrupt
    } else if !gpt.verify_backup(dev)? {
        GptHealth::BackupCorrupt
    } else {
        GptHealth::Ok
    };

    let mut slots: Vec<(Extent, Guid)> = gpt
        .find_type(TYPE_SEXOS_BOOT)
        .map(|e| (Extent { first: e.first(), sectors: e.sectors() }, e.part_guid()))
        .collect();
    if slots.len() != 2 {
        return Err(Error::NotFound);
    }
    slots.sort_by_key(|s| s.0.first);
    let slot_a = slots[0];
    let slot_b = slots[1];

    let mut stores: Vec<Extent> = gpt
        .find_type(TYPE_SEXOS_DATA)
        .map(|e| Extent { first: e.first(), sectors: e.sectors() })
        .collect();
    if stores.len() != 1 {
        return Err(Error::NotFound);
    }
    let store = stores.remove(0);

    let esps: Vec<Extent> = gpt
        .find_type(TYPE_ESP)
        .map(|e| Extent { first: e.first(), sectors: e.sectors() })
        .collect();
    if esps.is_empty() {
        return Err(Error::NotFound);
    }
    // Prefer the ESP already holding SexOS boot files, else the first ESP.
    let mut chosen_esp = esps[0];
    let mut chosen_health: Option<EspHealth> = None;
    for &cand in &esps {
        let h = probe_esp(dev, cand, slot_a.1, slot_b.1)?;
        if h.menu_state.is_some() || h.loader_ok {
            chosen_esp = cand;
            chosen_health = Some(h);
            break;
        }
        if chosen_health.is_none() {
            chosen_health = Some(h);
        }
    }
    let esp_health = chosen_health.ok_or(Error::NotFound)?;

    let slot_a_health = probe_slot(dev, slot_a.0)?;
    let slot_b_health = probe_slot(dev, slot_b.0)?;
    let store_health = probe_store_sexfs(dev, store)?;

    let menu_wants_b = esp_health
        .menu_state
        .is_some_and(|st| st.current == crate::update::Slot::B || st.prev != 0);
    let repair_slot_a = !slot_a_health.is_healthy();
    let repair_slot_b = match slot_b_health {
        SlotHealth::Healthy => false,
        SlotHealth::Corrupt(_) => true,
        SlotHealth::Empty => menu_wants_b,
    };
    let target_active = match esp_health.menu_state {
        Some(st) if !repair_slot_a || !repair_slot_b => st.current,
        _ => crate::update::Slot::A,
    };

    Ok(RepairPlan {
        gpt,
        gpt_health,
        esp: chosen_esp,
        esp_health,
        slot_a,
        slot_b,
        slot_a_health,
        slot_b_health,
        store,
        store_health,
        repair_slot_a,
        repair_slot_b,
        target_active,
        booted_slot: None,
    })
}

/// Same as [`repair_plan`], recording which slot (`A` or `B`) is currently booted so
/// [`repair_apply`] refuses to overwrite the running active slot.
pub fn repair_plan_for<D: BlockDev + ?Sized>(
    dev: &mut D,
    booted_slot: Option<crate::update::Slot>,
) -> Result<RepairPlan, Error> {
    let mut plan = repair_plan(dev)?;
    plan.booted_slot = booted_slot;
    Ok(plan)
}

fn slot_volume_sectors<D: BlockDev + ?Sized>(dev: &mut D, slot: Extent) -> Result<u64, Error> {
    let mut bs = [0u8; SECTOR];
    dev.read(slot.first, &mut bs)?;
    let tot16 = u16::from_le_bytes([bs[19], bs[20]]) as u64;
    let tot32 = u32::from_le_bytes([bs[32], bs[33], bs[34], bs[35]]) as u64;
    let tot = if tot16 != 0 { tot16 } else { tot32 };
    if tot >= 64 && tot <= slot.sectors {
        Ok(tot)
    } else {
        Ok(slot.sectors)
    }
}

fn copy_within<D: BlockDev + ?Sized>(dev: &mut D, src_lba: u64, dst_lba: u64, sectors: u64) -> Result<(), Error> {
    let mut buf = vec![0u8; CHUNK * SECTOR];
    let mut done = 0u64;
    while done < sectors {
        let n = (sectors - done).min(CHUNK as u64) as usize;
        let s = src_lba.checked_add(done).ok_or(Error::Invalid)?;
        let d = dst_lba.checked_add(done).ok_or(Error::Invalid)?;
        dev.read(s, &mut buf[..n * SECTOR])?;
        dev.write(d, &buf[..n * SECTOR])?;
        done += n as u64;
    }
    Ok(())
}

fn overlaps(a: Extent, b: Extent) -> bool {
    let a_end = a.first.saturating_add(a.sectors);
    let b_end = b.first.saturating_add(b.sectors);
    a.first < b_end && b.first < a_end
}

fn first_entry_as_previous(cfg: &str, guid: Guid) -> Option<String> {
    let target = format!("guid://{}/", core::str::from_utf8(&guid.text()).unwrap());
    let mut block = String::new();
    let mut in_first = false;
    for line in cfg.lines() {
        let t = line.trim_start();
        if t.starts_with(':') && !t.starts_with("::") {
            if in_first {
                break;
            }
            in_first = true;
            block.push_str(crate::update::PREVIOUS_TITLE);
            block.push('\n');
            continue;
        }
        if !in_first || t.contains("boot.img") {
            continue;
        }
        if line.contains(ESP_PATH_PREFIX) {
            block.push_str(line);
        } else {
            block.push_str(&line.replace("boot:///", &target));
        }
        block.push('\n');
    }
    in_first.then_some(block)
}

fn read_slot_cfg_and_loader<D: BlockDev + ?Sized>(dev: &mut D, slot: Extent) -> Result<(String, Vec<u8>), Error> {
    let mut win = Window::new(dev, slot.first, slot.sectors)?;
    let f = Fat::open(&mut win)?;
    let cfg_bytes = f.read_file(&mut win, "/limine.cfg")?;
    let cfg = String::from_utf8(cfg_bytes).map_err(|_| Error::Corrupt)?;
    let loader = f.read_file(&mut win, FALLBACK_PATH)?;
    Ok((cfg, loader))
}

/// Repairs GPT, ESP (`BOOTX64.EFI`, `LIMINE.CFG`), and broken system slots from `source_image`
/// (or a healthy sibling slot when `source_image` is `None`), strictly leaving `/store` untouched.
pub fn repair_apply<D: BlockDev + ?Sized, I: BlockDev + ?Sized>(
    dev: &mut D,
    plan: &mut RepairPlan,
    mut source_image: Option<&mut I>,
    progress: &mut dyn FnMut(&str),
) -> Result<RepairDone, Error> {
    if !plan.needs_repair() {
        return Ok(RepairDone {
            repaired_gpt: false,
            repaired_esp: false,
            repaired_slot_a: false,
            repaired_slot_b: false,
        });
    }
    if plan.would_overwrite_booted_slot().is_some() {
        return Err(Error::Invalid);
    }

    let need_slot_or_esp = plan.repair_slot_a || plan.repair_slot_b || plan.esp_health.needs_repair();
    let healthy_sibling = if plan.slot_a_health.is_healthy() {
        Some(crate::update::Slot::A)
    } else if plan.slot_b_health.is_healthy() {
        Some(crate::update::Slot::B)
    } else {
        None
    };

    // Validate repair source before writing a single sector.
    let (src_cfg, src_loader, src_sectors) = if let Some(ref mut img) = source_image {
        let s = img.sectors();
        if (plan.repair_slot_a && s > plan.slot_a.0.sectors)
            || (plan.repair_slot_b && s > plan.slot_b.0.sectors)
        {
            return Err(Error::NoSpace);
        }
        let img_health = probe_slot(*img, Extent { first: 0, sectors: s })?;
        if !img_health.is_healthy() {
            return Err(Error::Corrupt);
        }
        let f = Fat::open(*img)?;
        let cfg = String::from_utf8(f.read_file(*img, "/limine.cfg")?).map_err(|_| Error::Corrupt)?;
        let loader = f.read_file(*img, FALLBACK_PATH)?;
        (Some(cfg), Some(loader), Some(s))
    } else if need_slot_or_esp {
        let Some(sib) = healthy_sibling else {
            return Err(Error::NotFound);
        };
        let sib_ext = match sib {
            crate::update::Slot::A => plan.slot_a.0,
            crate::update::Slot::B => plan.slot_b.0,
        };
        let (cfg, loader) = read_slot_cfg_and_loader(dev, sib_ext)?;
        let s = slot_volume_sectors(dev, sib_ext)?;
        (Some(cfg), Some(loader), Some(s))
    } else {
        (None, None, None)
    };

    let mut repaired_slot_a = false;
    let mut repaired_slot_b = false;

    if plan.repair_slot_a {
        if overlaps(plan.slot_a.0, plan.store) {
            return Err(Error::Corrupt);
        }
        progress("repairing system slot A");
        let sectors = src_sectors.ok_or(Error::NotFound)?;
        if sectors > plan.slot_a.0.sectors {
            return Err(Error::NoSpace);
        }
        if let Some(ref mut img) = source_image {
            copy(*img, dev, plan.slot_a.0.first, sectors)?;
        } else {
            copy_within(dev, plan.slot_b.0.first, plan.slot_a.0.first, sectors)?;
        }
        repaired_slot_a = true;
    }

    if plan.repair_slot_b {
        if overlaps(plan.slot_b.0, plan.store) {
            return Err(Error::Corrupt);
        }
        progress("repairing system slot B");
        let sectors = src_sectors.ok_or(Error::NotFound)?;
        if sectors > plan.slot_b.0.sectors {
            return Err(Error::NoSpace);
        }
        if let Some(ref mut img) = source_image {
            copy(*img, dev, plan.slot_b.0.first, sectors)?;
        } else {
            copy_within(dev, plan.slot_a.0.first, plan.slot_b.0.first, sectors)?;
        }
        repaired_slot_b = true;
    }

    let a_ok_after = plan.slot_a_health.is_healthy() || repaired_slot_a;
    let b_ok_after = plan.slot_b_health.is_healthy() || repaired_slot_b;

    let mut repaired_esp = false;
    if plan.esp_health.needs_repair() {
        if overlaps(plan.esp, plan.store) {
            return Err(Error::Corrupt);
        }
        let loader = src_loader.as_deref().ok_or(Error::NotFound)?;
        let default_cfg = src_cfg.as_deref().ok_or(Error::NotFound)?;

        let mut esp = Window::new(dev, plan.esp.first, plan.esp.sectors)?;
        if plan.esp_health.fat_corrupt {
            progress("formatting the EFI system partition");
            fat::format_fat32(&mut esp, b"EFI SYSTEM ")?;
        }
        let f = Fat::open(&mut esp)?;
        f.mkdir_p(&mut esp, ESP_FIRMWARE_DIR)?;
        f.mkdir_p(&mut esp, "/EFI/BOOT")?;

        if !plan.esp_health.loader_ok || plan.esp_health.fat_corrupt || !plan.esp_health.menu_ok {
            progress("repairing Limine on the EFI system partition");
            f.write_file(&mut esp, LOADER_PATH, loader)?;
        }
        if plan.esp_health.fallback_needs_write || plan.esp_health.fat_corrupt {
            f.write_file(&mut esp, FALLBACK_PATH, loader)?;
        }

        if !plan.esp_health.menu_ok || plan.esp_health.fat_corrupt {
            progress("reconstructing the boot menu");
            let active = match plan.target_active {
                crate::update::Slot::A if a_ok_after => crate::update::Slot::A,
                crate::update::Slot::B if b_ok_after => crate::update::Slot::B,
                _ if a_ok_after => crate::update::Slot::A,
                _ => crate::update::Slot::B,
            };
            let active_ext = if active == crate::update::Slot::A { plan.slot_a } else { plan.slot_b };
            let sibling_ext = if active == crate::update::Slot::A { plan.slot_b } else { plan.slot_a };
            let sibling_ok = if active == crate::update::Slot::A { b_ok_after } else { a_ok_after };

            drop(esp);
            let active_cfg = match read_slot_cfg_and_loader(dev, active_ext.0) {
                Ok((c, _)) => c,
                Err(Error::Io) => return Err(Error::Io),
                Err(_) => String::from(default_cfg),
            };
            let mut extra = Vec::new();
            let mut prev = 0u32;
            if sibling_ok {
                match read_slot_cfg_and_loader(dev, sibling_ext.0) {
                    Ok((sib_cfg, _)) => {
                        if let Some(prev_block) = first_entry_as_previous(&sib_cfg, sibling_ext.1) {
                            let entries = active_cfg
                                .lines()
                                .filter(|l| {
                                    let t = l.trim_start();
                                    t.starts_with(':') && !t.starts_with("::")
                                })
                                .count() as u32;
                            prev = entries + 1;
                            extra.push(prev_block);
                        }
                    }
                    Err(Error::Io) => return Err(Error::Io),
                    Err(_) => {}
                }
            }
            for o in &plan.esp_health.others {
                if let Some(entry) = format_other_entry(o) {
                    extra.push(entry);
                }
            }
            let version = plan.esp_health.menu_state.map_or(0, |s| s.version);
            let epoch = plan.esp_health.menu_state.map_or(version, |s| s.effective_epoch());
            let prev_epoch = if prev != 0 {
                plan.esp_health.menu_state.map_or(epoch, |s| s.prev_epoch)
            } else {
                0
            };
            let state = crate::update::State {
                version,
                candidate: version,
                current: active,
                trial: crate::update::Trial::None,
                prev,
                once: 0,
                attempts: 0,
                epoch,
                prev_epoch,
                candidate_epoch: epoch,
            };
            let menu = compose(&active_cfg, active_ext.1, &extra, &state)?;
            let mut esp = Window::new(dev, plan.esp.first, plan.esp.sectors)?;
            let f = Fat::open(&mut esp)?;
            f.write_file(&mut esp, MENU_PATH, &menu)?;
        }
        repaired_esp = true;
    } else if let Some(st) = plan.esp_health.menu_state {
        let repaired_active = (st.current == crate::update::Slot::A && repaired_slot_a)
            || (st.current == crate::update::Slot::B && repaired_slot_b);
        if repaired_active && (st.trial != crate::update::Trial::None || st.once != 0) {
            let mut esp = Window::new(dev, plan.esp.first, plan.esp.sectors)?;
            let f = Fat::open(&mut esp)?;
            let menu = f.read_file(&mut esp, MENU_PATH)?;
            let next = crate::update::State { trial: crate::update::Trial::None, once: 0, ..st };
            let updated = crate::update::restate(&menu, &next)?;
            f.write_file(&mut esp, MENU_PATH, &updated)?;
            repaired_esp = true;
        }
    }

    let mut repaired_gpt = false;
    if plan.gpt_health != GptHealth::Ok {
        progress("repairing the partition table");
        plan.gpt.write(dev)?;
        plan.gpt_health = GptHealth::Ok;
        repaired_gpt = true;
    }

    Ok(RepairDone {
        repaired_gpt,
        repaired_esp,
        repaired_slot_a,
        repaired_slot_b,
    })
}

/// Human-readable diagnostic report for `graft repair` / `repair`.
pub fn describe_repair(plan: &RepairPlan) -> Vec<String> {
    let mut out = Vec::new();
    out.push(match plan.gpt_health {
        GptHealth::Ok => String::from("GPT: OK (primary and backup match)"),
        GptHealth::PrimaryCorrupt => String::from("GPT: NEEDS REPAIR (primary damaged; recovered from backup)"),
        GptHealth::BackupCorrupt => String::from("GPT: NEEDS REPAIR (backup header or entries invalid/out of sync)"),
    });
    if plan.esp_health.fat_corrupt {
        out.push(String::from("ESP: NEEDS REPAIR (FAT32 filesystem corrupt; will reformat and restore Limine)"));
    } else {
        if plan.esp_health.loader_ok {
            out.push(String::from("ESP loader (/EFI/SEXOS/BOOTX64.EFI): OK"));
        } else {
            out.push(String::from("ESP loader (/EFI/SEXOS/BOOTX64.EFI): NEEDS REPAIR (missing or corrupt)"));
        }
        if plan.esp_health.menu_ok {
            out.push(String::from("ESP menu (/EFI/BOOT/LIMINE.CFG): OK"));
        } else {
            out.push(String::from("ESP menu (/EFI/BOOT/LIMINE.CFG): NEEDS REPAIR (missing, unparseable, or invalid state)"));
        }
        if plan.esp_health.fallback_needs_write {
            out.push(String::from("ESP fallback (/EFI/BOOT/BOOTX64.EFI): NEEDS REPAIR (missing or corrupt)"));
        }
    }
    let fmt_slot = |name: &str, h: SlotHealth, repair: bool| match h {
        SlotHealth::Healthy => format!("{name}: OK"),
        SlotHealth::Empty if repair => format!("{name}: NEEDS REPAIR (empty, expected by boot menu)"),
        SlotHealth::Empty => format!("{name}: empty (unused)"),
        SlotHealth::Corrupt(why) => format!("{name}: NEEDS REPAIR ({why})"),
    };
    out.push(fmt_slot("Slot A", plan.slot_a_health, plan.repair_slot_a));
    out.push(fmt_slot("Slot B", plan.slot_b_health, plan.repair_slot_b));
    out.push(match plan.store_health {
        StoreHealth::Healthy { version, generation } => {
            format!("Store (/store): sexfs v{version} (generation {generation}) — preserved untouched")
        }
        StoreHealth::TooNew { version } => {
            format!("Store (/store): sexfs v{version} (newer format) — preserved untouched")
        }
        StoreHealth::Corrupt => String::from("Store (/store): sexfs superblock damaged — preserved untouched"),
        StoreHealth::Unformatted => String::from("Store (/store): unformatted — preserved untouched"),
    });
    if !plan.needs_repair() {
        out.push(String::from("Everything looks healthy. Nothing to repair."));
    }
    out
}

#[cfg(test)]
pub(crate) mod tests;
