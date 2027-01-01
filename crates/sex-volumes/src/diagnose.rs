// SPDX-License-Identifier: GPL-3.0-only
//! What is on a disk, for the log: the partition table, each partition's type (MBR byte
//! or GPT type GUID and name) and which filesystem's magic its first sectors carry.
//! Only reads. Used when Files finds a disk it can't mount, so the next log says why.
use crate::{fast, le16, le32, le64, read_bytes, Disk, Slice, SECTOR};
use alloc::{format, string::String, vec::Vec};

/// What the first 68 KiB of a volume name it as, by magic number alone.
pub fn sniff(disk: &mut dyn Disk) -> &'static str {
    let size = disk.sectors().saturating_mul(SECTOR as u64);
    let mut head = alloc::vec![0u8; 4096];
    if size < 4096 || read_bytes(disk, 0, &mut head).is_err() { return "unreadable"; }
    if &head[3..11] == b"EXFAT   " { return "exfat"; }
    if &head[3..11] == b"NTFS    " { return "ntfs"; }
    if &head[3..11] == b"-FVE-FS-" { return "bitlocker"; }
    if &head[..6] == b"LUKS\xba\xbe" { return "luks"; }
    if &head[..4] == b"XFSB" { return "xfs"; }
    if &head[4086..4096] == b"SWAPSPACE2" || &head[4086..4096] == b"SWAP-SPACE" { return "swap"; }
    if le16(&head, 1024 + 0x38) == 0xEF53 { return "ext"; }
    if le32(&head, 1024) == 0xF2F5_2010 { return "f2fs"; }
    if size >= 0x10000 + 4096 {
        let mut sb = [0u8; 512];
        if read_bytes(disk, 0x10000, &mut sb).is_ok() && &sb[0x40..0x48] == b"_BHRfS_M" { return "btrfs"; }
    }
    if head[510] == 0x55 && head[511] == 0xAA && crate::fat::looks_like_fat(&head[..512]) { return "fat"; }
    if head[510] == 0x55 && head[511] == 0xAA { return "boot-record"; }
    if fast::is_all_zero(&head) { return "zeros"; }
    "unknown"
}

/// ext2/3/4 feature words (compat, incompat, ro_compat) and the block size, when the
/// volume is one; for the log, so a refused mount says which feature refused it.
pub fn ext_features(disk: &mut dyn Disk) -> Option<(u32, u32, u32, u64)> {
    let mut sb = [0u8; 1024];
    read_bytes(disk, 1024, &mut sb).ok()?;
    if le16(&sb, 0x38) != 0xEF53 { return None; }
    Some((le32(&sb, 0x5C), le32(&sb, 0x60), le32(&sb, 0x64), 1024u64 << le32(&sb, 0x18).min(16)))
}

fn guid(b: &[u8]) -> String {
    format!("{:08x}-{:04x}-{:04x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        le32(b, 0), le16(b, 4), le16(b, 6), b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15])
}
/// Common GPT type GUIDs, for people reading the log.
fn guid_name(g: &str) -> &'static str {
    match g {
        "0fc63daf-8483-4772-8e79-3d69d8477de4" => "linux-data",
        "4f68bce3-e8cd-4db1-96e7-fbcaf984b709" => "linux-root-x86-64",
        "933ac7e1-2eb4-4f13-b844-0e14e2aef915" => "linux-home",
        "0657fd6d-a4ab-43c4-84e5-0933c84b4f4f" => "linux-swap",
        "e6d6d379-f507-44c2-a23c-238f2a3df928" => "linux-lvm",
        "ca7d7ccb-63ed-4c53-861c-1742536059cc" => "linux-luks",
        "c12a7328-f81f-11d2-ba4b-00a0c93ec93b" => "efi-system",
        "ebd0a0a2-b9e5-4433-87c0-68b6b72699c7" => "basic-data",
        "e3c9e316-0b5c-4db8-817d-f92df00215ae" => "ms-reserved",
        "de94bba4-06d1-4d40-a16a-bfd50179d6ac" => "windows-recovery",
        "21686148-6449-6e6f-744e-656564454649" => "bios-boot",
        _ => "other",
    }
}

/// One line per partition (or one for the whole disk), ready for the serial log.
pub fn describe(disk: &mut dyn Disk) -> Vec<String> {
    let mut out = Vec::new();
    let sectors = disk.sectors();
    let mut mbr = [0u8; SECTOR];
    if disk.read(0, &mut mbr).is_err() { out.push(String::from("table=unreadable")); return out; }
    let whole = sniff(disk);
    let signed = mbr[510] == 0x55 && mbr[511] == 0xAA;
    let protective = signed && (0..4).any(|i| mbr[446 + 16 * i + 4] == 0xEE);
    let mut parts: Vec<(u64, u64, String)> = Vec::new();
    let table;
    if protective {
        let mut head = [0u8; SECTOR];
        if disk.read(1, &mut head).is_err() || &head[..8] != b"EFI PART" {
            out.push(format!("table=gpt-protective-but-no-header whole={whole}"));
            return out;
        }
        let (entries_lba, count, size) = (le64(&head, 72), le32(&head, 80) as u64, le32(&head, 84) as u64);
        table = format!("gpt entries={count} entry_size={size} last_usable={}", le64(&head, 48));
        if (128..=4096).contains(&size) && count <= 1024 {
            let mut sector = [0u8; SECTOR];
            let mut loaded_sec: Option<u64> = None;
            for i in 0..count {
                let byte = i * size;
                let sec_idx = byte / SECTOR as u64;
                if loaded_sec != Some(sec_idx) {
                    let Some(lba) = entries_lba.checked_add(sec_idx) else { break };
                    if disk.read(lba, &mut sector).is_err() { break; }
                    loaded_sec = Some(sec_idx);
                }
                let at = (byte % SECTOR as u64) as usize;
                if at + 128 > SECTOR { continue; }
                let e = &sector[at..at + 128];
                if fast::is_all_zero(&e[..16]) { continue; }
                let g = guid(&e[..16]);
                let (first, last) = (le64(e, 32), le64(e, 40));
                let mut name = String::new();
                for k in 0..36 {
                    let c = le16(e, 56 + 2 * k);
                    if c == 0 { break; }
                    name.push(char::from_u32(c as u32).filter(|c| c.is_ascii_graphic()).unwrap_or('_'));
                }
                parts.push((first, last.saturating_sub(first).saturating_add(1), format!("type={g} ({}) name={name}", guid_name(&g))));
            }
        }
    } else if signed && whole != "fat" && whole != "exfat" && whole != "ntfs" {
        table = String::from("mbr");
        for i in 0..4 {
            let e = &mbr[446 + 16 * i..462 + 16 * i];
            let (kind, start, len) = (e[4], le32(e, 8) as u64, le32(e, 12) as u64);
            if kind == 0 || len == 0 { continue; }
            parts.push((start, len, format!("type=0x{kind:02x}")));
        }
    } else {
        table = String::from("none");
    }
    out.push(format!("table={table} sectors={sectors} whole={whole}"));
    for (n, (start, len, kind)) in parts.into_iter().enumerate() {
        let fits = start < sectors && start.saturating_add(len) <= sectors;
        let found = if fits { let mut s = Slice { disk: &mut *disk, start, len }; sniff(&mut s) } else { "past-disk-end" };
        let mut line = format!("part={n} start={start} len={len} {kind} found={found}");
        if fits {
            // Mounted through a shadow: a probe never changes the disk.
            let mut s = Slice { disk: &mut *disk, start, len };
            let mut shadow = crate::Shadow::default();
            match crate::probe(&mut crate::Shadowed::new(&mut s, &mut shadow)) { Ok(v) => line += &format!(" mounts={}", v.format().name()), Err(e) => line += &format!(" mount_error={e:?}") }
        }
        if found == "ext" {
            let mut s = Slice { disk: &mut *disk, start, len };
            if let Some((c, i, r, bs)) = ext_features(&mut s) { line += &format!(" compat={c:#x} incompat={i:#x} ro_compat={r:#x} block={bs}"); }
        }
        out.push(line);
    }
    out
}
