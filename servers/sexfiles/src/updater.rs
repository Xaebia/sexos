//! `update`: signed system updates into the slot that is not running, tried once
//! (see `sex_disk::update`). Files holds the disk, so it checks the signature, writes the
//! slot and keeps the boot menu's trial state: started when Files starts, passed when the
//! desktop's terminal first asks it for something.
use crate::backends::diskfs::DiskFs;
use crate::installer::{why, FileDev, RawDisk};
use alloc::format;
use alloc::string::String;
use sex_disk::gpt::Guid;
use sex_disk::update::{self, restate, State, System};
use sex_disk::{Error, SECTOR};
use sex_pdx::fs as w;
use sex_pdx::memory_region::{QUERY_VIEW, READ};
use sexfs::{Fs, Kind};

/// The release key this system was built with, if any.
fn release_key() -> Option<[u8; 32]> { update::unhex::<32>(env!("SEXOS_RELEASE_KEY_HEX").as_bytes()) }
fn hybrid_release_key() -> Option<alloc::vec::Vec<u8>> {
    let hex = env!("SEXOS_HYBRID_RELEASE_KEY_HEX");
    if hex.is_empty() { None } else { update::unhex_vec(hex.as_bytes()) }
}
fn ota_root_key() -> Option<[u8; 96]> { update::unhex::<96>(env!("SEXOS_OTA_ROOT_KEY_HEX").as_bytes()) }

/// What the boot loader said about where the kernel came from: the GUID it named, and the
/// raw record to search when its layout is not the one expected.
fn boot_facts() -> Option<&'static [u8]> {
    let view = sex_pdx::memory_region_view(w::BOOT_FACTS_SLOT, 0, 4096, QUERY_VIEW | READ).ok()?;
    Some(unsafe { core::slice::from_raw_parts(view.virtual_address as *const u8, 96) })
}
/// The system slot the running kernel came from, if it came from one.
fn booted_slot(sys: &System) -> Option<update::Slot> {
    let facts = boot_facts()?;
    (0..=facts.len() - 16).step_by(4).find_map(|at| {
        let g = Guid(facts[at..at + 16].try_into().ok()?);
        if g.is_zero() { None } else { sys.slot_of(g) }
    })
}

/// The installed system this one started from, its slot, and its menu state.
pub(crate) fn installed() -> Option<(RawDisk, System, update::Slot, State)> {
    let layout = DiskFs::diskfs_block_call(sex_pdx::BLOCK_LAYOUT, 0, 0, 0);
    if layout & 0xFF != sex_pdx::BLOCK_LAYOUT_STORE { return None; }
    let mut disk = RawDisk { sectors: layout >> 8 };
    let found = System::find(&mut disk);
    let slot = found.as_ref().ok().and_then(booted_slot);
    let st = found.as_ref().ok().map(|sys| sys.read_menu(&mut disk).and_then(|m| State::parse(&m)));
    let has_system = found.is_ok();
    let (Ok(sys), Some(slot), Some(Ok(st))) = (found, slot, st) else {
        sex_pdx::serial_record!("[files.update.installed] none system={} slot={:?}", has_system as u8, slot);
        return None;
    };
    Some((disk, sys, slot, st))
}

fn step(next: fn(&State, update::Slot) -> Option<State>, what: &str) {
    let Some((mut disk, sys, slot, st)) = installed() else { return };
    let Some(new) = next(&st, slot) else {
        sex_pdx::serial_record!("[files.update.{}] slot={:?} trial={:?} version={} unchanged=1", what, slot, st.trial, st.version);
        return;
    };
    let ok = sys.read_menu(&mut disk).and_then(|m| restate(&m, &new)).and_then(|m| sys.write_menu(&mut disk, &m)).is_ok()
        && DiskFs::diskfs_block_sync() == 0;
    sex_pdx::serial_record!("[files.update.{}] slot={:?} trial={:?} version={} default_entry={} ok={}", what, slot, new.trial, new.version, new.default_entry(), ok as u8);
    if what == "healthy" && ok && (new.version != st.version || st.trial != update::Trial::None) {
        crate::fs_service::clear_bin_overrides();
    }
}

/// Tatami's Updates and About pages (`sex_pdx::facts`): the running slot and its menu
/// state, read only; `slot=none` when this system was not started from an installed one.
pub fn facts(out: &mut String) {
    use core::fmt::Write;
    let Some((_, _, slot, st)) = installed() else { out.push_str("slot=none\n"); return };
    let trial = match st.trial { update::Trial::None => "none", update::Trial::Pending => "pending", update::Trial::Started => "started", update::Trial::Failed => "failed" };
    let _ = write!(out, "slot={}\nversion={}\ncandidate={}\ntrial={}\nother={}\n", if slot == update::Slot::A { "a" } else { "b" }, st.version, st.candidate, trial, (st.prev != 0) as u8);
}
pub fn has_release_key() -> bool {
    ota_root_key().is_some() || hybrid_release_key().is_some() || release_key().is_some()
}

/// Files has started in the system slot `booted` names.
pub fn on_start() { step(State::on_start, "start"); }

/// Says, inside every image that carries this Files, the newest disk format it reads.
/// An update scans the new image for it and refuses one that cannot read this disk
/// (an image without it reads format 1 at most). Keep the digit equal to
/// `sexfs::READS_UP_TO`.
#[used]
static READS_MARK: [u8; 20] = *b"sexos.sexfs.reads=2\n";
const _: () = assert!(sexfs::READS_UP_TO == 2 && READS_MARK[18] == b'0' + 2);
const READS_NEEDLE: &[u8] = b"sexos.sexfs.reads=";

/// The newest disk format the image `id` (`size` bytes) reads, from its `READS_MARK`.
fn image_reads(fs: &mut Fs<'static, crate::fs_service::Disk>, id: u64, size: u64) -> Result<u32, sexfs::Error> {
    const CHUNK: usize = 64 * 1024;
    let keep = READS_NEEDLE.len();
    let mut buf = alloc::vec![0u8; CHUNK + keep + 1];
    let (mut best, mut off, mut carry) = (1u32, 0u64, 0usize);
    while off < size {
        let n = fs.read(id, off, &mut buf[carry..carry + CHUNK])?;
        if n == 0 { break; }
        let end = carry + n;
        let mut i = 0;
        while i + keep < end {
            if &buf[i..i + keep] == READS_NEEDLE && buf[i + keep].is_ascii_digit() {
                best = best.max((buf[i + keep] - b'0') as u32);
            }
            i += 1;
        }
        let tail = end.min(keep);
        buf.copy_within(end - tail..end, 0);
        carry = tail;
        off += n as u64;
    }
    Ok(best)
}

/// Whether the data disk mounted: 0 not tried yet, 1 readable, 2 not readable.
static DISK: core::sync::atomic::AtomicU8 = core::sync::atomic::AtomicU8::new(0);
/// Files tried the data disk (`fs_service::bring_up`).
pub fn disk_readable(ok: bool) { core::hint::black_box(&READS_MARK); DISK.store(if ok { 1 } else { 2 }, core::sync::atomic::Ordering::Relaxed); }

/// The desktop works: once per run. A trial passes only once the data disk is known to
/// mount; a system that cannot read it fails its trial, so the next start goes back.
pub fn on_healthy() {
    static mut DONE: bool = false;
    if unsafe { DONE } { return; }
    match DISK.load(core::sync::atomic::Ordering::Relaxed) {
        0 => {}
        1 => { unsafe { DONE = true; } step(State::on_healthy, "healthy"); }
        _ => {
            unsafe { DONE = true; }
            sex_pdx::serial_record!("[files.update.unreadable] disk=unreadable trial=fails");
            step(State::on_unreadable, "unreadable");
        }
    }
}

fn read_file(fs: &mut Fs<'static, crate::fs_service::Disk>, path: &[u8], max: usize) -> Result<alloc::vec::Vec<u8>, sexfs::Error> {
    let st = fs.open(path)?;
    if st.kind == Kind::Dir { return Err(sexfs::Error::IsDir); }
    if st.size as usize > max { return Err(sexfs::Error::TooBig); }
    let mut buf = alloc::vec![0u8; st.size as usize];
    let n = fs.read(st.id, 0, &mut buf)?;
    buf.truncate(n);
    Ok(buf)
}

/// The installed system on the internal disk even when booted from live USB/ISO,
/// using `st.current` from `LIMINE.CFG` so recovery `update` can upgrade the inactive slot
/// (and migrate a legacy 16 KiB `LIMINE.CFG` to 64 KiB) without wiping the 97 GiB store.
fn installed_for_update() -> Option<(RawDisk, System, update::Slot, State)> {
    if let Some(found) = installed() {
        return Some(found);
    }
    let layout = DiskFs::diskfs_block_call(sex_pdx::BLOCK_LAYOUT, 0, 0, 0);
    if layout & 0xFF != sex_pdx::BLOCK_LAYOUT_STORE { return None; }
    let mut disk = RawDisk { sectors: layout >> 8 };
    let sys = System::find(&mut disk).ok()?;
    let menu = sys.read_menu(&mut disk).ok()?;
    let st = State::parse(&menu).ok()?;
    sex_pdx::serial_record!("[files.update.recovery] live-iso targeting installed slot={:?} version={}", st.current.other(), st.version);
    Some((disk, sys, st.current, st))
}

/// Why an update failed, in the update's terms (the installer's words for the same
/// errors talk about partitions to shrink, which an update never asks for).
fn update_why(e: Error) -> &'static str {
    match e {
        Error::NoSpace => "There is no room for it: the image is larger than the system slot, the new boot menu is over 64 KiB, or the EFI system partition has no free run for the menu.",
        Error::BadSignature => "The image is not the one the signed index describes (its checksum differs).",
        Error::Io => "A disk error stopped the update, or the slot read back differently from the image.",
        Error::NotFound => "The boot menu has no entry for the running system, or the image has no limine.cfg.",
        Error::Unsupported => "The running system is not in either system slot.",
        _ => why(e),
    }
}

/// `UPDATE` with this path prefix, then a boot menu entry's title: start that entry on the
/// next start only (Spindle `boot once TITLE`, e.g. the NVIDIA test entry over the tether).
pub const ONCE: &[u8] = b"once\0";

/// `UPDATE` with this path prefix, then a store path: copy that firmware file onto the EFI
/// system partition, where boot entries load it with `boot:///EFI/SEXOS/NAME` (Spindle
/// `firmware nvidia [PATH]`). Only known packs, by their header: today the NVIDIA GSP pack.
pub const ESP_FIRMWARE: &[u8] = b"espfw\0";

/// `UPDATE` with this exact path: safely roll back the default boot entry to the previous
/// system slot (`prev`) after verifying the sibling slot and its `sexfs` compatibility.
pub const ROLLBACK: &[u8] = b"rollback";

fn esp_has(disk: &mut RawDisk, sys: &System, path: &str) -> bool {
    let Ok(mut win) = sex_disk::Window::new(disk, sys.esp.first, sys.esp.sectors) else { return false };
    let Ok(f) = sex_disk::fat::Fat::open(&mut win) else { return false };
    f.find(&mut win, path).is_ok_and(|e| !e.is_dir)
}

/// The ESP file name a firmware pack goes to, from its first bytes.
fn esp_name(head: &[u8]) -> Option<&'static str> {
    let files = |at: usize| head.get(at..at + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).unwrap_or(0);
    match head.get(..7) {
        Some(m) if m == b"SEXNVFW" && files(8) > 0 => Some(sex_pdx::nvidia_gpu::FIRMWARE_MODULE),
        _ => None,
    }
}

fn esp_firmware(fs: &mut Fs<'static, crate::fs_service::Disk>, path: &[u8]) -> (u8, String) {
    let Some((mut disk, sys, _, _)) = installed() else {
        return (w::DENIED, String::from("Not copied: this system was not started from a grafted slot.\n"));
    };
    let st = match fs.open(path) { Ok(s) if s.kind != Kind::Dir => s, _ => return (w::DENIED, String::from("Not copied: the firmware file is not in the store (fetch it first).\n")) };
    let mut head = [0u8; 16];
    if fs.read(st.id, 0, &mut head).ok() != Some(16) { return (w::DENIED, String::from("Not copied: the file could not be read.\n")); }
    let Some(name) = esp_name(&head) else { return (w::DENIED, String::from("Not copied: not a firmware pack SexOS knows (or an empty one).\n")) };
    let dest = format!("{}/{}", sex_disk::install::ESP_FIRMWARE_DIR, name);
    let (id, size) = (st.id, st.size);
    let result = (|| {
        let mut win = sex_disk::Window::new(&mut disk, sys.esp.first, sys.esp.sectors)?;
        let f = sex_disk::fat::Fat::open(&mut win)?;
        f.mkdir_p(&mut win, sex_disk::install::ESP_FIRMWARE_DIR)?;
        f.write_file_with(&mut win, &dest, size, &mut |off, b| match fs.read(id, off, b) {
            Ok(n) if n == b.len() => Ok(()),
            _ => Err(Error::Io),
        })
    })();
    let synced = DiskFs::diskfs_block_sync() == 0;
    sex_pdx::serial_record!("[files.update.esp_firmware] dest={} bytes={} ok={}", dest, size, (result.is_ok() && synced) as u8);
    match result {
        Ok(_) if synced => (w::OK, format!("Firmware copied to {} on the EFI system partition ({} MiB).\n", dest, size >> 20)),
        Ok(_) => (w::DENIED, String::from("Not copied: the disk did not confirm the write.\n")),
        Err(Error::NoSpace) => (w::DENIED, format!("Not copied: the EFI system partition has no free {} MiB run for {}.\n", (size >> 20) + 1, dest)),
        Err(e) => (w::DENIED, format!("Not copied: {}\n", why(e))),
    }
}

/// Points the menu's default at `title` for one start; Files' own start puts it back.
fn boot_once(title: &[u8]) -> (u8, String) {
    let Ok(title) = core::str::from_utf8(title) else { return (w::DENIED, String::from("Not changed: the entry name is not text.\n")) };
    let Some((mut disk, sys, slot, st)) = installed() else {
        return (w::DENIED, String::from("Not changed: this system was not started from a grafted slot.\n"));
    };
    let Ok(menu) = sys.read_menu(&mut disk) else { return (w::DENIED, String::from("Not changed: the boot menu could not be read.\n")) };
    let Some(entry) = update::entry_number(&menu, title) else {
        return (w::DENIED, format!("Not changed: the boot menu has no entry called \"{}\".\n", title.trim()));
    };
    // Limine stops at an entry whose ESP files are missing, and Files would never start to
    // put the default back: refuse it here.
    let missing: alloc::vec::Vec<String> = update::esp_files(&menu, entry).into_iter().filter(|p| !esp_has(&mut disk, &sys, p)).collect();
    if let Some(p) = missing.first() {
        return (w::DENIED, format!("Not changed: \"{}\" needs {} on the EFI system partition, which is missing. For the NVIDIA entry run `firmware nvidia` first.\n", title.trim(), p));
    }
    let Some(new) = st.boot_once(entry) else {
        return (w::DENIED, String::from("Not changed: an update is on trial; let it pass first.\n"));
    };
    let ok = restate(&menu, &new).and_then(|m| sys.write_menu(&mut disk, &m)).is_ok() && DiskFs::diskfs_block_sync() == 0;
    sex_pdx::serial_record!("[files.update.once] slot={:?} entry={} title={} ok={}", slot, entry, title.trim(), ok as u8);
    if !ok { return (w::DENIED, String::from("Not changed: the boot menu could not be written.\n")); }
    (w::OK, format!("The next start runs \"{}\" (entry {}) once; the one after is the usual one. Restart to use it.\n", title.trim(), entry))
}

fn rollback_cmd(disk_version: Option<u32>) -> (u8, String) {
    let Some((mut disk, sys, _slot, st)) = installed_for_update() else {
        return (w::DENIED, String::from("Not rolled back: no grafted SexOS system was found on this disk.\n"));
    };
    let result = update::rollback(&mut disk, &sys, disk_version);
    let synced = result.is_ok() && DiskFs::diskfs_block_sync() == 0;
    match result {
        Ok(target) if synced => {
            sex_pdx::serial_record!("[files.update.rollback] target={:?} from_trial={:?} version={} prev={} ok=1", target, st.trial, st.version, st.prev);
            (w::OK, format!("Rolled back default boot to system slot {:?} (entry {}). Restart to boot the previous system.\n", target, st.prev))
        }
        Ok(_) => {
            sex_pdx::serial_record!("[files.update.rollback] sync_failed=1");
            (w::DENIED, String::from("Not rolled back: the disk did not confirm the write.\n"))
        }
        Err(e) => {
            sex_pdx::serial_record!("[files.update.rollback] refused={:?}", e);
            let msg = match e {
                Error::NotFound => "Not rolled back: no valid previous system slot or menu entry was found.\n",
                Error::Corrupt => "Not rolled back: the previous system slot is damaged or unreadable.\n",
                Error::Unsupported => "Not rolled back: the previous system slot cannot read this disk's sexfs format.\n",
                _ => update_why(e),
            };
            (w::DENIED, if msg.ends_with('\n') { String::from(msg) } else { format!("Not rolled back: {msg}\n") })
        }
    }
}

/// Checks an update, and with an image writes it. `paths` holds the index, signature and
/// image file paths, separated by NUL; without the image it only says whether the index
/// is good and newer. Writes a report into `out`; returns the reply status (OK: go on,
/// EXISTS: nothing newer, DENIED: refused) and the report's length.
pub fn run(fs: Option<&mut Fs<'static, crate::fs_service::Disk>>, paths: &[u8], out: &mut [u8]) -> Result<(u8, u32), sexfs::Error> {
    let mut text = String::new();
    let finish = |status: u8, text: String, out: &mut [u8]| { let n = text.len().min(out.len()); out[..n].copy_from_slice(&text.as_bytes()[..n]); Ok((status, n as u32)) };
    if paths == ROLLBACK || paths.starts_with(b"rollback\0") {
        let (status, report) = rollback_cmd(fs.as_ref().map(|f| f.version()));
        return finish(status, report, out);
    }
    if let Some(title) = paths.strip_prefix(ONCE) {
        let (status, report) = boot_once(title);
        return finish(status, report, out);
    }
    let Some(fs) = fs else { return Err(sexfs::Error::Io); };
    if let Some(path) = paths.strip_prefix(ESP_FIRMWARE) {
        let (status, report) = esp_firmware(fs, path);
        return finish(status, report, out);
    }
    let mut parts = paths.split(|b| *b == 0);
    let (Some(index_path), Some(sig_path)) = (parts.next(), parts.next()) else { return Err(sexfs::Error::Name) };
    let image_path = parts.next().unwrap_or(&[]);
    let index_bytes = read_file(fs, index_path, 4096)?;
    // Verification order:
    // 1. Pinned offline SLH-DSA root key (`SEXOS_OTA_ROOT_KEY` / `keys/root.pub`): verify
    //    that the root signed `/sexos-update.hpub` via `/sexos-update.delegation`, then
    //    verify `/sexos-update.hsig` over the index. Allows release key rotation/revocation.
    // 2. Pinned hybrid release key (`SEXOS_HYBRID_RELEASE_KEY` / `keys/release-hybrid.pub`).
    // 3. Pinned legacy Ed25519 release key (`SEXOS_RELEASE_KEY` / `keys/release.pub`).
    // 4. No pinned key: REFUSE ("Not updated"), matching master. Unsigned updates are ONLY
    //    compiled in when `SEXOS_ALLOW_UNSIGNED_UPDATES=1` is explicitly set for test builds.
    let index = if let Some(root) = ota_root_key() {
        let hpub = read_file(fs, b"/sexos-update.hpub", 8 * 1024)?;
        let delegation = read_file(fs, b"/sexos-update.delegation", 128 * 1024)?;
        let hsig = read_file(fs, b"/sexos-update.hsig", 12 * 1024)?;
        match update::verify_root_delegated_index(&index_bytes, &hsig, &hpub, &delegation, &root) {
            Ok(i) => {
                sex_pdx::serial_record!("[files.update.verified] mode=root_delegated_slhdsa_mldsa87 version={}", i.version);
                i
            }
            Err(e) => {
                sex_pdx::serial_record!("[files.update.refused] mode=root_delegated error={:?}", e);
                text.push_str("Not updated. "); text.push_str(why(e)); text.push('\n');
                return finish(w::DENIED, text, out);
            }
        }
    } else if let Some(hkey) = hybrid_release_key() {
        let hsig = read_file(fs, b"/sexos-update.hsig", 12 * 1024)?;
        match update::verify_hybrid_index(&index_bytes, &hsig, &hkey) {
            Ok(i) => {
                sex_pdx::serial_record!("[files.update.verified] mode=hybrid_ed25519_mldsa87 version={}", i.version);
                i
            }
            Err(e) => {
                sex_pdx::serial_record!("[files.update.refused] mode=hybrid error={:?}", e);
                text.push_str("Not updated. "); text.push_str(why(e)); text.push('\n');
                return finish(w::DENIED, text, out);
            }
        }
    } else if let Some(key) = release_key() {
        let sig = read_file(fs, sig_path, 512)?;
        match update::verify_index(&index_bytes, &sig, &key) {
            Ok(i) => {
                sex_pdx::serial_record!("[files.update.verified] mode=legacy_ed25519 version={}", i.version);
                i
            }
            Err(e) => {
                sex_pdx::serial_record!("[files.update.refused] error={:?}", e);
                text.push_str("Not updated. "); text.push_str(why(e)); text.push('\n');
                return finish(w::DENIED, text, out);
            }
        }
    } else {
        #[cfg(sexos_allow_unsigned_updates)]
        {
            match update::Index::parse(&index_bytes) {
                Ok(i) => {
                    sex_pdx::serial_record!("[files.update.unsigned] test_build_opt_in=1 version={}", i.version);
                    text.push_str("WARNING: unsigned test-build update (SEXOS_ALLOW_UNSIGNED_UPDATES=1).\n");
                    i
                }
                Err(e) => {
                    sex_pdx::serial_record!("[files.update.refused] error={:?}", e);
                    text.push_str("Not updated. "); text.push_str(why(e)); text.push('\n');
                    return finish(w::DENIED, text, out);
                }
            }
        }
        #[cfg(not(sexos_allow_unsigned_updates))]
        {
            sex_pdx::serial_record!("[files.update.refused] reason=no_release_key");
            text.push_str("Not updated. This build has no release key, so it takes no updates.\n");
            return finish(w::DENIED, text, out);
        }
    };
    let Some((mut disk, sys, slot, st)) = installed_for_update() else {
        text.push_str("Not updated. No grafted SexOS system was found on this disk.\n");
        return finish(w::DENIED, text, out);
    };
    if index.version <= st.version {
        sex_pdx::serial_record!("[files.update.current] version={} offered={}", st.version, index.version);
        text.push_str(&format!("Up to date: the newest release is version {}, and this system is version {}.\n", index.version, st.version));
        return finish(w::EXISTS, text, out);
    }
    if st.trial == update::Trial::Pending {
        text.push_str("Not updated. "); text.push_str(why(sex_disk::Error::Pending)); text.push('\n');
        return finish(w::DENIED, text, out);
    }
    if image_path.is_empty() {
        sex_pdx::serial_record!("[files.update.available] version={} from={} bytes={}", index.version, st.version, index.bytes);
        text.push_str(&format!("Version {} is available (the boot menu records version {} as accepted): {} MiB to download.\n", index.version, st.version, index.bytes >> 20));
        return finish(w::OK, text, out);
    }
    let image = fs.open(image_path)?;
    if image.kind == Kind::Dir { return Err(sexfs::Error::IsDir); }
    // A download cut short is not a bad signature: say so, with how much arrived.
    if image.size < index.bytes {
        sex_pdx::serial_record!("[files.update.truncated] got={} want={} version={}", image.size, index.bytes, index.version);
        text.push_str(&format!("Not updated. The image download is incomplete: {} of {} bytes arrived. Run update again; nothing was written.\n", image.size, index.bytes));
        return finish(w::DENIED, text, out);
    }
    // An image that cannot read this disk's format would start with none of the person's
    // files or settings (and could not even change the boot menu back): refuse it.
    let disk_format = fs.version();
    let reads = image_reads(fs, image.id, index.bytes)?;
    if reads < disk_format {
        sex_pdx::serial_record!("[files.update.incompatible] disk_format={} image_reads={} version={}", disk_format, reads, index.version);
        text.push_str(&format!("Not updated. Version {} cannot read this disk (its files are format {}, that system reads up to format {}), so it would start without your files and settings. Nothing was written.\n", index.version, disk_format, reads));
        return finish(w::DENIED, text, out);
    }
    sex_pdx::serial_record!("[files.update.plan] running={:?} target={:?} version={} from={} bytes={}", slot, slot.other(), index.version, st.version, index.bytes);
    let mut last_step: &'static str = "starting";
    let mut progress = |s: &str| {
        sex_pdx::serial_record!("[files.update.step] {}", s);
        last_step = match s { "checking the image" => "checking the image", "writing the other system slot" => "writing the other system slot", "reading the slot back" => "reading the slot back", "pointing the boot menu at it" => "pointing the boot menu at it", _ => "updating" };
    };
    let booted = sys.slot(slot).1;
    let result = update::apply(&mut disk, &sys, booted, &index, &mut FileDev { fs, id: image.id, sectors: image.size / SECTOR as u64 }, &mut progress)
        .and_then(|s| if DiskFs::diskfs_block_sync() == 0 { Ok(s) } else { Err(Error::Io) });
    match result {
        Ok(target) => {
            crate::fs_service::image_cache::clear();
            sex_pdx::serial_record!("[files.update.done] slot={:?} version={}", target, index.version);
            text.push_str(&format!("Version {} is in system slot {:?}. Reboot to try it: if it does not reach the desktop, the next start goes back to this system.\n", index.version, target));
            finish(w::OK, text, out)
        }
        Err(e) => {
            sex_pdx::serial_record!("[files.update.failed] error={:?} step={}", e, last_step);
            text.push_str(&format!("Not updated (while {}). ", last_step)); text.push_str(update_why(e));
            text.push_str(" The boot menu was not changed, so this system still starts.\n");
            finish(w::DENIED, text, out)
        }
    }
}
