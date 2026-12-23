//! `update`: signed system updates into the slot that is not running, with
//! pre-Files early-boot counting (`sexdrive`), Patchwork `DeltaChunkPlan` staging
//! (falling back safely to full image when the active slot hash differs),
//! M-of-N hybrid PQ (`Ed25519 + SLH-DSA / ML-DSA-87`) verification, monotonic
//! `security_epoch` anti-rollback, `SlotHealthController` tracking, and
//! `NVGSP.PAK` / `/programs` bundle consistency checks.
use crate::backends::diskfs::DiskFs;
use crate::installer::{why, FileDev, RawDisk};
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use patchwork::ota_delta_server::DeltaChunkPlan;
use sex_disk::update::{self, restate, State, System};
use sex_disk::{BlockDev, Error, SECTOR};
use sex_pdx::fs as w;
use sex_pdx::memory_region::{QUERY_VIEW, READ};
use sexfs::{Fs, Kind};
use sha2::{Digest, Sha256};

/// The release key this system was built with, if any.
fn release_key() -> Option<[u8; 32]> { update::unhex::<32>(env!("SEXOS_RELEASE_KEY_HEX").as_bytes()) }
fn hybrid_release_key() -> Option<Vec<u8>> {
    let hex = env!("SEXOS_HYBRID_RELEASE_KEY_HEX");
    if hex.is_empty() { None } else { update::unhex_vec(hex.as_bytes()) }
}
fn ota_root_key() -> Option<[u8; 96]> { update::unhex::<96>(env!("SEXOS_OTA_ROOT_KEY_HEX").as_bytes()) }
fn ota_threshold() -> usize {
    env!("SEXOS_OTA_THRESHOLD").parse::<usize>().ok().filter(|&n| n >= 1).unwrap_or(1)
}
fn ota_channel() -> Option<&'static str> {
    let ch = env!("SEXOS_OTA_CHANNEL");
    if ch.is_empty() { None } else { Some(ch) }
}
fn revoked_keys() -> Vec<&'static str> {
    env!("SEXOS_OTA_REVOKED_KEYS")
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect()
}

/// What the boot loader said about where the kernel came from.
fn boot_facts() -> Option<&'static [u8]> {
    let view = sex_pdx::memory_region_view(w::BOOT_FACTS_SLOT, 0, 4096, QUERY_VIEW | READ).ok()?;
    Some(unsafe { core::slice::from_raw_parts(view.virtual_address as *const u8, 96) })
}

/// The system slot the running kernel came from, if it came from one.
fn booted_slot(sys: &System) -> Option<update::Slot> {
    let facts = boot_facts()?;
    update::slot_from_boot_facts(sys, facts)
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

/// How long an updated system has to reach a working desktop before it is given up on.
const TRIAL_WATCH_SECS: u64 = 300;

fn step(next: fn(&State, update::Slot) -> Option<State>, what: &str) {
    let Some((mut disk, sys, slot, st)) = installed() else { return };
    let Some(new) = next(&st, slot) else {
        sex_pdx::serial_record!("[files.update.{}] slot={:?} trial={:?} version={} unchanged=1", what, slot, st.trial, st.version);
        return;
    };
    let ok = sys.read_menu(&mut disk).and_then(|m| restate(&m, &new)).and_then(|m| sys.write_menu(&mut disk, &m)).is_ok()
        && DiskFs::diskfs_block_sync() == 0;
    let health = new.to_slot_health([0u8; 32]);
    sex_pdx::serial_record!(
        "[files.update.{}] slot={:?} trial={:?} version={} epoch={} default_entry={} health_active={} ok={}",
        what, slot, new.trial, new.version, new.effective_epoch(), new.default_entry(), health.active_slot().as_str(), ok as u8
    );
    // A trial that starts gets a kernel watchdog: no healthy mark in TRIAL_WATCH_SECS and the
    // machine restarts into the previous system (the menu already points there).
    if what == "start" && ok && new.trial == update::Trial::Started {
        let armed = sex_pdx::power::trial_watch(TRIAL_WATCH_SECS);
        sex_pdx::serial_record!("[files.update.trial_watch] armed={} seconds={}", (armed == sex_pdx::power::OK) as u8, TRIAL_WATCH_SECS);
    }
    if what == "healthy" && ok && new.trial == update::Trial::None && st.trial != update::Trial::None {
        sex_pdx::power::trial_watch(0);
    }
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
    let _ = write!(
        out,
        "slot={}\nversion={}\nepoch={}\ncandidate={}\ntrial={}\nattempts={}\nother={}\nthreshold={}\n",
        if slot == update::Slot::A { "a" } else { "b" },
        st.version,
        st.effective_epoch(),
        st.candidate,
        trial,
        st.attempts,
        (st.prev != 0) as u8,
        ota_threshold()
    );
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

fn scan_reads_mark(chunk: &[u8], best: &mut u32) {
    let keep = READS_NEEDLE.len();
    let mut i = 0;
    while i + keep < chunk.len() {
        if &chunk[i..i + keep] == READS_NEEDLE && chunk[i + keep].is_ascii_digit() {
            *best = (*best).max((chunk[i + keep] - b'0') as u32);
        }
        i += 1;
    }
}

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
        scan_reads_mark(&buf[..end], &mut best);
        let tail = end.min(keep);
        buf.copy_within(end - tail..end, 0);
        carry = tail;
        off += n as u64;
    }
    Ok(best)
}

/// Same `READS_MARK` scan directly over a reconstructed slot on `BlockDev`.
fn blockdev_reads(dev: &mut dyn BlockDev, first_lba: u64, size: u64) -> Result<u32, Error> {
    const SECS: usize = 128;
    const BYTES: usize = SECS * SECTOR;
    let keep = READS_NEEDLE.len();
    let mut buf = alloc::vec![0u8; BYTES + keep + 1];
    let (mut best, mut done, mut carry) = (1u32, 0u64, 0usize);
    let sectors = size / SECTOR as u64;
    while done < sectors {
        let n_sec = (sectors - done).min(SECS as u64) as usize;
        let n = n_sec * SECTOR;
        dev.read(first_lba + done, &mut buf[carry..carry + n])?;
        let end = carry + n;
        scan_reads_mark(&buf[..end], &mut best);
        let tail = end.min(keep);
        buf.copy_within(end - tail..end, 0);
        carry = tail;
        done += n_sec as u64;
    }
    Ok(best)
}

/// Whether the data disk mounted: 0 not tried yet, 1 readable, 2 not readable.
static DISK: core::sync::atomic::AtomicU8 = core::sync::atomic::AtomicU8::new(0);
/// Files tried the data disk (`fs_service::bring_up`).
pub fn disk_readable(ok: bool) { core::hint::black_box(&READS_MARK); DISK.store(if ok { 1 } else { 2 }, core::sync::atomic::Ordering::Relaxed); }

/// The desktop works: once per run. A trial passes only once BOTH the data disk
/// (`/store` `sexfs`) is mounted readable AND desktop/Tether confirmation arrives
/// (Spindle's first request or Tether's explicit `CONFIRM` call). A system that cannot
/// read `/store` fails its trial, so the next start goes back. If Tether never starts
/// on a non-trial, upgraded, or fallback boot, no attempts are consumed.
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

/// Explicit Tether health confirmation (`w::UPDATE` `"confirm"`): promotes an active trial
/// only when `/store` mounted cleanly, using `State::confirm_boot_healthy` / `on_healthy_with_epoch`.
pub fn confirm_healthy() -> (u8, String) {
    if DISK.load(core::sync::atomic::Ordering::Relaxed) != 1 {
        return (w::DENIED, String::from("Not confirmed: the data store is not readable.\n"));
    }
    let Some((_, _, slot, st)) = installed() else {
        return (w::DENIED, String::from("Not confirmed: this system was not started from a grafted slot.\n"));
    };
    on_healthy();
    match st.confirm_boot_healthy(slot, st.candidate) {
        Some(next) => (
            w::OK,
            format!("Confirmed boot healthy on slot {:?} (version {} epoch {}).\n", slot, next.version, next.effective_epoch()),
        ),
        None => (
            w::OK,
            format!("Slot {:?} is already healthy (version {} epoch {}).\n", slot, st.version, st.effective_epoch()),
        ),
    }
}

fn read_file(fs: &mut Fs<'static, crate::fs_service::Disk>, path: &[u8], max: usize) -> Result<Vec<u8>, sexfs::Error> {
    let st = fs.open(path)?;
    if st.kind == Kind::Dir { return Err(sexfs::Error::IsDir); }
    if st.size as usize > max { return Err(sexfs::Error::TooBig); }
    let mut buf = alloc::vec![0u8; st.size as usize];
    let n = fs.read(st.id, 0, &mut buf)?;
    buf.truncate(n);
    Ok(buf)
}

fn read_optional(fs: &mut Fs<'static, crate::fs_service::Disk>, path: &[u8], max: usize) -> Option<Vec<u8>> {
    read_file(fs, path, max).ok()
}

/// Resolves `filename` in the same directory as `index_path` (e.g. `/data/tatami/ota/sexos-update.txt`
/// -> `/data/tatami/ota/sexos-update.hsig`).
fn sibling_path(index_path: &[u8], filename: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(index_path.len() + filename.len() + 2);
    if let Some(pos) = index_path.iter().rposition(|&b| b == b'/') {
        out.extend_from_slice(&index_path[..=pos]);
    } else {
        out.push(b'/');
    }
    out.extend_from_slice(filename);
    out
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

fn update_why(e: Error) -> &'static str {
    match e {
        Error::NoSpace => "There is no room for it: the image is larger than the system slot, the new boot menu is over 64 KiB, or the EFI system partition has no free run for the menu.",
        Error::BadSignature => "The image is not the one the signed index describes (its checksum or signature differs).",
        Error::Io => "A disk error stopped the update, or the slot read back differently from the image.",
        Error::NotFound => "The boot menu has no entry for the running system, or the image has no limine.cfg.",
        Error::Unsupported => "The running system is not in either system slot.",
        Error::DeltaBaseMismatch => "The running system slot does not match the delta base image.",
        Error::BundleInconsistent => "The staged update bundle is missing required firmware or /programs files.",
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

/// `UPDATE` command from system Tether confirming the running trial slot is healthy.
pub const CONFIRM: &[u8] = b"confirm\0";

/// `UPDATE` command `"decline"` (Spindle `update decline`): turns down a staged update
/// before it starts, so the next start stays on this system (`State::decline`). The x17
/// update loop uses it for the "update fails" half of its cycles.
pub const DECLINE: &[u8] = b"decline\0";

fn decline() -> (u8, String) {
    let Some((mut disk, sys, slot, st)) = installed() else {
        return (w::DENIED, String::from("Not declined: this system was not started from a grafted slot.\n"));
    };
    let Some(new) = st.decline(slot) else {
        return (w::DENIED, String::from("Not declined: no update is waiting for its first start.\n"));
    };
    let ok = sys.read_menu(&mut disk).and_then(|m| restate(&m, &new)).and_then(|m| sys.write_menu(&mut disk, &m)).is_ok()
        && DiskFs::diskfs_block_sync() == 0;
    sex_pdx::serial_record!(
        "[files.update.declined] slot={:?} trial={:?} version={} candidate={} default_entry={} ok={}",
        slot, new.trial, new.version, new.candidate, new.default_entry(), ok as u8
    );
    if !ok { return (w::DENIED, String::from("Not declined: the boot menu could not be written.\n")); }
    (w::OK, format!("Declined version {}: the next start stays on version {}.\n", new.candidate, new.version))
}

fn esp_has(disk: &mut RawDisk, sys: &System, path: &str) -> bool {
    let Ok(mut win) = sex_disk::Window::new(disk, sys.esp.first, sys.esp.sectors) else { return false };
    let Ok(f) = sex_disk::fat::Fat::open(&mut win) else { return false };
    f.find(&mut win, path).is_ok_and(|e| !e.is_dir)
}

/// The ESP file name a firmware pack goes to, from its first bytes.
fn esp_name(head: &[u8]) -> Option<&'static str> {
    if update::valid_nvgsp_header(head) {
        Some(sex_pdx::nvidia_gpu::FIRMWARE_MODULE)
    } else {
        None
    }
}

fn copy_esp_firmware_from_fs(
    fs: &mut Fs<'static, crate::fs_service::Disk>,
    disk: &mut RawDisk,
    sys: &System,
    path: &[u8],
) -> Result<u64, (u8, String)> {
    let st = fs.open(path).ok().filter(|s| s.kind != Kind::Dir).ok_or_else(|| {
        (w::DENIED, String::from("Not copied: the firmware file is not in the store (fetch it first).\n"))
    })?;
    let mut head = [0u8; 16];
    if fs.read(st.id, 0, &mut head).ok() != Some(16) {
        return Err((w::DENIED, String::from("Not copied: the file could not be read.\n")));
    }
    let Some(name) = esp_name(&head) else {
        return Err((w::DENIED, String::from("Not copied: not a firmware pack SexOS knows (or an empty one).\n")));
    };
    let dest = format!("{}/{}", sex_disk::install::ESP_FIRMWARE_DIR, name);
    let (id, size) = (st.id, st.size);
    let result = (|| {
        let mut win = sex_disk::Window::new(disk, sys.esp.first, sys.esp.sectors)?;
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
        Ok(_) if synced => Ok(size),
        Ok(_) => Err((w::DENIED, String::from("Not copied: the disk did not confirm the write.\n"))),
        Err(Error::NoSpace) => Err((w::DENIED, format!("Not copied: the EFI system partition has no free {} MiB run for {}.\n", (size >> 20) + 1, dest))),
        Err(e) => Err((w::DENIED, format!("Not copied: {}\n", why(e)))),
    }
}

fn commit_esp_firmware_bytes(
    disk: &mut RawDisk,
    sys: &System,
    nv_bytes: &[u8],
) -> Result<(), Error> {
    let Some(name) = esp_name(nv_bytes) else {
        return Err(Error::BundleInconsistent);
    };
    let dest = format!("{}/{}", sex_disk::install::ESP_FIRMWARE_DIR, name);
    let mut win = sex_disk::Window::new(disk, sys.esp.first, sys.esp.sectors)?;
    let f = sex_disk::fat::Fat::open(&mut win)?;
    f.mkdir_p(&mut win, sex_disk::install::ESP_FIRMWARE_DIR)?;
    f.write_file(&mut win, &dest, nv_bytes)?;
    if DiskFs::diskfs_block_sync() != 0 {
        return Err(Error::Io);
    }
    sex_pdx::serial_record!("[files.update.esp_firmware] dest={} bytes={} ok=1", dest, nv_bytes.len());
    Ok(())
}

fn esp_firmware(fs: &mut Fs<'static, crate::fs_service::Disk>, path: &[u8]) -> (u8, String) {
    let Some((mut disk, sys, _, _)) = installed() else {
        return (w::DENIED, String::from("Not copied: this system was not started from a grafted slot.\n"));
    };
    let dest = format!("{}/{}", sex_disk::install::ESP_FIRMWARE_DIR, sex_pdx::nvidia_gpu::FIRMWARE_MODULE);
    match copy_esp_firmware_from_fs(fs, &mut disk, &sys, path) {
        Ok(size) => (w::OK, format!("Firmware copied to {} on the EFI system partition ({} MiB).\n", dest, size >> 20)),
        Err(err) => err,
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
    let missing: Vec<String> = update::esp_files(&menu, entry).into_iter().filter(|p| !esp_has(&mut disk, &sys, p)).collect();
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
        Err(Error::Older) => {
            sex_pdx::serial_record!("[files.update.rollback] refused=Older floor_epoch={} prev_epoch={}", st.effective_epoch(), st.prev_epoch);
            (w::DENIED, format!("Not rolled back: anti-rollback forbids reverting to epoch {} (floor is {}).\n", st.prev_epoch, st.effective_epoch()))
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

fn verify_manifest(
    fs: &mut Fs<'static, crate::fs_service::Disk>,
    index_path: &[u8],
    sig_path: &[u8],
    index_bytes: &[u8],
) -> Result<update::Index, String> {
    let req_thresh = ota_threshold();
    let quorum_path = sibling_path(index_path, b"sexos-update.quorum");
    let quorum_raw = read_optional(fs, &quorum_path, 256 * 1024);
    let parsed_preview = update::Index::parse(index_bytes).map_err(|e| {
        sex_pdx::serial_record!("[files.update.refused] error={:?}", e);
        format!("Not updated. {}\n", why(e))
    })?;

    let revoked = revoked_keys();
    if let Some(ref q_bytes) = quorum_raw {
        let quorum = update::QuorumManifest::parse(q_bytes).map_err(|e| {
            sex_pdx::serial_record!("[files.update.refused] mode=quorum error={:?}", e);
            format!("Not updated. {}\n", why(e))
        })?;
        let root_opt = ota_root_key();
        let hkey_opt = hybrid_release_key();
        let ed_opt = release_key();
        let mut trusted: Vec<(&str, &[u8])> = Vec::new();
        if let Some(ref hk) = hkey_opt {
            trusted.push(("release-hybrid", hk.as_slice()));
        }
        if let Some(ref ek) = ed_opt {
            trusted.push(("release", ek.as_slice()));
        }
        if root_opt.is_none() && trusted.is_empty() {
            #[cfg(not(sexos_allow_unsigned_updates))]
            {
                sex_pdx::serial_record!("[files.update.refused] reason=no_release_key");
                return Err(String::from("Not updated. This build has no release key, so it takes no updates.\n"));
            }
        }
        let (idx, signers) = update::verify_quorum_index(
            index_bytes,
            &quorum,
            req_thresh,
            ota_channel(),
            root_opt.as_ref().map(|r| &r[..]),
            &trusted,
            &revoked,
        )
        .map_err(|e| {
            sex_pdx::serial_record!("[files.update.refused] mode=quorum error={:?}", e);
            format!("Not updated. {}\n", why(e))
        })?;
        sex_pdx::serial_record!(
            "[files.update.verified] mode=quorum_m_of_n signers={} version={} epoch={}",
            signers.len(),
            idx.version,
            idx.effective_epoch()
        );
        return Ok(idx);
    }

    if req_thresh > 1 || parsed_preview.threshold.is_some_and(|t| t > 1) {
        sex_pdx::serial_record!("[files.update.refused] mode=quorum reason=missing_quorum_manifest");
        return Err(String::from("Not updated. M-of-N quorum signature manifest is required.\n"));
    }

    if let Some(ch) = ota_channel() {
        match parsed_preview.channel.as_deref() {
            Some(mf_ch) if mf_ch.eq_ignore_ascii_case(ch) => {}
            Some(mf_ch) => {
                sex_pdx::serial_record!("[files.update.refused] reason=channel_mismatch want={} got={}", ch, mf_ch);
                return Err(format!("Not updated. Release channel '{}' does not match subscribed '{}'.\n", mf_ch, ch));
            }
            None => {
                sex_pdx::serial_record!("[files.update.refused] reason=channel_missing want={}", ch);
                return Err(format!("Not updated. Release manifest omits required channel '{}'.\n", ch));
            }
        }
    }

    let hsig_path = sibling_path(index_path, b"sexos-update.hsig");
    let hpub_path = sibling_path(index_path, b"sexos-update.hpub");
    let del_path = sibling_path(index_path, b"sexos-update.delegation");

    if let Some(root) = ota_root_key() {
        let hpub = read_file(fs, &hpub_path, 8 * 1024).map_err(|_| String::from("Not updated. Missing hybrid release key.\n"))?;
        let delegation = read_file(fs, &del_path, 128 * 1024).map_err(|_| String::from("Not updated. Missing root delegation.\n"))?;
        let hsig = read_file(fs, &hsig_path, 12 * 1024).map_err(|_| String::from("Not updated. Missing hybrid signature.\n"))?;
        return update::verify_root_delegated_index_checked(
            index_bytes,
            &hsig,
            &hpub,
            &delegation,
            &root,
            ota_channel(),
            &revoked,
        )
            .map(|i| {
                sex_pdx::serial_record!("[files.update.verified] mode=root_delegated_slhdsa_mldsa87 version={} epoch={}", i.version, i.effective_epoch());
                i
            })
            .map_err(|e| {
                sex_pdx::serial_record!("[files.update.refused] mode=root_delegated error={:?}", e);
                format!("Not updated. {}\n", why(e))
            });
    }

    if let Some(hkey) = hybrid_release_key() {
        let hsig = read_file(fs, &hsig_path, 12 * 1024).map_err(|_| String::from("Not updated. Missing hybrid signature.\n"))?;
        return update::verify_hybrid_index_checked(index_bytes, &hsig, &hkey, ota_channel(), &revoked)
            .map(|i| {
                sex_pdx::serial_record!("[files.update.verified] mode=hybrid_ed25519_mldsa87 version={} epoch={}", i.version, i.effective_epoch());
                i
            })
            .map_err(|e| {
                sex_pdx::serial_record!("[files.update.refused] mode=hybrid error={:?}", e);
                format!("Not updated. {}\n", why(e))
            });
    }

    if let Some(key) = release_key() {
        let sig = read_file(fs, sig_path, 512).map_err(|_| String::from("Not updated. Missing release signature.\n"))?;
        return update::verify_index_checked(index_bytes, &sig, &key, ota_channel(), &revoked)
            .map(|i| {
                sex_pdx::serial_record!("[files.update.verified] mode=legacy_ed25519 version={} epoch={}", i.version, i.effective_epoch());
                i
            })
            .map_err(|e| {
                sex_pdx::serial_record!("[files.update.refused] error={:?}", e);
                format!("Not updated. {}\n", why(e))
            });
    }

    #[cfg(sexos_allow_unsigned_updates)]
    {
        sex_pdx::serial_record!("[files.update.unsigned] test_build_opt_in=1 version={}", parsed_preview.version);
        Ok(parsed_preview)
    }
    #[cfg(not(sexos_allow_unsigned_updates))]
    {
        sex_pdx::serial_record!("[files.update.refused] reason=no_release_key");
        Err(String::from("Not updated. This build has no release key, so it takes no updates.\n"))
    }
}

/// Checks an update, and with a delta or full image writes it into the standby slot.
/// `paths` holds `index\0sig[\0image[\0delta]]`; without image/delta it only reports
/// whether the signed index is valid and newer.
pub fn run(fs: Option<&mut Fs<'static, crate::fs_service::Disk>>, paths: &[u8], out: &mut [u8]) -> Result<(u8, u32), sexfs::Error> {
    let mut text = String::new();
    let finish = |status: u8, text: String, out: &mut [u8]| {
        let n = text.len().min(out.len());
        out[..n].copy_from_slice(&text.as_bytes()[..n]);
        Ok((status, n as u32))
    };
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
    if paths == b"confirm" || paths.starts_with(CONFIRM) {
        let (status, report) = confirm_healthy();
        return finish(status, report, out);
    }
    if paths == b"decline" || paths.starts_with(DECLINE) {
        let (status, report) = decline();
        return finish(status, report, out);
    }
    let mut parts = paths.split(|b| *b == 0);
    let (Some(index_path), Some(sig_path)) = (parts.next(), parts.next()) else {
        return Err(sexfs::Error::Name);
    };
    let image_path = parts.next().unwrap_or(&[]);
    let explicit_delta_path = parts.next().unwrap_or(&[]);
    let index_bytes = read_file(fs, index_path, 4096)?;

    let index = match verify_manifest(fs, index_path, sig_path, &index_bytes) {
        Ok(i) => i,
        Err(msg) => return finish(w::DENIED, msg, out),
    };

    let Some((mut disk, sys, slot, st)) = installed_for_update() else {
        text.push_str("Not updated. No grafted SexOS system was found on this disk.\n");
        return finish(w::DENIED, text, out);
    };

    let health = st.to_slot_health([0u8; 32]);
    let running_epoch = st.effective_epoch().max(health.highest_healthy_epoch());
    let offered_epoch = index.effective_epoch();

    if offered_epoch < running_epoch {
        sex_pdx::serial_record!("[files.update.rollback_refused] running_epoch={} offered_epoch={}", running_epoch, offered_epoch);
        text.push_str(&format!("Not updated. Anti-rollback rejected epoch {} (running {}).\n", offered_epoch, running_epoch));
        return finish(w::DENIED, text, out);
    }
    if index.version <= st.version {
        sex_pdx::serial_record!("[files.update.current] version={} offered={}", st.version, index.version);
        text.push_str(&format!("Up to date: the newest release is version {}, and this system is version {}.\n", index.version, st.version));
        return finish(w::EXISTS, text, out);
    }
    if st.trial == update::Trial::Pending {
        text.push_str("Not updated. "); text.push_str(why(Error::Pending)); text.push('\n');
        return finish(w::DENIED, text, out);
    }

    let auto_delta_path = sibling_path(index_path, b"sexos-update.delta");
    let delta_bytes = if !explicit_delta_path.is_empty() {
        read_optional(fs, explicit_delta_path, 64 * 1024 * 1024)
    } else if index.delta_plan_sha256.is_some() || index.delta_file.is_some() {
        read_optional(fs, &auto_delta_path, 64 * 1024 * 1024)
    } else {
        None
    };

    if image_path.is_empty() && delta_bytes.is_none() {
        sex_pdx::serial_record!("[files.update.available] version={} epoch={} from={} bytes={}", index.version, offered_epoch, st.version, index.bytes);
        text.push_str(&format!("Version {} (epoch {}) is available (current {}): {} MiB to download.\n", index.version, offered_epoch, st.version, index.bytes >> 20));
        return finish(w::OK, text, out);
    }

    // Verify optional sibling /programs manifest and staged NVGSP.PAK consistency before touching slots.
    if let Some(want_prog_sha) = index.programs_sha256 {
        let prog_manifest_path = sibling_path(index_path, b"sexos-programs.txt");
        let Ok(prog_bytes) = read_file(fs, &prog_manifest_path, 512 * 1024) else {
            text.push_str("Not updated. Signed /programs manifest is missing.\n");
            return finish(w::DENIED, text, out);
        };
        let got_sha: [u8; 32] = Sha256::digest(&prog_bytes).into();
        if got_sha != want_prog_sha {
            text.push_str("Not updated. /programs manifest SHA-256 mismatch.\n");
            return finish(w::DENIED, text, out);
        }
    }
    let staged_nvgsp_path = sibling_path(index_path, b"NVGSP.PAK");
    let validated_nvgsp = if let Some(nv_bytes) = read_optional(fs, &staged_nvgsp_path, 64 * 1024 * 1024) {
        if !update::valid_nvgsp_header(&nv_bytes) {
            text.push_str("Not updated. Staged NVGSP.PAK firmware pack has an invalid header.\n");
            return finish(w::DENIED, text, out);
        }
        if let Some(want_bytes) = index.nvgsp_bytes {
            if nv_bytes.len() as u64 != want_bytes {
                text.push_str("Not updated. Staged NVGSP.PAK size mismatch.\n");
                return finish(w::DENIED, text, out);
            }
        }
        if let Some(want_sha) = index.nvgsp_sha256 {
            let got_sha: [u8; 32] = Sha256::digest(&nv_bytes).into();
            if got_sha != want_sha {
                text.push_str("Not updated. Staged NVGSP.PAK SHA-256 mismatch.\n");
                return finish(w::DENIED, text, out);
            }
        }
        Some(nv_bytes)
    } else {
        None
    };
    let staged_nvgsp_deferred = validated_nvgsp.is_some();

    let booted = sys.slot(slot).1;
    let disk_format = fs.version();

    // 1. Try Patchwork DeltaChunkPlan first when present, with safe fallback to full image.
    if let Some(ref d_bytes) = delta_bytes {
        match DeltaChunkPlan::from_bytes(d_bytes) {
            Ok(plan) => {
                let mut last_step: &'static str = "starting delta";
                let mut progress = |s: &str| {
                    sex_pdx::serial_record!("[files.update.step] {}", s);
                    last_step = match s {
                        "checking active slot base hash" => "checking active slot base hash",
                        "applying delta to standby slot" => "applying delta to standby slot",
                        "reading the slot back" => "reading the slot back",
                        "pointing the boot menu at it" => "pointing the boot menu at it",
                        _ => "updating",
                    };
                };
                let mut check_reads = |dev: &mut RawDisk, first_lba: u64, bytes: u64| -> Result<(), Error> {
                    let reads = blockdev_reads(dev, first_lba, bytes)?;
                    if reads < disk_format {
                        sex_pdx::serial_record!("[files.update.incompatible] disk_format={} image_reads={} version={}", disk_format, reads, index.version);
                        return Err(Error::BundleInconsistent);
                    }
                    Ok(())
                };
                let mut commit_esp = |dev: &mut RawDisk, s: &System| -> Result<(), Error> {
                    if let Some(ref nv_bytes) = validated_nvgsp {
                        commit_esp_firmware_bytes(dev, s, nv_bytes)?;
                    }
                    Ok(())
                };
                match update::apply_delta_plan_with_hooks(
                    &mut disk,
                    &sys,
                    booted,
                    &index,
                    &plan,
                    &mut progress,
                    staged_nvgsp_deferred,
                    &mut check_reads,
                    &mut commit_esp,
                )
                    .and_then(|s| if DiskFs::diskfs_block_sync() == 0 { Ok(s) } else { Err(Error::Io) })
                {
                    Ok(target) => {
                        crate::fs_service::image_cache::clear();
                        sex_pdx::serial_record!("[files.update.done] mode=delta slot={:?} version={} epoch={}", target, index.version, offered_epoch);
                        text.push_str(&format!("Version {} (delta) is in system slot {:?}. Reboot to try it: if early boot or desktop startup fails, the next start returns to this system.\n", index.version, target));
                        return finish(w::OK, text, out);
                    }
                    Err(Error::DeltaBaseMismatch) => {
                        sex_pdx::serial_record!("[files.update.delta_fallback] reason=source_hash_mismatch");
                        if image_path.is_empty() {
                            text.push_str("Not updated. Active slot differs from delta base; full image required.\n");
                            return finish(w::DENIED, text, out);
                        }
                    }
                    Err(e) => {
                        sex_pdx::serial_record!("[files.update.failed] mode=delta error={:?} step={}", e, last_step);
                        text.push_str(&format!("Not updated (while {}). {} The boot menu was not changed.\n", last_step, update_why(e)));
                        return finish(w::DENIED, text, out);
                    }
                }
            }
            Err(_) => {
                sex_pdx::serial_record!("[files.update.delta_fallback] reason=malformed_delta_plan");
                if image_path.is_empty() {
                    text.push_str("Not updated. Malformed delta plan; full image required.\n");
                    return finish(w::DENIED, text, out);
                }
            }
        }
    }

    // 2. Full image path (primary or fallback when base slot hash differs).
    let image = fs.open(image_path)?;
    if image.kind == Kind::Dir { return Err(sexfs::Error::IsDir); }
    if image.size < index.bytes {
        sex_pdx::serial_record!("[files.update.truncated] got={} want={} version={}", image.size, index.bytes, index.version);
        text.push_str(&format!("Not updated. The image download is incomplete: {} of {} bytes arrived. Run update again; nothing was written.\n", image.size, index.bytes));
        return finish(w::DENIED, text, out);
    }
    let reads = image_reads(fs, image.id, index.bytes)?;
    if reads < disk_format {
        sex_pdx::serial_record!("[files.update.incompatible] disk_format={} image_reads={} version={}", disk_format, reads, index.version);
        text.push_str(&format!("Not updated. Version {} cannot read this disk (its files are format {}, that system reads up to format {}), so it would start without your files and settings. Nothing was written.\n", index.version, disk_format, reads));
        return finish(w::DENIED, text, out);
    }
    sex_pdx::serial_record!("[files.update.plan] running={:?} target={:?} version={} epoch={} from={} bytes={}", slot, slot.other(), index.version, offered_epoch, st.version, index.bytes);
    let mut last_step: &'static str = "starting";
    let mut progress = |s: &str| {
        sex_pdx::serial_record!("[files.update.step] {}", s);
        last_step = match s {
            "checking the image" => "checking the image",
            "writing the other system slot" => "writing the other system slot",
            "reading the slot back" => "reading the slot back",
            "pointing the boot menu at it" => "pointing the boot menu at it",
            _ => "updating",
        };
    };
    let mut commit_esp = |dev: &mut RawDisk, s: &System| -> Result<(), Error> {
        if let Some(ref nv_bytes) = validated_nvgsp {
            commit_esp_firmware_bytes(dev, s, nv_bytes)?;
        }
        Ok(())
    };
    let result = update::apply_with_hooks(
        &mut disk,
        &sys,
        booted,
        &index,
        &mut FileDev { fs, id: image.id, sectors: image.size / SECTOR as u64 },
        &mut progress,
        staged_nvgsp_deferred,
        &mut commit_esp,
    )
        .and_then(|s| if DiskFs::diskfs_block_sync() == 0 { Ok(s) } else { Err(Error::Io) });
    match result {
        Ok(target) => {
            crate::fs_service::image_cache::clear();
            sex_pdx::serial_record!("[files.update.done] slot={:?} version={} epoch={}", target, index.version, offered_epoch);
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
