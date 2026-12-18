//! Reads a named program from the disk store into the BOOT image region. Only
//! Shell asks, and the kernel checks whatever arrives; a hash here catches bad disks.
use crate::backends::diskfs::DiskFs;
use sex_pdx::memory_region::{QUERY_VIEW, READ, WRITE};
use sex_pdx::program_store as store;
const BLOCK_BYTES: usize = sex_pdx::BLOCK_MAX_XFER as usize;
fn read(lba: u64, bytes: u64, out: &mut [u8], buf_va: u64) -> Result<(), u32> {
    if DiskFs::diskfs_block_read(lba * store::SECTOR as u64, bytes, sex_pdx::SLOT_BUF_LEND) != 0 { return Err(store::IO); }
    let view = unsafe { core::slice::from_raw_parts(buf_va as *const u8, bytes as usize) };
    out[..bytes as usize].copy_from_slice(view);
    Ok(())
}
static mut DIRECTORY: [u8; store::SECTOR * store::MAX_DIRECTORY_SECTORS] = [0; store::SECTOR * store::MAX_DIRECTORY_SECTORS];
/// The store program the image region was last filled with: (name, len, hash). Only a
/// hint: a later load of the same entry re-hashes the region and reads the disk again
/// unless it still hashes to the directory's value, so nothing else that wrote the
/// region (a ticket, `/bin`, media, another image job) can be passed off as this program.
static mut LAST_IMAGE: Option<([u64; 2], u32, u64)> = None;
/// `requester`: the program Shell starts a ticket for, 0 for Spindle.
/// The system terminal (apps/term, `/bin/spindle`): see `try_load`.
const TERMINAL: &[u8] = b"spindle";
/// Program starts the Shell asked for so far (`launcher_present` notes what the machine
/// has once after each).
static mut STARTS: u32 = 0;
pub(crate) fn starts() -> u32 { unsafe { STARTS } }
static mut PERM_BUF: [u8; sex_pdx::app_permissions::MAX_CONFIG_BYTES] = [0; sex_pdx::app_permissions::MAX_CONFIG_BYTES];
static mut PERM_OUT_BUF: [u8; sex_pdx::app_permissions::MAX_CONFIG_BYTES] = [0; sex_pdx::app_permissions::MAX_CONFIG_BYTES];

fn live_net_override(name: [u64; 2]) -> Option<bool> {
    let mut bytes = [0u8; store::NAME_BYTES];
    bytes[..8].copy_from_slice(&name[0].to_le_bytes());
    bytes[8..].copy_from_slice(&name[1].to_le_bytes());
    let len = bytes.iter().position(|b| *b == 0).unwrap_or(store::NAME_BYTES);
    let prog = core::str::from_utf8(&bytes[..len]).ok()?;
    let cfg_buf = unsafe { &mut *core::ptr::addr_of_mut!(PERM_BUF) };
    let n = crate::fs_service::read_own(sex_pdx::app_permissions::CONFIG_PATH, cfg_buf)?;
    let table = sex_pdx::app_permissions::PermissionTable::parse(&cfg_buf[..n]);
    let ov = table.override_of(prog).and_then(|e| e.net);
    if let Some(allow) = ov {
        sex_pdx::serial_record!("[files.rights.network] program={} override={}", prog, allow as u8);
    }
    ov
}

/// Handles Shell's `sex_pdx::app_permissions::OP` request (query, set, toggle, or reset
/// a program's live `+net` override in `/system/app-permissions.cfg`).
pub fn handle_permissions(name: [u64; 2], verb: u64) -> u64 {
    use sex_pdx::app_permissions as ap;
    let mut bytes = [0u8; store::NAME_BYTES];
    bytes[..8].copy_from_slice(&name[0].to_le_bytes());
    bytes[8..].copy_from_slice(&name[1].to_le_bytes());
    let len = bytes.iter().position(|b| *b == 0).unwrap_or(store::NAME_BYTES);
    let Ok(prog) = core::str::from_utf8(&bytes[..len]) else {
        return ap::encode_reply(false, false, false, false);
    };
    if prog.is_empty() {
        return ap::encode_reply(false, false, false, false);
    }

    let cfg_buf = unsafe { &mut *core::ptr::addr_of_mut!(PERM_BUF) };
    let mut table = match crate::fs_service::read_own(ap::CONFIG_PATH, cfg_buf) {
        Some(n) => ap::PermissionTable::parse(&cfg_buf[..n]),
        None => ap::PermissionTable::new(),
    };
    let default_net = ap::default_network(prog);
    let mut ok = true;
    let mut dirty = false;

    if verb == ap::VERB_GET {
        let rep = ap::encode_reply_full(
            true,
            table.effective_network(prog),
            table.override_of(prog).and_then(|e| e.net).is_some(),
            default_net,
            table.effective_cam(prog),
            table.effective_mic(prog),
        );
        return rep;
    }
    let default_cam = ap::default_cam(prog);
    let default_mic = ap::default_mic(prog);
    match verb {
        ap::VERB_SET_NET_OFF => {
            if !default_net {
                table.clear_net(prog);
            } else {
                ok = table.set_net(prog, false);
            }
            dirty = ok;
        }
        ap::VERB_SET_NET_ON => {
            if default_net {
                table.clear_net(prog);
            } else {
                ok = table.set_net(prog, true);
            }
            dirty = ok;
        }
        ap::VERB_RESET => {
            table.clear_net(prog);
            table.clear_cam(prog);
            table.clear_mic(prog);
            dirty = true;
        }
        ap::VERB_TOGGLE_NET => {
            let next = !table.effective_network(prog);
            if next == default_net {
                table.clear_net(prog);
            } else {
                ok = table.set_net(prog, next);
            }
            dirty = ok;
        }
        ap::VERB_SET_CAM_OFF => {
            if !default_cam { table.clear_cam(prog); } else { ok = table.set_cam(prog, false); }
            dirty = ok;
        }
        ap::VERB_SET_CAM_ON => {
            if default_cam { table.clear_cam(prog); } else { ok = table.set_cam(prog, true); }
            dirty = ok;
        }
        ap::VERB_SET_MIC_OFF => {
            if !default_mic { table.clear_mic(prog); } else { ok = table.set_mic(prog, false); }
            dirty = ok;
        }
        ap::VERB_SET_MIC_ON => {
            if default_mic { table.clear_mic(prog); } else { ok = table.set_mic(prog, true); }
            dirty = ok;
        }
        _ => {
            ok = false;
        }
    }

    if dirty {
        let out = unsafe { &mut *core::ptr::addr_of_mut!(PERM_OUT_BUF) };
        let written = table.serialize(out);
        ok = crate::fs_service::replace_own(ap::CONFIG_PATH, &out[..written]);
        if ok {
            crate::fs_service::push_all_bound_net_policies();
        }
    }

    let effective = table.effective_network(prog);
    let overridden = table.override_of(prog).and_then(|e| e.net).is_some();
    if verb != ap::VERB_GET {
        sex_pdx::serial_record!(
            "[files.rights.spotlight] program={} verb={} net={} overridden={} ok={}",
            prog,
            verb,
            effective as u8,
            overridden as u8,
            ok as u8
        );
    }
    ap::encode_reply_full(
        ok,
        effective,
        overridden,
        default_net,
        table.effective_cam(prog),
        table.effective_mic(prog),
    )
}

fn send_net_op(a0: u64, a1: u64, a2: u64) -> bool {
    let k = sex_pdx::config::schema::keychain::NET_SLOT;
    let op = sex_pdx::config::schema::keychain::NET_OP;
    for _ in 0..16 {
        match sex_pdx::pdx_call(k, op, a0, a1, a2) {
            (0, _) => return true,
            (sex_pdx::ERR_SERVICE_NOT_READY, _) => sex_pdx::sys_yield(),
            _ => return false,
        }
    }
    false
}

/// Computes `effective_network(name)` from `/system/app-permissions.cfg` (ensuring
/// Spindle & Tether are never blocked on upgraded machines) and pushes it to `sexnet`.
pub fn push_program_net_policy(target_pd: u32, name: &[u8]) {
    use sex_pdx::app_permissions as ap;
    let cfg_buf = unsafe { &mut *core::ptr::addr_of_mut!(PERM_BUF) };
    let mut table = match crate::fs_service::read_own(ap::CONFIG_PATH, cfg_buf) {
        Some(n) => ap::PermissionTable::parse(&cfg_buf[..n]),
        None => ap::PermissionTable::new(),
    };
    table.ensure_recovery_allows();
    let net_ok = core::str::from_utf8(name)
        .ok()
        .is_some_and(|s| table.effective_network(s));
    let (a0, a1, a2) = ap::encode_policy_bind(target_pd, net_ok, name);
    let sent = send_net_op(a0, a1, a2);
    sex_pdx::serial_record!(
        "[files.net.policy] target={} program={} net={} sent={}",
        target_pd,
        core::str::from_utf8(name).unwrap_or("?"),
        net_ok as u8,
        sent as u8
    );
}

const DEFAULT_CHOKE_BYTES: &[u8] = b"# SexOS Choke Firewall\nspindle allow out any\ntether allow out any\ntether allow listen any\n";

/// Pushes `/system/choke/rules` (or the default Spindle/Tether allow rules if absent)
/// to `sexnet` over `NET_SLOT` (`FILES_PD = 11` only).
pub fn push_choke_firewall() {
    use sex_pdx::app_permissions as ap;
    let mut buf = [0u8; ap::FIREWALL_MAX_BYTES];
    let bytes: &[u8] = match crate::fs_service::read_own(b"/system/choke/rules", &mut buf) {
        Some(n) if n > 0 => &buf[..n],
        _ => DEFAULT_CHOKE_BYTES,
    };
    if !send_net_op(ap::NET_FIREWALL_BEGIN as u64, bytes.len() as u64, 0) {
        return;
    }
    for (piece, chunk) in bytes.chunks(16).enumerate() {
        let mut w = [0u8; 16];
        w[..chunk.len()].copy_from_slice(chunk);
        let a1 = u64::from_le_bytes(w[0..8].try_into().unwrap());
        let a2 = u64::from_le_bytes(w[8..16].try_into().unwrap());
        if !send_net_op(ap::NET_FIREWALL_PUT as u64 | ((piece as u64) << 8), a1, a2) {
            return;
        }
    }
    let ok = send_net_op(ap::NET_FIREWALL_COMMIT as u64, 0, 0);
    sex_pdx::serial_record!("[files.net.firewall] bytes={} pushed={}", bytes.len(), ok as u8);
}

pub fn load(name: [u64; 2], requester: u32) -> u64 {
    unsafe { STARTS = STARTS.wrapping_add(1); }
    // A run with arguments arrives as a ticket for `/bin/NAME`; without that file it is
    // the store's program NAME, still with its arguments.
    match try_load(name, true, requester) {
        Ok(len) => {
            let net_override = if requester == 0 && name[0] != store::TICKET {
                live_net_override(name)
            } else {
                None
            };
            store::loaded_with_net_override(len, net_override)
        }
        Err(error) => {
            crate::fs_service::load_failed();
            store::failed(error)
        }
    }
}
/// Image bytes only: never consume an unrelated prepared ticket or loaded latch.
pub fn load_unbound(name:[u64;2])->u64 {
    match try_load(name,false,0) { Ok(len)=>store::loaded(len),Err(error)=>store::failed(error) }
}
fn try_load(mut name: [u64; 2], remember:bool, requester: u32) -> Result<u32, u32> {
    let _writer = crate::restricted_image::writer().ok_or(store::IMAGE_BUSY)?;
    // Whatever happens below, the region stops holding the remembered program unless the
    // disk store path proves it again.
    let last = unsafe { core::ptr::replace(core::ptr::addr_of_mut!(LAST_IMAGE), None) };
    if !remember && name[0]==store::TICKET { return Err(store::NOT_FOUND); }
    // The region is as large as BOOT made it for this machine (store::image_bytes).
    let room = sex_pdx::memory_region_info(store::IMAGE_SLOT_FILES).map_err(|_| store::IO)?.length;
    let view = sex_pdx::memory_region_view(store::IMAGE_SLOT_FILES, 0, room, QUERY_VIEW | READ | WRITE).map_err(|_| store::IO)?;
    let image = unsafe { core::slice::from_raw_parts_mut(view.virtual_address as *mut u8, room as usize) };
    // A ticket names a path Spindle prepared. A bare name follows:
    //   1. `/bin/override/<name>` (hand-pushed test override, cleared on next OTA healthy boot)
    //   2. Boot slot's disk program store (wins for every system program the image ships)
    //   3. `/bin/<name>` (only for user-installed programs not in the boot slot)
    //   4. Live USB `/media/<vol>/programs/<name>`
    let terminal = remember && name[0] != store::TICKET && Some(name) == store::pack_name(TERMINAL);
    // A bare name starts without arguments; a ticket keeps the ones Spindle prepared
    // even when it falls back to the bare name below.
    if remember && name[0] != store::TICKET { crate::fs_service::forget_loaded(); }
    if name[0] == store::TICKET {
        let (found, fallback) = crate::fs_service::read_ticket(name[1], requester, image);
        match found {
            crate::fs_service::Program::Loaded(len) => return Ok(len),
            crate::fs_service::Program::Failed(error) => return Err(error),
            crate::fs_service::Program::Absent => match fallback {
                Some(packed) => name = packed,
                None => return Err(store::NOT_FOUND),
            },
        }
    }
    let (a, b) = (name[0].to_le_bytes(), name[1].to_le_bytes());
    let mut name_bytes = [0u8; store::NAME_BYTES];
    name_bytes[..8].copy_from_slice(&a); name_bytes[8..].copy_from_slice(&b);
    let name_len = name_bytes.iter().position(|b| *b == 0).unwrap_or(store::NAME_BYTES);
    let short = &name_bytes[..name_len];

    match crate::fs_service::read_override(short, image, remember) {
        crate::fs_service::Program::Loaded(len) => { if terminal { crate::fs_service::grant_terminal_launch(); } return Ok(len) }
        crate::fs_service::Program::Failed(error) => return Err(error),
        crate::fs_service::Program::Absent => {}
    }
    match try_load_from_disk_store(name, remember, image, last) {
        Ok(len) => { if terminal { crate::fs_service::grant_terminal_launch(); } return Ok(len) }
        Err(err) if matches!(err, store::NOT_FOUND | store::IO) => {
            let bin_res = if remember { crate::fs_service::read_named(short, image) } else { crate::fs_service::read_named_unbound(short, image) };
            match bin_res {
                crate::fs_service::Program::Loaded(len) => { if terminal { crate::fs_service::grant_terminal_launch(); } return Ok(len) }
                crate::fs_service::Program::Failed(code) => return Err(code),
                crate::fs_service::Program::Absent => {}
            }
            // Live USB / removable media fallback: search mounted `/media/<vol>/programs/<name>`.
            match crate::fs_service::read_media_program(short, image, remember) {
                crate::fs_service::Program::Loaded(sz) => Ok(sz),
                crate::fs_service::Program::Failed(code) => Err(code),
                crate::fs_service::Program::Absent => Err(err),
            }
        }
        Err(err) => Err(err),
    }
}

/// Sectors of `DIRECTORY` that hold the store's directory as last read whole (0: none).
static mut DIRECTORY_HELD: usize = 0;
/// The directory as the last program start read it, without touching the disk.
pub(crate) fn held_directory() -> Option<&'static [u8]> {
    let sectors = unsafe { DIRECTORY_HELD };
    (sectors != 0).then(|| unsafe { &(&*core::ptr::addr_of!(DIRECTORY))[..sectors * store::SECTOR] })
}
/// The disk store's directory, read fresh: its first sector says how many follow.
fn read_directory() -> Result<&'static [u8], u32> {
    unsafe { DIRECTORY_HELD = 0; }
    let buf_va = crate::vfs::diskfs_bridge_get_buf_va();
    if buf_va == 0 || buf_va == u64::MAX { return Err(store::IO); }
    let directory = unsafe { &mut *core::ptr::addr_of_mut!(DIRECTORY) };
    read(store::DIRECTORY_LBA, store::SECTOR as u64, &mut directory[..store::SECTOR], buf_va)?;
    let sectors = store::directory_sectors(&directory[..store::SECTOR]).ok_or(store::NOT_FOUND)?;
    let mut have = 1;
    while have < sectors {
        let take = (sectors - have).min(BLOCK_BYTES / store::SECTOR);
        let at = have * store::SECTOR;
        let mut block = [0u8; BLOCK_BYTES];
        read(store::DIRECTORY_LBA + have as u64, (take * store::SECTOR) as u64, &mut block, buf_va)?;
        directory[at..at + take * store::SECTOR].copy_from_slice(&block[..take * store::SECTOR]);
        have += take;
    }
    unsafe { DIRECTORY_HELD = sectors; }
    Ok(&directory[..sectors * store::SECTOR])
}
fn try_load_from_disk_store(name: [u64; 2], remember: bool, image: &mut [u8], last: Option<([u64; 2], u32, u64)>) -> Result<u32, u32> {
    let directory = read_directory()?;
    let sectors = directory.len() / store::SECTOR;
    let buf_va = crate::vfs::diskfs_bridge_get_buf_va();
    let entry = store::find(directory, name).ok_or(store::NOT_FOUND)?;
    if entry.len == 0 || entry.len as usize > image.len() { return Err(store::TOO_LARGE); }
    if entry.lba < store::DIRECTORY_LBA + sectors as u64 { return Err(store::CORRUPT); }
    let len = entry.len as usize;
    // The same program again (closed and opened, a second window): when the region still
    // hashes to the directory's value it already holds exactly these bytes.
    if last == Some((name, entry.len, entry.hash)) && store::fnv(&image[..len]) == entry.hash {
        unsafe { LAST_IMAGE = last; }
        sex_pdx::serial_record!("[files.program.read] bytes={} lba={} kept=1", len, entry.lba);
        remember_store_name(name, remember);
        return Ok(entry.len);
    }
    // Hot in-RAM LRU program image cache: skips disk I/O when alternating between apps.
    match crate::fs_service::image_cache::get_store(name, entry.len, entry.hash, image) {
        Some(Ok(cached_len)) => {
            unsafe { LAST_IMAGE = Some((name, entry.len, entry.hash)); }
            sex_pdx::serial_record!("[files.program.read] bytes={} lba={} cached=1", cached_len, entry.lba);
            remember_store_name(name, remember);
            return Ok(cached_len as u32);
        }
        Some(Err(())) => return Err(store::TOO_LARGE),
        None => {}
    }
    // One command per shared-buffer run (up to 128 KiB), copied straight into the image:
    // a page at a time, a 26 MiB program cost 6,600 drive round trips.
    let run = (crate::vfs::diskfs_bridge_buf_len() as usize & !(store::SECTOR - 1)).max(BLOCK_BYTES);
    let (mut lba, mut done) = (entry.lba, 0usize);
    while done < len {
        // The drive transfers whole sectors; the last one may be only partly the file's.
        let bytes = (len - done).next_multiple_of(store::SECTOR).min(run);
        if DiskFs::diskfs_block_read(lba * store::SECTOR as u64, bytes as u64, sex_pdx::SLOT_BUF_LEND) != 0 { return Err(store::IO); }
        let used = (len - done).min(bytes);
        image[done..done + used].copy_from_slice(unsafe { core::slice::from_raw_parts(buf_va as *const u8, used) });
        done += used;
        lba += (bytes / store::SECTOR) as u64;
    }
    if store::fnv(&image[..len]) != entry.hash {
        sex_pdx::serial_record!("[files.program.corrupt] bytes={}", len);
        return Err(store::CORRUPT);
    }
    crate::fs_service::image_cache::put_store(name, entry.hash, &image[..len]);
    unsafe { LAST_IMAGE = Some((name, entry.len, entry.hash)); }
    sex_pdx::serial_record!("[files.program.read] bytes={} lba={}", len, entry.lba);
    remember_store_name(name, remember);
    Ok(entry.len)
}
fn remember_store_name(name: [u64; 2], remember: bool) {
    let packed = [name[0].to_le_bytes(), name[1].to_le_bytes()].concat();
    if remember { crate::fs_service::loaded_from_store(&packed[..packed.iter().position(|b| *b == 0).unwrap_or(store::NAME_BYTES)]); }
}
