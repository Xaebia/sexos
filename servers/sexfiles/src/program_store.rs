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
/// The store program the image region was last filled with: (name, len, hash, ptr, sample).
/// `try_load` clears `LAST_IMAGE` before any write path (ticket, `/bin`, media, another
/// store program, or error), so a matching `(name, len, hash, ptr, sample)` on a warm
/// relaunch proves the region already holds the verified bytes without re-hashing 26 MiB.
#[derive(Clone, Copy, PartialEq, Eq)]
struct LastImage {
    name: [u64; 2],
    len: u32,
    hash: u64,
    ptr: usize,
    sample: [u64; 4],
}
impl LastImage {
    fn sample_of(bytes: &[u8]) -> [u64; 4] {
        let word = |at: usize| {
            let mut buf = [0u8; 8];
            let n = bytes.len().saturating_sub(at).min(8);
            buf[..n].copy_from_slice(&bytes[at..at + n]);
            u64::from_le_bytes(buf)
        };
        let len = bytes.len();
        [word(0), word(len / 3), word((len * 2) / 3), word(len.saturating_sub(8))]
    }
    fn new(name: [u64; 2], len: u32, hash: u64, bytes: &[u8]) -> Self {
        Self { name, len, hash, ptr: bytes.as_ptr() as usize, sample: Self::sample_of(bytes) }
    }
    fn matches(self, name: [u64; 2], len: u32, hash: u64, bytes: &[u8]) -> bool {
        self.name == name
            && self.len == len
            && self.hash == hash
            && self.ptr == bytes.as_ptr() as usize
            && self.sample == Self::sample_of(bytes)
    }
}
static mut LAST_IMAGE: Option<LastImage> = None;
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
/// Drops the cached disk store directory and warm image hint (for tests/invalidation).
#[cfg(test)]
pub(crate) fn invalidate_directory() {
    unsafe {
        DIRECTORY_HELD = 0;
        LAST_IMAGE = None;
    }
}
/// The disk store's directory, verified in one DMA read when warm: reads all
/// `DIRECTORY_HELD` sectors in a single `diskfs_block_read` IPC (fitting in the
/// shared bridge buffer) and clears `*last` if any byte in `0..sectors * SECTOR` changed.
fn read_directory(last: &mut Option<LastImage>) -> Result<&'static [u8], u32> {
    let buf_va = crate::vfs::diskfs_bridge_get_buf_va();
    if buf_va == 0 || buf_va == u64::MAX { return Err(store::IO); }
    let run = (crate::vfs::diskfs_bridge_buf_len() as usize & !(store::SECTOR - 1)).max(BLOCK_BYTES);
    let directory = unsafe { &mut *core::ptr::addr_of_mut!(DIRECTORY) };
    let held = unsafe { DIRECTORY_HELD };
    let (sectors, mut have) = if held > 0 && held * store::SECTOR <= run {
        let bytes = held * store::SECTOR;
        if DiskFs::diskfs_block_read(store::DIRECTORY_LBA * store::SECTOR as u64, bytes as u64, sex_pdx::SLOT_BUF_LEND) != 0 {
            unsafe { DIRECTORY_HELD = 0; }
            *last = None;
            return Err(store::IO);
        }
        let view = unsafe { core::slice::from_raw_parts(buf_va as *const u8, bytes) };
        let Some(sectors) = store::directory_sectors(view) else {
            unsafe { DIRECTORY_HELD = 0; }
            *last = None;
            return Err(store::NOT_FOUND);
        };
        if sectors == held && view == &directory[..bytes] {
            return Ok(&directory[..bytes]);
        }
        *last = None;
        unsafe { DIRECTORY_HELD = 0; }
        let take = sectors.min(held);
        directory[..take * store::SECTOR].copy_from_slice(&view[..take * store::SECTOR]);
        (sectors, take)
    } else {
        let mut first = [0u8; store::SECTOR];
        read(store::DIRECTORY_LBA, store::SECTOR as u64, &mut first, buf_va)?;
        let Some(sectors) = store::directory_sectors(&first) else {
            unsafe { DIRECTORY_HELD = 0; }
            *last = None;
            return Err(store::NOT_FOUND);
        };
        if sectors != held || directory[..store::SECTOR] != first {
            *last = None;
            directory[..store::SECTOR].copy_from_slice(&first);
        }
        unsafe { DIRECTORY_HELD = 0; }
        (sectors, 1)
    };
    while have < sectors {
        let take = (sectors - have).min(run / store::SECTOR);
        let at = have * store::SECTOR;
        let bytes = take * store::SECTOR;
        if DiskFs::diskfs_block_read((store::DIRECTORY_LBA + have as u64) * store::SECTOR as u64, bytes as u64, sex_pdx::SLOT_BUF_LEND) != 0 {
            *last = None;
            return Err(store::IO);
        }
        let view = unsafe { core::slice::from_raw_parts(buf_va as *const u8, bytes) };
        if view != &directory[at..at + bytes] {
            *last = None;
            directory[at..at + bytes].copy_from_slice(view);
        }
        have += take;
    }
    unsafe { DIRECTORY_HELD = sectors; }
    Ok(&directory[..sectors * store::SECTOR])
}
/// Highest LBA (exclusive) occupied by entries in the disk program store directory,
/// or `Ok(0)` when no `SEXPROG1` directory is present.
pub(crate) fn store_end_lba() -> Result<u64, u32> {
    let mut last = unsafe { LAST_IMAGE };
    let res = read_directory(&mut last);
    if last.is_none() { unsafe { LAST_IMAGE = None; } }
    match res {
        Ok(dir) => store::directory_end_lba(dir).ok_or(store::CORRUPT),
        Err(store::NOT_FOUND) => Ok(0),
        Err(err) => Err(err),
    }
}
fn try_load_from_disk_store(name: [u64; 2], remember: bool, image: &mut [u8], mut last: Option<LastImage>) -> Result<u32, u32> {
    let directory = read_directory(&mut last)?;
    let sectors = directory.len() / store::SECTOR;
    let entry = store::find(directory, name).ok_or(store::NOT_FOUND)?;
    if entry.len == 0 || entry.len as usize > image.len() { return Err(store::TOO_LARGE); }
    if entry.lba < store::DIRECTORY_LBA + sectors as u64 { return Err(store::CORRUPT); }
    let Some(entry_end) = entry.lba.checked_add((entry.len as u64).div_ceil(store::SECTOR as u64)) else {
        return Err(store::CORRUPT);
    };
    if entry_end > crate::fs_service::store_limit_lba() {
        return Err(store::CORRUPT);
    }
    let len = entry.len as usize;
    // Warm relaunch of the same verified program: skip both disk I/O and 26 MiB re-hash.
    if last.is_some_and(|l| l.matches(name, entry.len, entry.hash, &image[..len])) {
        unsafe { LAST_IMAGE = last; }
        sex_pdx::serial_record!("[files.program.read] bytes={} lba={} kept=1", len, entry.lba);
        remember_store_name(name, remember);
        return Ok(entry.len);
    }
    // Hot in-RAM LRU program image cache: skips disk I/O when alternating between apps.
    match crate::fs_service::image_cache::get_store(name, entry.len, entry.hash, image) {
        Some(Ok(cached_len)) => {
            unsafe { LAST_IMAGE = Some(LastImage::new(name, entry.len, entry.hash, &image[..cached_len])); }
            sex_pdx::serial_record!("[files.program.read] bytes={} lba={} cached=1", cached_len, entry.lba);
            remember_store_name(name, remember);
            return Ok(cached_len as u32);
        }
        Some(Err(())) => return Err(store::TOO_LARGE),
        None => {}
    }
    // One command per shared-buffer run (up to 128 KiB), copied straight into the image:
    // a page at a time, a 26 MiB program cost 6,600 drive round trips.
    let buf_va = crate::vfs::diskfs_bridge_get_buf_va();
    if buf_va == 0 || buf_va == u64::MAX { return Err(store::IO); }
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
    unsafe { LAST_IMAGE = Some(LastImage::new(name, entry.len, entry.hash, &image[..len])); }
    sex_pdx::serial_record!("[files.program.read] bytes={} lba={}", len, entry.lba);
    remember_store_name(name, remember);
    Ok(entry.len)
}
fn remember_store_name(name: [u64; 2], remember: bool) {
    let packed = [name[0].to_le_bytes(), name[1].to_le_bytes()].concat();
    if remember { crate::fs_service::loaded_from_store(&packed[..packed.iter().position(|b| *b == 0).unwrap_or(store::NAME_BYTES)]); }
}
