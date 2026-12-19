// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Discovery & launch preparation for Sexport recompiled titles inside
//! `/games/<dir>/` and `/store/games/<dir>/`.
//!
//! Upgraded-machine safe (Rule 1): when `/games` and `/store/games` do not
//! exist, discovery returns `0` titles without creating directories or logging errors.

use sex_pdx::sexport_titles::{
    self as wire, SexportTitle, MAX_TITLES, WIRE_BYTES,
};

const SCAN_ROOTS: [&str; 2] = ["/games", "/store/games"];
const MANIFEST_NAMES: [&str; 2] = ["title.toml", "manifest.toml"];

static mut TITLES: [SexportTitle; MAX_TITLES] = [SexportTitle::EMPTY; MAX_TITLES];
static mut TITLE_COUNT: usize = 0;

fn fmt_path(buf: &mut [u8; 160], root: &str, dir: &str, file: &str) -> Option<usize> {
    let total = root.len() + 1 + dir.len() + 1 + file.len();
    if total > buf.len() {
        return None;
    }
    let mut at = 0;
    buf[at..at + root.len()].copy_from_slice(root.as_bytes());
    at += root.len();
    buf[at] = b'/';
    at += 1;
    buf[at..at + dir.len()].copy_from_slice(dir.as_bytes());
    at += dir.len();
    buf[at] = b'/';
    at += 1;
    buf[at..at + file.len()].copy_from_slice(file.as_bytes());
    Some(total)
}

fn scan_now() -> usize {
    let mut found = [SexportTitle::EMPTY; MAX_TITLES];
    let mut count = 0usize;
    let mut dirs = [[0u8; 64]; MAX_TITLES];
    let mut lens = [0usize; MAX_TITLES];
    let mut raw = [0u8; 1024];
    let mut path_buf = [0u8; 160];

    for root in SCAN_ROOTS {
        let n_dirs = crate::fs_service::list_own_dirs(root.as_bytes(), &mut dirs, &mut lens);
        for i in 0..n_dirs {
            if count >= MAX_TITLES {
                break;
            }
            let Ok(dir_name) = core::str::from_utf8(&dirs[i][..lens[i]]) else {
                continue;
            };
            if dir_name.is_empty() || dir_name.contains("..") {
                continue;
            }
            let mut parsed = None;
            for manifest in MANIFEST_NAMES {
                let Some(plen) = fmt_path(&mut path_buf, root, dir_name, manifest) else {
                    continue;
                };
                if let Some(n) = crate::fs_service::read_own(&path_buf[..plen], &mut raw) {
                    if let Some(entry) = wire::parse_title_manifest(&raw[..n], dir_name) {
                        parsed = Some(entry);
                        break;
                    }
                }
            }
            let Some(mut entry) = parsed else { continue };
            // Normalize exec path against the scanned root when the manifest used a relative path
            // (already expanded by `parse_title_manifest` against `/games/<dir>`; upgrade to `/store/games`
            // only if the manifest was inside `/store/games/` and exec lives there).
            if root == "/store/games" && entry.exec_str().starts_with("/games/") {
                let tail = &entry.exec_str()["/games/".len()..];
                let mut alt = [0u8; wire::EXEC_MAX];
                let prefix = "/store/games/";
                if prefix.len() + tail.len() <= alt.len() {
                    alt[..prefix.len()].copy_from_slice(prefix.as_bytes());
                    alt[prefix.len()..prefix.len() + tail.len()].copy_from_slice(tail.as_bytes());
                    if let Ok(alt_str) = core::str::from_utf8(&alt[..prefix.len() + tail.len()]) {
                        if let Some(rebuilt) = SexportTitle::new(
                            entry.id_str(),
                            entry.title_str(),
                            entry.cover_str(),
                            alt_str,
                            entry.controller_profile_str(),
                        ) {
                            entry = rebuilt;
                        }
                    }
                }
            }
            if !entry.is_valid() {
                continue;
            }
            if found[..count].iter().any(|t| t.id_str() == entry.id_str()) {
                continue;
            }
            found[count] = entry;
            count += 1;
        }
    }

    unsafe {
        TITLES = found;
        TITLE_COUNT = count;
    }
    count
}

fn decode_packed_id(w0: u64, w1: u64, w2: u64, w3: u64, out: &mut [u8; wire::ID_MAX]) -> usize {
    let words = [w0, w1, w2, w3];
    for (i, &w) in words.iter().enumerate() {
        out[i * 8..(i + 1) * 8].copy_from_slice(&w.to_le_bytes());
    }
    out.iter().position(|&b| b == 0).unwrap_or(wire::ID_MAX)
}

pub fn handle(caller: u32, type_id: u64, arg0: u64, arg1: u64, arg2: u64) -> Option<u64> {
    if !wire::caller_allowed(caller) {
        return match type_id {
            wire::OP_TITLES_COUNT | wire::OP_TITLE_WORD | wire::OP_LAUNCH_PREP => Some(0),
            _ => None,
        };
    }
    match type_id {
        wire::OP_TITLES_COUNT => Some(scan_now() as u64),
        wire::OP_TITLE_WORD => {
            let idx = arg0 as usize;
            let word = arg1 as usize;
            let count = unsafe { TITLE_COUNT };
            if idx >= count || word * 8 >= WIRE_BYTES {
                return Some(0);
            }
            let mut raw = [0u8; WIRE_BYTES];
            let titles = unsafe { &*core::ptr::addr_of!(TITLES) };
            titles[idx].encode_bytes(&mut raw);
            let mut chunk = [0u8; 8];
            let end = ((word + 1) * 8).min(WIRE_BYTES);
            let slice = &raw[word * 8..end];
            chunk[..slice.len()].copy_from_slice(slice);
            Some(u64::from_le_bytes(chunk))
        }
        wire::OP_LAUNCH_PREP => {
            let mut id_buf = [0u8; wire::ID_MAX];
            let len = decode_packed_id(arg0, arg1, arg2, 0, &mut id_buf);
            let Ok(id) = core::str::from_utf8(&id_buf[..len]) else {
                return Some(0);
            };
            if !wire::valid_game_id(id) {
                return Some(0);
            }
            let count = scan_now();
            let titles = unsafe { &*core::ptr::addr_of!(TITLES) };
            let valid_entry = titles[..count]
                .iter()
                .find(|t| t.id_str() == id && t.is_valid())
                .copied();
            let Some(entry) = valid_entry else {
                sex_pdx::serial_record!("[files.sexport.launch.denied] id={} reason=unknown_or_unconfined", id);
                return Some(0);
            };
            let ok = crate::fs_service::set_pending_sexport_title(entry.id_str().as_bytes());
            sex_pdx::serial_record!(
                "[files.sexport.launch.prep] id={} exec={} profile={} ok={}",
                entry.id_str(),
                entry.exec_str(),
                entry.controller_profile_str(),
                ok as u8
            );
            Some(ok as u64)
        }
        _ => None,
    }
}
