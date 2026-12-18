// SPDX-License-Identifier: GPL-3.0-only
//! Firmware on WAKE: when BOOT loaded no pack (the default entry carries only this
//! service), read `/EFI/SEXOS/NVGSP.PAK` through Files (`fs::GPU_FIRMWARE`) into this
//! run's own memory. Boot copies each file into the DMA pool, so the pack needs no
//! device mapping; the memory goes back when this run ends (release restarts it).
use sex_pdx::fs as w;
use sex_pdx::memory_region::{QUERY_VIEW, READ};
use sex_pdx::serial_record as log;

const FILES: u32 = 11;
/// Larger than any pinned pack (535.113.01 is about 38 MiB).
const MAX_PACK: u64 = 96 << 20;
const PAGE: u64 = 4096;
const REPLY_MS: u64 = 5000;

/// The pack's bytes, or why not (logged by the caller).
pub fn load() -> Result<&'static [u8], &'static str> {
    let view = super::region(w::CLIENT_SLOT, QUERY_VIEW | READ).ok_or("no_files_region")?;
    if (view.length as usize) < w::PATH_BYTES + w::GPU_FIRMWARE_HEAD + w::GPU_FIRMWARE_MAX { return Err("files_region_small"); }
    let region = view.virtual_address as usize;
    let started = sex_pdx::get_ticks();
    let mut seq = 0u32;
    let mut read = |offset: u64| -> Result<(u64, usize), &'static str> {
        seq = (seq + 1) & 0xFF_FFFF;
        let r = w::Request { seq, kind: w::GPU_FIRMWARE, path_len: 0, offset, length: w::GPU_FIRMWARE_MAX as u64 };
        let a = r.args();
        let deadline = sex_pdx::get_ticks().saturating_add(REPLY_MS);
        loop {
            match sex_pdx::pdx_call_checked(sex_pdx::SLOT_STORAGE, w::OP, a[0], a[1], a[2]) {
                Ok(_) => break,
                Err(sex_pdx::ERR_SERVICE_NOT_READY) if sex_pdx::get_ticks() < deadline => { sex_pdx::sys_yield(); }
                Err(_) => return Err("no_files_route"),
            }
        }
        loop {
            while let Some(m) = sex_pdx::pdx_try_listen_raw(0) {
                if m.type_id == 1 && m.caller_pd == FILES {
                    let Some((s, status, value)) = w::decode_reply(m.arg0) else { continue };
                    if s != seq || status == w::PENDING { continue; }
                    return match status {
                        w::OK => {
                            // SAFETY: this run's side of its own Files region; Files wrote it before replying.
                            let size = unsafe { core::ptr::read_volatile((region + w::PATH_BYTES) as *const u64) };
                            Ok((size, value as usize))
                        }
                        w::NOT_FOUND => Err("pack_not_on_esp"),
                        w::DENIED => Err("files_denied"),
                        _ => Err("files_io"),
                    };
                }
                super::reply_or_reject(m);
            }
            if sex_pdx::get_ticks() > deadline { return Err("files_timeout"); }
            sex_pdx::sys_yield();
        }
    };
    let (size, first) = read(0)?;
    if size == 0 || size > MAX_PACK { return Err("pack_size"); }
    let pages = size.div_ceil(PAGE);
    let mut base = 0u64;
    let mut held = 0u64;
    while held < pages {
        let step = (pages - held).min(sex_pdx::program_memory::MAX_PAGES_PER_CALL);
        let m = sex_pdx::program_memory::grow(step).map_err(|_| "no_memory")?;
        let start = m.end() - step * PAGE;
        if held == 0 { base = start; } else if start != base + held * PAGE { return Err("memory_not_contiguous"); }
        held += step;
    }
    let data = |n: usize| unsafe { core::slice::from_raw_parts((region + w::PATH_BYTES + w::GPU_FIRMWARE_HEAD) as *const u8, n) };
    // SAFETY: `pages` pages this run was just given, contiguous from `base`.
    let out = unsafe { core::slice::from_raw_parts_mut(base as *mut u8, size as usize) };
    out[..first].copy_from_slice(data(first));
    let mut at = first;
    while (at as u64) < size {
        let (again, n) = read(at as u64)?;
        if again != size || n == 0 { return Err("pack_changed"); }
        let n = n.min(size as usize - at);
        out[at..at + n].copy_from_slice(data(n));
        at += n;
    }
    log!("[nvidia.firmware.files] bytes={} pages={} ms={}", size, pages, sex_pdx::get_ticks().saturating_sub(started));
    Ok(out)
}
