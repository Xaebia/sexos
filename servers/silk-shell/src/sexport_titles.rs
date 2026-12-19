// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! SilkShell cached Sexport title manifest discovery & confined launch helper.
//!
//! Queries `SexFiles` on `SHELL_ROUTE_SLOT` when Spotlight/launcher opens. When
//! `/games` and `/store/games` do not exist (upgraded machines, Rule 1), count
//! is `0` with zero allocations, panics, or layout modifications.

use sex_pdx::sexport_titles::{
    self as wire, SexportTitle, MAX_TITLES, OP_LAUNCH_PREP, OP_TITLES_COUNT, OP_TITLE_WORD,
    WIRE_BYTES,
};

static mut TITLES: [SexportTitle; MAX_TITLES] = [SexportTitle::EMPTY; MAX_TITLES];
static mut COUNT: usize = 0;

/// Refreshes the cached Sexport title list from `SexFiles`.
pub unsafe fn refresh() {
    let slot = sex_pdx::program_store::SHELL_ROUTE_SLOT;
    let (status, n) = crate::pdx_call(slot, OP_TITLES_COUNT, 0, 0, 0);
    if status != 0 || n == 0 {
        COUNT = 0;
        return;
    }
    let total = (n as usize).min(MAX_TITLES);
    let mut loaded = 0usize;
    let mut next = [SexportTitle::EMPTY; MAX_TITLES];
    let words = WIRE_BYTES / 8;

    for idx in 0..total {
        let mut raw = [0u8; WIRE_BYTES];
        let mut ok = true;
        for w in 0..words {
            let (st, val) = crate::pdx_call(slot, OP_TITLE_WORD, idx as u64, w as u64, 0);
            if st != 0 {
                ok = false;
                break;
            }
            raw[w * 8..(w + 1) * 8].copy_from_slice(&val.to_le_bytes());
        }
        if !ok {
            continue;
        }
        if let Some(entry) = SexportTitle::decode_bytes(&raw) {
            if entry.is_valid() {
                next[loaded] = entry;
                loaded += 1;
            }
        }
    }

    TITLES = next;
    COUNT = loaded;
    if loaded > 0 {
        sex_pdx::serial_record!("[shell.sexport.titles] count={}", loaded);
    }
}

pub unsafe fn count() -> usize {
    COUNT
}

pub unsafe fn get(idx: usize) -> Option<&'static SexportTitle> {
    if idx < COUNT {
        Some(&(*core::ptr::addr_of!(TITLES))[idx])
    } else {
        None
    }
}

/// Validates path/ID confinement, asks `SexFiles` to prepare `"run <id>"` +
/// confined `/games` & `/store/games` grants for `/data/sexport`, and starts
/// `sexport` cleanly as a SilkShell own program.
pub unsafe fn launch(idx: usize) -> bool {
    let Some(entry) = get(idx) else {
        return false;
    };
    if !entry.is_valid() {
        return false;
    }
    let Some(args) = wire::pack_id_args(entry.id_str()) else {
        return false;
    };
    let (status, prepared) = crate::pdx_call(
        sex_pdx::program_store::SHELL_ROUTE_SLOT,
        OP_LAUNCH_PREP,
        args[0],
        args[1],
        args[2],
    );
    if status != 0 || prepared != 1 {
        sex_pdx::serial_record!(
            "[shell.sexport.launch] id={} ok=0 reason=prep_refused",
            entry.id_str()
        );
        return false;
    }
    let ok = crate::spotlight_glue::start_program("sexport");
    sex_pdx::serial_record!(
        "[shell.sexport.launch] id={} exec={} profile={} ok={}",
        entry.id_str(),
        entry.exec_str(),
        entry.controller_profile_str(),
        ok as u8
    );
    ok
}
