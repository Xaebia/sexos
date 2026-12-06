// SPDX-License-Identifier: GPL-3.0-only
//! Which of the launcher's programs this machine has (`sex_pdx::config::PRESENT`).
use sex_pdx::program_store as store;

/// Which of 32 launcher entries (`chunk` 0: the first 32, 1: the next) are programs
/// this machine cannot start: a bit each (`sex_pdx::config::PRESENT`). A program counts
/// as here when the store's directory, `/bin` or mounted media has it, the places
/// `try_load` looks. Nothing is loaded. When the store cannot be read, or not one of the
/// launcher's programs is anywhere (a live boot before any install), nothing is called
/// absent: tiles that fail to start beat a launcher that hides everything.
pub fn absent(chunk: usize) -> u32 {
    use sex_pdx::spotlight as launcher;
    let directory = match crate::program_store::read_directory() { Ok(d) => Some(d), Err(store::NOT_FOUND) => None, Err(_) => return 0 };
    let (mut mask, mut any) = (0u64, false);
    for index in 0..launcher::CATALOG_LEN {
        let Some(name) = launcher::needed_program(index) else { continue };
        let here = store::pack_name(name.as_bytes()).is_some_and(|packed| directory.is_some_and(|d| store::find(d, packed).is_some()))
            || crate::fs_service::has_program(name.as_bytes());
        if here { any = true; } else { mask |= 1 << index; }
    }
    if !any { return 0; }
    (mask >> (chunk * launcher::PRESENT_CHUNK)) as u32
}
