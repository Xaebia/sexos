// SPDX-License-Identifier: GPL-3.0-only
//! A program's own entry in `/system/app-permissions.cfg`, asked of Files
//! (`sex_pdx::app_permissions::OP`, `VERB_GET`).
//!
//! `pdx_call_wait` returns once the program's inbox has anything in it; its value is
//! not the answer, which waits in the inbox like every other (x17 v644: Kaleidoscope
//! read that value as the answer, left Files' real answers behind, and its second
//! identical ask never came back). This takes Files' tagged answer itself, keeps what
//! belongs to other tasks in the mailbox, and gives up after a bounded wait, so no ask
//! can hang a program's loop.
use super::{is_answer, mailbox, FILES};
use sex_pdx::app_permissions as ap;

/// How long an ask waits for Files before the caller falls back to its defaults.
pub const GIVE_UP_TICKS: u64 = 5_000;

/// Files' answer to an app-permissions ask: tagged, from Files.
pub fn is_reply(m: &sex_pdx::PdxMessage) -> bool {
    m.type_id == 1 && m.caller_pd == FILES && ap::decode_reply(m.arg0).is_some()
}

/// The program `name`'s effective permissions, or `None` when Files refused the ask,
/// did not answer within [`GIVE_UP_TICKS`], or the name does not fit.
pub fn get(name: &[u8]) -> Option<ap::PermissionReply> {
    let [a0, a1] = sex_pdx::program_store::pack_name(name)?;
    loop {
        match sex_pdx::pdx_call_wait(sex_pdx::SLOT_STORAGE, ap::OP, a0, a1, ap::VERB_GET) {
            (0, _) => break,
            (sex_pdx::ERR_SERVICE_NOT_READY, _) => sex_pdx::sys_yield(),
            _ => return None,
        }
    }
    let give_up = sex_pdx::get_ticks().saturating_add(GIVE_UP_TICKS);
    loop {
        let m = match mailbox::take(is_reply).or_else(|| sex_pdx::pdx_try_listen_raw(0)) {
            Some(m) => m,
            None => {
                if sex_pdx::get_ticks() > give_up {
                    sex_pdx::serial_record!("[app.permissions.timeout] name={} ms={}", core::str::from_utf8(name).unwrap_or("?"), GIVE_UP_TICKS);
                    return None;
                }
                let _ = sex_pdx::sys_wait_self_ticks(2);
                continue;
            }
        };
        if is_reply(&m) { return ap::decode_reply(m.arg0); }
        if is_answer(&m) || m.caller_pd == super::SHELL { mailbox::put(m); }
    }
}
