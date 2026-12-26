// SPDX-License-Identifier: GPL-3.0-only
//! The Save/Open dialog & Collar FileChooser Portal.
//!
//! Handles:
//! 1) `OP_PICKER_SHOW` / `OP_PICKER_DONE` for `sex_app::files::pick` programs.
//! 2) `OP_FILE_CHOOSER` / `OP_FILE_CHOOSER_DATA` / `OP_FILE_CHOOSER_REPLY` /
//!    `OP_FILE_CHOOSER_CANCEL` for confined PD programs via [`PortalBroker`],
//!    bringing up Loom, committing `@/canonical/path` grants to `sexfiles` via
//!    `OP_FILE_CHOOSER_GRANT`, and returning scoped `ChooserReply` grants to caller.

use super::*;
use sex_pdx::file_chooser::{
    pack_multi_data_chunk, ChooserMode, ChooserReply, ChooserRequest, ChooserStatus,
    MultiPathAssembler, PathChunkAssembler, PortalBroker, MAX_REPLY_GRANTS, OP_FILE_CHOOSER,
    OP_FILE_CHOOSER_CANCEL, OP_FILE_CHOOSER_DATA, OP_FILE_CHOOSER_GRANT, OP_FILE_CHOOSER_REPLY,
    OP_PICKER_DONE, OP_PICKER_SHOW,
};

/// The asking run (target, task) and its window.
static mut ASKER: Option<(u32, u32, u64)> = None;
/// Shell started Loom for this question: it is put away again afterwards.
static mut STARTED: bool = false;
/// Loom must still be started (Shell was busy reading another program): until this tick.
static mut START_UNTIL: u64 = 0;
/// Shell started Loom for the question at this tick and is waiting for its window (0: not).
static mut WINDOW_DUE: u64 = 0;
/// Loom's frame floated for this question, and whether it was floating before.
static mut FLOATED: Option<(u32, bool)> = None;

/// Collar FileChooser Portal broker (`OP_FILE_CHOOSER*`).
static mut PORTAL: PortalBroker = PortalBroker::new();
static mut SHELL_EPOCH: u64 = 1;
static mut PENDING_TO_LOOM: Option<ChooserRequest> = None;
static mut SUGGEST_CALLER: u32 = 0;
static mut SUGGEST_ASM: PathChunkAssembler = PathChunkAssembler::EMPTY;
static mut REPLY_ASM: MultiPathAssembler = MultiPathAssembler::EMPTY;

unsafe fn loom_target() -> Option<u32> {
    APP_CUSTODY
        .iter()
        .flatten()
        .find(|e| !e.dead && !e.retired && crate::program_notify::name(e.target) == Some("loom"))
        .map(|e| e.target)
}

unsafe fn route_of(pd: u32) -> Option<u64> {
    sex_pdx::app_catalog::by_target(pd).map(|r| r.route_slot)
}

unsafe fn send_chooser_to_loom(req: &ChooserRequest) -> bool {
    let Some(loom_pd) = loom_target() else { return false };
    let Some(slot) = route_of(loom_pd) else { return false };
    let sugg = req.suggested_name();
    if !sugg.is_empty() {
        let total = sugg.len() as u16;
        for (idx, chunk) in sugg.chunks(16).enumerate() {
            let d = pack_multi_data_chunk(req.sequence, 0, idx as u8, total, chunk);
            let _ = sex_pdx::pdx_call_checked(slot, OP_FILE_CHOOSER_DATA, d[0], d[1], d[2]);
        }
    }
    let args = req.wire_open();
    sex_pdx::pdx_call_checked(slot, OP_FILE_CHOOSER, args[0], args[1], args[2]).is_ok()
}

unsafe fn register_grants_with_sexfiles(reply: &ChooserReply) -> bool {
    if reply.status != ChooserStatus::Granted {
        return true;
    }
    let files_slot = sex_pdx::program_store::SHELL_ROUTE_SLOT;
    for (grant_idx, g) in reply.grants().iter().enumerate() {
        let tok = g.as_bytes();
        let total = tok.len() as u16;
        for (chunk_idx, chunk) in tok.chunks(16).enumerate() {
            let d = pack_multi_data_chunk(
                reply.sequence,
                grant_idx as u8,
                chunk_idx as u8,
                total,
                chunk,
            );
            if sex_pdx::pdx_call_checked(files_slot, OP_FILE_CHOOSER_DATA, d[0], d[1], d[2])
                .is_err()
            {
                return false;
            }
        }
        let meta = (reply.mode as u64) | ((grant_idx as u64) << 8) | ((tok.len() as u64) << 16);
        match sex_pdx::pdx_call(files_slot, OP_FILE_CHOOSER_GRANT, reply.target_pd as u64, meta, reply.sequence as u64) {
            (0, word) if word == sex_pdx::fs::OK as u64 => {}
            _ => return false,
        }
    }
    true
}

unsafe fn send_reply_to_caller(reply: &ChooserReply) {
    let Some(slot) = route_of(reply.target_pd) else { return };
    if reply.status == ChooserStatus::Granted {
        for (grant_idx, g) in reply.grants().iter().enumerate() {
            let tok = g.as_bytes();
            let total = tok.len() as u16;
            for (chunk_idx, chunk) in tok.chunks(16).enumerate() {
                let d = pack_multi_data_chunk(
                    reply.sequence,
                    grant_idx as u8,
                    chunk_idx as u8,
                    total,
                    chunk,
                );
                let _ = sex_pdx::pdx_call_checked(slot, OP_FILE_CHOOSER_DATA, d[0], d[1], d[2]);
            }
        }
    }
    let w = reply.wire_summary();
    let _ = sex_pdx::pdx_call_checked(slot, OP_FILE_CHOOSER_REPLY, w[0], w[1], w[2]);
}

unsafe fn dismiss_loom_for_asker(target: u32, task: u32, surface: u64) {
    if ASKER.is_some_and(|(t, k, _)| t == target && k == task) {
        ASKER = None;
        START_UNTIL = 0;
        WINDOW_DUE = 0;
        let put_away = STARTED
            && loom_surface()
                .and_then(|sid| frame_for_surface(sid))
                .is_some_and(|f| minimize_frame(f));
        unfloat_loom();
        STARTED = false;
        if let Some(f) = frame_for_surface(surface) {
            if frame_is_minimized(f) {
                restore_minimized_frame(f);
            }
        }
        let back = surface_is_alive(surface) && try_set_focus(surface);
        sex_pdx::serial_record!(
            "[shell.picker.done] target={} focus_back={} loom_put_away={}",
            target,
            back as u8,
            put_away as u8
        );
    }
}

pub(crate) unsafe fn receive(msg: &sex_pdx::PdxMessage) -> bool {
    if msg.type_id == OP_FILE_CHOOSER {
        let Some((seq, mode, read_only, _fcnt, _slen, caller_pd)) =
            ChooserRequest::decode_open([msg.arg0, msg.arg1, msg.arg2])
        else {
            sex_pdx::serial_record!("[shell.chooser.denied] caller={} reason=bad_wire", msg.caller_pd);
            return true;
        };
        if caller_pd != msg.caller_pd {
            sex_pdx::serial_record!("[shell.chooser.denied] caller={} forged_pd={}", msg.caller_pd, caller_pd);
            return true;
        }
        let Some(entry) = APP_CUSTODY.iter().flatten().find(|e| e.target == msg.caller_pd && !e.dead) else {
            sex_pdx::serial_record!("[shell.chooser.denied] caller={} reason=no_window", msg.caller_pd);
            return true;
        };
        let Some(mut req) = ChooserRequest::new(seq, caller_pd, mode).and_then(|r| r.with_read_only(read_only)) else {
            return true;
        };
        if SUGGEST_CALLER == msg.caller_pd
            && SUGGEST_ASM.sequence == seq
            && SUGGEST_ASM.is_complete()
        {
            if let Some(sugg) = SUGGEST_ASM.as_complete_bytes() {
                if let Some(r) = req.with_suggested_name(sugg) {
                    req = r;
                }
            }
            SUGGEST_ASM.reset(0, 0);
            SUGGEST_CALLER = 0;
        }
        let broker = &mut *core::ptr::addr_of_mut!(PORTAL);
        if let Err(st) = broker.open(msg.caller_pd, req) {
            let epoch = SHELL_EPOCH;
            if let Some(reply) = ChooserReply::non_grant(seq, caller_pd, mode, st, epoch) {
                send_reply_to_caller(&reply);
            }
            return true;
        }
        ASKER = Some((entry.target, entry.task, entry.surface));
        STARTED = false;
        START_UNTIL = 0;
        unfloat_loom();
        let focused = focus_loom();
        if focused {
            float_loom();
        } else {
            START_UNTIL = sex_pdx::get_ticks().saturating_add(5_000);
            start_loom();
        }
        if !send_chooser_to_loom(&req) {
            PENDING_TO_LOOM = Some(req);
        }
        sex_pdx::serial_record!(
            "[shell.chooser.open] caller={} seq={} mode={:?}",
            caller_pd,
            seq,
            mode
        );
        return true;
    }

    if msg.type_id == OP_FILE_CHOOSER_DATA {
        if loom_target() == Some(msg.caller_pd) {
            let _ = (*core::ptr::addr_of_mut!(REPLY_ASM)).push([msg.arg0, msg.arg1, msg.arg2]);
        } else if APP_CUSTODY.iter().flatten().any(|e| e.target == msg.caller_pd && !e.dead) {
            // Track suggestion data only per live non-Loom caller so idle apps cannot overwrite active Loom data.
            if SUGGEST_CALLER != msg.caller_pd {
                SUGGEST_CALLER = msg.caller_pd;
                SUGGEST_ASM.reset(0, 0);
            }
            let _ = (*core::ptr::addr_of_mut!(SUGGEST_ASM)).push([msg.arg0, msg.arg1, msg.arg2]);
        }
        return true;
    }

    if msg.type_id == OP_FILE_CHOOSER_CANCEL {
        let seq = msg.arg0 as u32;
        let epoch = SHELL_EPOCH;
        let broker = &mut *core::ptr::addr_of_mut!(PORTAL);
        if let Some(reply) = broker.cancel(msg.caller_pd, seq, epoch) {
            if PENDING_TO_LOOM.is_some_and(|r| r.caller_pd == msg.caller_pd && r.sequence == seq) {
                PENDING_TO_LOOM = None;
            }
            if let Some((t, k, s)) = ASKER.filter(|(t, _, _)| *t == msg.caller_pd) {
                dismiss_loom_for_asker(t, k, s);
            }
            send_reply_to_caller(&reply);
            sex_pdx::serial_record!("[shell.chooser.cancel] caller={} seq={}", msg.caller_pd, seq);
        }
        return true;
    }

    if msg.type_id == OP_FILE_CHOOSER_REPLY {
        // Only the running Loom may submit a user file-chooser decision.
        if loom_target() != Some(msg.caller_pd) {
            sex_pdx::serial_record!("[shell.chooser.reply.denied] caller={}", msg.caller_pd);
            return true;
        }
        let Some((seq, mode, status, grant_count, target_pd, _)) =
            ChooserReply::decode_summary([msg.arg0, msg.arg1, msg.arg2])
        else {
            return true;
        };
        let epoch = SHELL_EPOCH;
        SHELL_EPOCH = SHELL_EPOCH.wrapping_add(1).max(1);
        let broker = &mut *core::ptr::addr_of_mut!(PORTAL);
        let reply = if status == ChooserStatus::Granted {
            let reply_asm = &mut *core::ptr::addr_of_mut!(REPLY_ASM);
            let n_grants = (grant_count as usize).min(MAX_REPLY_GRANTS);
            let mut slices: [&[u8]; MAX_REPLY_GRANTS] = [&[][..]; MAX_REPLY_GRANTS];
            let mut is_dirs = [false; MAX_REPLY_GRANTS];
            let mut valid_all = n_grants > 0 && reply_asm.sequence == seq;
            if valid_all {
                for idx in 0..n_grants {
                    if let Some(tok) = reply_asm.slot_bytes(seq, idx) {
                        slices[idx] = tok;
                        is_dirs[idx] = mode == ChooserMode::PickFolder;
                    } else {
                        valid_all = false;
                        break;
                    }
                }
            }
            let res = if valid_all {
                broker.complete(target_pd, seq, epoch, &slices[..n_grants], &is_dirs[..n_grants])
            } else {
                let _ = broker.cancel(target_pd, seq, epoch);
                Err(ChooserStatus::Denied)
            };
            reply_asm.reset(0);
            match res {
                Ok(r) if register_grants_with_sexfiles(&r) => Some(r),
                Ok(_) => ChooserReply::non_grant(seq, target_pd, mode, ChooserStatus::Denied, epoch),
                Err(st) => ChooserReply::non_grant(seq, target_pd, mode, st, epoch),
            }
        } else {
            let _ = broker.cancel(target_pd, seq, epoch);
            ChooserReply::non_grant(seq, target_pd, mode, status, epoch)
        };
        if let Some(r) = reply {
            if let Some((t, k, s)) = ASKER.filter(|(t, _, _)| *t == target_pd) {
                dismiss_loom_for_asker(t, k, s);
            }
            send_reply_to_caller(&r);
            sex_pdx::serial_record!(
                "[shell.chooser.reply] target={} seq={} status={:?} grants={}",
                target_pd,
                seq,
                r.status,
                r.grant_count
            );
        }
        return true;
    }

    if msg.type_id != OP_PICKER_SHOW && msg.type_id != OP_PICKER_DONE { return false; }
    sex_pdx::serial_record!("[shell.picker.recv] op={:#x} caller={}/{} mode={}", msg.type_id, msg.caller_pd, msg.caller_task, msg.arg2);
    // Only the run itself speaks for its window.
    if msg.arg0 != msg.caller_pd as u64 || msg.arg1 != msg.caller_task as u64 {
        sex_pdx::serial_record!("[shell.picker.ignored] why=not-self caller={}/{} says={}/{}", msg.caller_pd, msg.caller_task, msg.arg0, msg.arg1);
        if msg.type_id == OP_PICKER_SHOW { shell_notice(b"Save/Open box: the asking window could not be matched (task)", 1); }
        return true;
    }
    let Some(entry) = APP_CUSTODY.iter().flatten().find(|e| e.target == msg.caller_pd && e.task == msg.caller_task && !e.dead) else {
        sex_pdx::serial_record!("[shell.picker.ignored] why=no-window caller={}/{}", msg.caller_pd, msg.caller_task);
        if msg.type_id == OP_PICKER_SHOW { shell_notice(b"Save/Open box: the asking program has no window here", 1); }
        return true;
    };
    let (target, task, surface) = (entry.target, entry.task, entry.surface);
    if crate::program_notify::name(target) == Some("loom") { return true; }
    if msg.type_id == OP_PICKER_SHOW {
        ASKER = Some((target, task, surface));
        STARTED = false;
        START_UNTIL = 0;
        unfloat_loom();
        let focused = focus_loom();
        if focused { float_loom(); }
        if !focused { START_UNTIL = sex_pdx::get_ticks().saturating_add(5_000); start_loom(); }
        sex_pdx::serial_record!("[shell.picker.show] target={} mode={} loom_focused={} started={}", target, msg.arg2, focused as u8, STARTED as u8);
        return true;
    }
    dismiss_loom_for_asker(target, task, surface);
    true
}

/// From the main loop: a Loom that could not be started at once is started when Shell can.
pub(crate) unsafe fn poll() {
    if let Some(req) = PENDING_TO_LOOM {
        if send_chooser_to_loom(&req) {
            PENDING_TO_LOOM = None;
        }
    }
    if ASKER.is_none() { return; }
    // A Loom started for the question floats as soon as its window is there.
    if FLOATED.is_none() && loom_surface().is_some() { float_loom(); }
    if WINDOW_DUE != 0 {
        if loom_surface().is_some() { WINDOW_DUE = 0; sex_pdx::serial_record!("[shell.picker.window] up=1"); }
        else if sex_pdx::get_ticks() > WINDOW_DUE {
            WINDOW_DUE = 0;
            sex_pdx::serial_record!("[shell.picker.window] up=0 reading={}", PROGRAM_READING as u8);
            shell_notice(b"Loom was started for Save/Open but no window came up", 1);
        }
    }
    if START_UNTIL == 0 { return; }
    if sex_pdx::get_ticks() > START_UNTIL {
        START_UNTIL = 0;
        let why = busy_reason();
        sex_pdx::serial_record!("[shell.picker.start.failed] why={}", why);
        let mut text = [0u8; 96];
        let mut n = 0;
        for &b in b"Could not open Loom for Save/Open: ".iter().chain(why.as_bytes()) { if n < text.len() { text[n] = b; n += 1; } }
        shell_notice(&text[..n], 1);
        return;
    }
    start_loom();
}

/// Why Shell cannot start a program now, in words for the notice.
unsafe fn busy_reason() -> &'static str {
    if PROGRAM_READING { "still reading another program" }
    else if restricted_routes::busy() { "a helper is starting" }
    else if PROGRAM_REBIRTH.is_some() { "a program is restarting" }
    else if LAUNCH_ASKER.is_some() { "another launch is waiting" }
    else if RECORD_SPAWN_WANTED != 0 { "copies are starting" }
    else if program_free_row().is_none() { "no free program row" }
    else { "the program store refused loom" }
}

unsafe fn start_loom() {
    if loom_surface().is_some() { START_UNTIL = 0; let _ = focus_loom(); return; }
    let Some(name) = sex_pdx::program_store::pack_name(b"loom") else {
        START_UNTIL = 0;
        sex_pdx::serial_record!("[shell.picker.start.failed] why=no-name");
        shell_notice(b"Could not open Loom for Save/Open: no program named loom", 1);
        return;
    };
    if program_start_own(name) { STARTED = true; START_UNTIL = 0; WINDOW_DUE = sex_pdx::get_ticks().saturating_add(8_000); sex_pdx::serial_record!("[shell.picker.start] asked=1"); }
}

/// The running Loom's window.
unsafe fn loom_surface() -> Option<u64> {
    APP_CUSTODY.iter().flatten()
        .find(|e| !e.dead && !e.retired && crate::program_notify::name(e.target) == Some("loom"))
        .map(|e| e.surface)
        .filter(|sid| surface_is_alive(*sid))
}

/// Shows and focuses a running Loom window. False when Loom is not running.
unsafe fn focus_loom() -> bool {
    let Some(sid) = loom_surface() else { return false };
    if let Some(f) = frame_for_surface(sid) { if frame_is_minimized(f) { restore_minimized_frame(f); } }
    try_set_focus(sid)
}

/// Floats Loom centred over the desktop and gives the tiled windows their room back.
unsafe fn float_loom() {
    let Some(sid) = loom_surface() else { return };
    let Some(fid) = frame_for_surface(sid) else { return };
    if frame_is_zoomed(fid) { FLOATED = Some((fid, true)); return; }
    let was = wm_frame_flags(fid).is_some_and(|f| f & FRAME_FLAG_FLOATING != 0);
    FLOATED = Some((fid, was));
    if !was {
        set_frame_floating(fid, true);
        wm_place_floating(fid, 70);
        tile_active_scene_frames();
    }
    let _ = try_set_focus(sid);
    sex_pdx::serial_record!("[shell.picker.float] frame={} was_floating={}", fid, was as u8);
}

/// Puts a Loom that was tiled before the question back under the tiling.
unsafe fn unfloat_loom() {
    let Some((fid, was)) = FLOATED.take() else { return };
    if !was && wm_frame_flags(fid).is_some() {
        set_frame_floating(fid, false);
        tile_active_scene_frames();
    }
}
