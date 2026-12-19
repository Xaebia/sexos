// SPDX-License-Identifier: GPL-3.0-only
//! Routes live USB & Bluetooth gamepad events (`SexInput` -> focused `App::Program`)
//! and mediates rate-limited rumble / HID output reports (`focused App::Program` -> `SexUSB`).
//!
//! Security boundary:
//! - Controller reports are delivered strictly to the single focused `App::Program` window
//!   (never to background apps, never to desktop, and paused while Spotlight is open).
//! - When focus leaves a game window, `refocus()` detaches every pad from the leaving
//!   program and sends zero-motor stop reports to `SexUSB` so rumble never latches on.
//! - `OP_GAMEPAD_{OUTPUT,FEATURE_SET,FEATURE_GET}` are accepted only from the active
//!   focused program and throttled via [`sex_pdx::gamepad::OutputRateLimiter`].

use crate::*;
use sex_pdx::gamepad::{
    self, OutputRateLimiter, OP_GAMEPAD_ATTACH, OP_GAMEPAD_DETACH, OP_GAMEPAD_FEATURE_GET,
    OP_GAMEPAD_FEATURE_SET, OP_GAMEPAD_OUTPUT, OP_GAMEPAD_REPORT,
};

const MAX_PADS: usize = 8;
static mut PADS: [Option<(i32, u64, u64)>; MAX_PADS] = [None; MAX_PADS];
static mut LAST_REPLAYED: Option<(u32, u32, u8)> = None;
static mut DEST: Option<sex_pdx::clipboard::Participant> = None;
static mut DEST_SURFACE: u64 = u64::MAX;
static mut DEST_SPOTLIGHT: bool = false;
static mut OUTPUT_LIMITER: OutputRateLimiter = OutputRateLimiter::new();

fn pads() -> &'static mut [Option<(i32, u64, u64)>; MAX_PADS] {
    unsafe { &mut *core::ptr::addr_of_mut!(PADS) }
}

unsafe fn stop_all_motors() {
    for p in pads().iter().flatten() {
        let info = gamepad::unpack_attach(p.1, p.2);
        let (pkt, len) = gamepad::stop_rumble_report(info.vendor, info.product, info.bus);
        let chunks = pkt[..len].chunks(8);
        let total_chunks = chunks.len();
        for (idx, chunk) in chunks.enumerate() {
            let eof = idx + 1 == total_chunks;
            let (a0, a1, a2) =
                gamepad::pack_output_chunk(info.dev_id, info.bus, len, idx, chunk, eof);
            let _ = pdx_call_checked(
                sex_pdx::boot_routes::SLOT_SHELL_USB,
                OP_GAMEPAD_OUTPUT,
                a0,
                a1,
                a2,
            );
        }
    }
}

fn send_attached_to(dest: sex_pdx::clipboard::Participant) {
    let mut mask = 0u8;
    for (idx, p) in pads().iter().enumerate() {
        if let Some((_, a0, a1)) = *p {
            let _ = pdx_call(dest.route, OP_GAMEPAD_ATTACH, a0, a1, 0);
            mask |= 1 << idx;
        }
    }
    unsafe {
        LAST_REPLAYED = Some((dest.subject.pd, dest.subject.task, mask));
    }
}

/// Synchronizes active gamepad recipient with SilkShell window focus & Spotlight overlay.
pub(crate) unsafe fn refocus() {
    let surface = crate::FOCUSED_SURFACE_ID;
    let spot = crate::spotlight_glue::is_open();
    if DEST_SURFACE == surface && DEST_SPOTLIGHT == spot {
        return;
    }
    DEST_SURFACE = surface;
    DEST_SPOTLIGHT = spot;
    let cand = focused_program_participant();
    let next = if gamepad::shell_input_delivery_allowed(cand.map(|d| d.subject.pd), spot) {
        cand
    } else {
        None
    };
    let old = DEST;
    if next == old {
        return;
    }
    if let Some(prev) = old {
        for p in pads().iter().flatten() {
            let _ = pdx_call(prev.route, OP_GAMEPAD_DETACH, p.0 as u32 as u64, 0, 0);
        }
        stop_all_motors();
    }
    LAST_REPLAYED = None;
    OUTPUT_LIMITER.reset();
    DEST = next;
    if let Some(d) = next {
        send_attached_to(d);
    }
}

pub(crate) unsafe fn receive(msg: &sex_pdx::PdxMessage) -> bool {
    match msg.type_id {
        OP_GAMEPAD_ATTACH => {
            if !gamepad::shell_input_caller_allowed(msg.caller_pd, msg.caller_task) {
                return true;
            }
            let dev_id = msg.arg1 as u32 as i32;
            let table = pads();
            if let Some(idx) = table
                .iter()
                .position(|s| s.is_some_and(|(id, _, _)| id == dev_id))
                .or_else(|| table.iter().position(|s| s.is_none()))
            {
                table[idx] = Some((dev_id, msg.arg0, msg.arg1));
            }
            LAST_REPLAYED = None;
            refocus();
            if let Some(dest) = DEST {
                send_attached_to(dest);
            }
            true
        }
        OP_GAMEPAD_DETACH => {
            if !gamepad::shell_input_caller_allowed(msg.caller_pd, msg.caller_task) {
                return true;
            }
            let dev_id = msg.arg0 as u32 as i32;
            for slot in pads().iter_mut() {
                if slot.is_some_and(|(id, _, _)| id == dev_id) {
                    *slot = None;
                }
            }
            LAST_REPLAYED = None;
            refocus();
            if let Some(dest) = DEST {
                let _ = pdx_call(dest.route, OP_GAMEPAD_DETACH, msg.arg0, 0, 0);
            }
            true
        }
        OP_GAMEPAD_REPORT => {
            if !gamepad::shell_input_caller_allowed(msg.caller_pd, msg.caller_task) {
                return true;
            }
            refocus();
            // Drop cleanly when no game/program window has active focus (no background spying).
            if let Some(dest) = DEST {
                let cur_mask: u8 = pads()
                    .iter()
                    .enumerate()
                    .fold(0u8, |m, (i, p)| if p.is_some() { m | (1 << i) } else { m });
                if LAST_REPLAYED != Some((dest.subject.pd, dest.subject.task, cur_mask)) {
                    send_attached_to(dest);
                }
                let _ = pdx_call(dest.route, OP_GAMEPAD_REPORT, msg.arg0, msg.arg1, msg.arg2);
            }
            true
        }
        OP_GAMEPAD_OUTPUT | OP_GAMEPAD_FEATURE_SET | OP_GAMEPAD_FEATURE_GET => {
            refocus();
            let focused = DEST.map(|d| (d.subject.pd, d.subject.task));
            let limiter = &mut *core::ptr::addr_of_mut!(OUTPUT_LIMITER);
            if !gamepad::shell_program_output_caller_allowed(msg.caller_pd, msg.caller_task, focused)
                || !limiter.check_and_record(sex_pdx::get_ticks(), msg.caller_pd, msg.caller_task)
            {
                let _ = pdx_reply(msg.caller_pd, u64::MAX);
                return true;
            }
            let status = pdx_call_checked(
                sex_pdx::boot_routes::SLOT_SHELL_USB,
                msg.type_id,
                msg.arg0,
                msg.arg1,
                msg.arg2,
            );
            let _ = pdx_reply(msg.caller_pd, status.unwrap_or(u64::MAX));
            true
        }
        _ => false,
    }
}
