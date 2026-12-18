// SPDX-License-Identifier: GPL-3.0-only
//! Routes live USB & Bluetooth gamepad events (`SexInput` -> focused `App::Program`)
//! and mediates rumble / HID output reports (`focused App::Program` -> `SexUSB`).

use crate::*;
use sex_pdx::gamepad::{
    OP_GAMEPAD_ATTACH, OP_GAMEPAD_DETACH, OP_GAMEPAD_FEATURE_GET, OP_GAMEPAD_FEATURE_SET,
    OP_GAMEPAD_OUTPUT, OP_GAMEPAD_REPORT,
};

const MAX_PADS: usize = 8;
static mut PADS: [Option<(i32, u64, u64)>; MAX_PADS] = [None; MAX_PADS];
static mut LAST_REPLAYED: Option<(u32, u32, u8)> = None;

fn pads() -> &'static mut [Option<(i32, u64, u64)>; MAX_PADS] {
    unsafe { &mut *core::ptr::addr_of_mut!(PADS) }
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

pub(crate) unsafe fn receive(msg: &sex_pdx::PdxMessage) -> bool {
    match msg.type_id {
        OP_GAMEPAD_ATTACH => {
            if msg.caller_pd != sex_pdx::shell_ready::INPUT_PD_ID
                || msg.caller_task != sex_pdx::shell_ready::INPUT_PD_ID
            {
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
            if let Some(dest) = focused_program_participant() {
                send_attached_to(dest);
            }
            true
        }
        OP_GAMEPAD_DETACH => {
            if msg.caller_pd != sex_pdx::shell_ready::INPUT_PD_ID
                || msg.caller_task != sex_pdx::shell_ready::INPUT_PD_ID
            {
                return true;
            }
            let dev_id = msg.arg0 as u32 as i32;
            for slot in pads().iter_mut() {
                if slot.is_some_and(|(id, _, _)| id == dev_id) {
                    *slot = None;
                }
            }
            LAST_REPLAYED = None;
            if let Some(dest) = focused_program_participant() {
                let _ = pdx_call(dest.route, OP_GAMEPAD_DETACH, msg.arg0, 0, 0);
            }
            true
        }
        OP_GAMEPAD_REPORT => {
            if msg.caller_pd != sex_pdx::shell_ready::INPUT_PD_ID
                || msg.caller_task != sex_pdx::shell_ready::INPUT_PD_ID
            {
                return true;
            }
            if let Some(dest) = focused_program_participant() {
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
            // Pure caller check: only the live focused App::Program may send rumble/HID output.
            let allowed = focused_program_participant().is_some_and(|dest| {
                dest.subject.pd == msg.caller_pd && dest.subject.task == msg.caller_task
            });
            if !allowed {
                let _ = pdx_reply(msg.caller_pd, u64::MAX);
                return true;
            }
            if msg.type_id == OP_GAMEPAD_FEATURE_GET {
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
