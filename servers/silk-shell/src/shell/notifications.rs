// SPDX-License-Identifier: GPL-3.0-only
//! Notifications and Shell notices.
use crate::*;

static mut NOTIFY_ASSEMBLER: sex_pdx::notify::Assembler = sex_pdx::notify::Assembler::new();
pub(crate) static mut NOTIFY_RING: [sex_pdx::notify::Text; NOTIFY_HISTORY] = [sex_pdx::notify::Text::EMPTY; NOTIFY_HISTORY];

pub(crate) fn notify_sender_name(pd: u16) -> &'static str {
    match sex_pdx::app_catalog::by_target(pd as u32).map(|r| r.app) {
        Some(sex_pdx::app_catalog::App::Spindle) => "Whorl",
        Some(sex_pdx::app_catalog::App::Quil) => "Quil",
        Some(sex_pdx::app_catalog::App::Browser) => "Browser",
        Some(sex_pdx::app_catalog::App::Program) => "Program",
        None => "System",
    }
}
/// Forgets every kept notification (the Notification Center's Clear all).
pub(crate) unsafe fn notify_clear_history() {
    NOTIFY_TOTAL = 0;
    NOTIFY_RING = [sex_pdx::notify::Text::EMPTY; NOTIFY_HISTORY];
}
/// Newest first.
pub(crate) unsafe fn notify_history() -> impl Iterator<Item = &'static sex_pdx::notify::Text> {
    let ring = &*core::ptr::addr_of!(NOTIFY_RING);
    let total = NOTIFY_TOTAL;
    (0..total.min(NOTIFY_HISTORY)).map(move |i| &ring[(total - 1 - i) % NOTIFY_HISTORY])
}
/// True when Display took every chunk.
pub(crate) unsafe fn notify_panel(text: &[u8]) -> bool {
    sex_pdx::notify::chunks(text, 0, 0, 0)
        .all(|(w, a, b)| pdx_call(SLOT_DISPLAY, sex_pdx::notify::OP_PANEL_NOTICE, w, a, b).0 == 0)
}
/// While composing with an input method, the panel shows the letters and the
/// candidates for them (`nihao  1 你好 ...`).
pub(crate) unsafe fn keyboard_preedit_notice() -> bool {
    let mut text = [0u8; 160];
    let n = keyboard_layout::preedit_line(&mut text);
    // An empty line ends the notice: the pre-edit was committed or dropped.
    notify_panel(&text[..n])
}
/// The panel names the keyboard layout just chosen, e.g. "Keyboard: DE  German".
pub(crate) unsafe fn keyboard_layout_notice(label: &str, title: &str) -> bool {
    let mut text = [0u8; 64];
    let mut n = 0;
    for part in [b"Keyboard: ".as_slice(), label.as_bytes(), b"  ", title.as_bytes()] {
        let take = part.len().min(text.len() - n);
        text[n..n + take].copy_from_slice(&part[..take]);
        n += take;
    }
    sex_pdx::serial_record!("[shell.keyboard.layout] label={} title={}", label, title);
    notify_panel(&text[..n])
}

/// A notice from the Shell itself ("System"), kept in history like Bell's.
pub(crate) unsafe fn shell_notice(text: &[u8], urgency: u8) {
    let mut t = sex_pdx::notify::Text::EMPTY;
    let n = text.len().min(sex_pdx::notify::TEXT_MAX);
    t.bytes[..n].copy_from_slice(&text[..n]);
    t.len = n as u8; t.urgency = urgency;
    NOTIFY_RING[NOTIFY_TOTAL % NOTIFY_HISTORY] = t;
    NOTIFY_TOTAL += 1;
    notify_center_glue::history_changed();
    let mut line = [0u8; sex_pdx::notify::TEXT_MAX];
    let mut k = 0;
    for &b in b"System: ".iter().chain(t.summary()) { if k < line.len() { line[k] = b; k += 1; } }
    notify_panel(&line[..k]);
    NOTIFY_NOTICE_UNTIL = sex_pdx::get_ticks() + NOTIFY_SHOW_TICKS;
    if bell_frame_id().is_some() { bell_render_lane_text(); }
}

static mut PENDING_TB_ROUTE: Option<u64> = None;

pub(crate) unsafe fn tb_approval_receive(msg: &sex_pdx::PdxMessage) -> bool {
    if msg.type_id != sex_pdx::usb_auth::OP_TBT_PROMPT || msg.caller_pd != sex_pdx::usb_auth::USB_PD {
        return false;
    }
    PENDING_TB_ROUTE = Some(msg.arg0);
    shell_notice(b"Thunderbolt PCIe device wants access: Super+Y approve, Super+N deny", 2);
    sex_pdx::serial_record!("[shell.tb.prompt] route={:#x}", msg.arg0);
    true
}

pub(crate) unsafe fn tb_approval_key(code: u8) -> bool {
    let Some(route) = PENDING_TB_ROUTE else { return false };
    let approve = match code { 0x15 => true, 0x31 => false, _ => return false };
    PENDING_TB_ROUTE = None;
    let (status, _) = pdx_call(
        sex_pdx::boot_routes::SLOT_SHELL_USB,
        sex_pdx::usb_auth::OP_TBT_APPROVAL,
        route,
        approve as u64,
        0,
    );
    sex_pdx::serial_record!("[shell.tb.decision] route={:#x} approve={} status={:#x}", route, approve as u8, status);
    shell_notice(if approve { b"Thunderbolt device approved" } else { b"Thunderbolt device denied" }, 1);
    true
}

#[derive(Clone, Copy)]
struct PendingUsbAuth {
    caller_pd: u32,
    sent_at: u64,
}

static mut PENDING_USB_AUTH: [Option<PendingUsbAuth>; 8] = [None; 8];
static mut PENDING_FIDO_STAGER: Option<(u32, u64)> = None;

/// Mediates `OP_USB_FIDO` and `OP_USB_FINGERPRINT` between authorized desktop clients
/// (`Settings`, `Spindle`, `Web`/`Browser`) and `SexUSB` over `SLOT_SHELL_USB`.
pub(crate) unsafe fn usb_auth_receive(msg: &sex_pdx::PdxMessage) -> bool {
    use sex_pdx::app_catalog::{self, App};
    use sex_pdx::usb_auth::{
        FIDO_GET_ASSERTION, FIDO_HASH_HI, FIDO_HASH_LO, FIDO_MAKE_CREDENTIAL, FP_STATUS,
        OP_USB_FIDO, OP_USB_FINGERPRINT, USB_PD,
    };

    if msg.type_id == 1 && msg.caller_pd == USB_PD {
        let now = sex_pdx::get_ticks();
        let queue = &mut *core::ptr::addr_of_mut!(PENDING_USB_AUTH);
        for slot in queue.iter_mut() {
            if let Some(p) = *slot {
                *slot = None;
                if now.saturating_sub(p.sent_at) < 2_000 {
                    let _ = pdx_reply(p.caller_pd, msg.arg0);
                    return true;
                }
            }
        }
        return true;
    }

    if msg.type_id != OP_USB_FIDO && msg.type_id != OP_USB_FINGERPRINT {
        return false;
    }

    let app = app_catalog::by_target(msg.caller_pd).map(|r| r.app);
    let allowed = if msg.type_id == OP_USB_FIDO {
        msg.caller_pd == sex_pdx::shell_ready::SHELL_PD_ID
            || matches!(app, Some(App::Browser | App::Program | App::Spindle))
    } else if msg.arg0 == FP_STATUS {
        msg.caller_pd == sex_pdx::shell_ready::SHELL_PD_ID
            || matches!(app, Some(App::Program | App::Spindle))
    } else {
        matches!(app, Some(App::Program | App::Spindle))
    };

    if !allowed {
        sex_pdx::serial_record!(
            "[shell.usb_auth.refused] caller={} op={:#x} sub={}",
            msg.caller_pd, msg.type_id, msg.arg0
        );
        let _ = pdx_reply(msg.caller_pd, u64::MAX);
        return true;
    }

    let now = sex_pdx::get_ticks();
    if msg.type_id == OP_USB_FIDO
        && matches!(msg.arg0, FIDO_HASH_LO | FIDO_HASH_HI | FIDO_MAKE_CREDENTIAL | FIDO_GET_ASSERTION)
    {
        if let Some((owner, ts)) = PENDING_FIDO_STAGER {
            if now.saturating_sub(ts) < 2_000 && owner != msg.caller_pd {
                let _ = pdx_reply(msg.caller_pd, u64::MAX);
                return true;
            }
        }
        if matches!(msg.arg0, FIDO_HASH_LO | FIDO_HASH_HI) {
            PENDING_FIDO_STAGER = Some((msg.caller_pd, now));
        } else {
            PENDING_FIDO_STAGER = None;
        }
    }
    let queue = &mut *core::ptr::addr_of_mut!(PENDING_USB_AUTH);
    for slot in queue.iter_mut() {
        if slot.is_some_and(|p| now.saturating_sub(p.sent_at) >= 2_000) {
            *slot = None;
        }
    }
    let Some(free_slot) = queue.iter_mut().find(|s| s.is_none()) else {
        let _ = pdx_reply(msg.caller_pd, u64::MAX);
        return true;
    };

    if pdx_call_checked(
        sex_pdx::boot_routes::SLOT_SHELL_USB,
        msg.type_id,
        msg.arg0,
        msg.arg1,
        msg.arg2,
    )
    .is_ok()
    {
        *free_slot = Some(PendingUsbAuth { caller_pd: msg.caller_pd, sent_at: now });
    } else {
        let _ = pdx_reply(msg.caller_pd, u64::MAX);
    }
    true
}

pub(crate) unsafe fn notification_receive(msg: &sex_pdx::PdxMessage) -> bool {
    if msg.type_id != sex_pdx::notify::OP_NOTIFICATION { return false; }
    if msg.caller_pd != NOTIFY_BELL_PD {
        sex_pdx::serial_record!("[shell.notify.reject] caller_pd={} reason=not_bell", msg.caller_pd);
        return true;
    }
    let assembler = &mut *core::ptr::addr_of_mut!(NOTIFY_ASSEMBLER);
    let Some(text) = assembler.push(msg.arg0, msg.arg1, msg.arg2) else { return true };
    if program_notify::hidden(text.sender) { sex_pdx::serial_record!("[shell.notify.hidden] id={} sender={}", text.id, text.sender); return true; }
    NOTIFY_RING[NOTIFY_TOTAL % NOTIFY_HISTORY] = text;
    NOTIFY_TOTAL += 1;
    notify_center_glue::history_changed();
    // Buttons and a reply field its program gave for it (slice S2).
    tray_items_glue::notification(&text);
    // Panel line: "Sender: summary".
    let name = notify_sender_name(text.sender);
    let mut line = [0u8; sex_pdx::notify::TEXT_MAX];
    let mut n = 0;
    for &b in name.as_bytes().iter().chain(b": ").chain(text.summary()) {
        if n < line.len() { line[n] = b; n += 1; }
    }
    if meta_hub_glue::dnd_suppress_banner(text.urgency) {
        sex_pdx::serial_record!("[shell.notify.dnd] id={} suppressed=1 urgency={}", text.id, text.urgency);
    } else {
        notify_panel(&line[..n]);
        NOTIFY_NOTICE_UNTIL = sex_pdx::get_ticks() + NOTIFY_SHOW_TICKS;
    }
    sex_pdx::serial_record!("[shell.notify.show] id={} sender={} app={} urgency={} summary={} body_len={} history={}",
        text.id, text.sender, name, text.urgency, core::str::from_utf8(text.summary()).unwrap_or("?"),
        text.body().len(), NOTIFY_TOTAL.min(NOTIFY_HISTORY));
    if bell_frame_id().is_some() { bell_render_lane_text(); }
    true
}
/// Ends the panel notice when its time is up.
pub(crate) unsafe fn notification_poll() {
    if NOTIFY_NOTICE_UNTIL == 0 || sex_pdx::get_ticks() < NOTIFY_NOTICE_UNTIL { return; }
    // Keep the deadline until Display takes the clear, so a busy Display
    // never leaves a stale notice in the panel.
    if !notify_panel(&[]) { return; }
    NOTIFY_NOTICE_UNTIL = 0;
    sex_pdx::serial_record!("[shell.notify.hide] history={}", NOTIFY_TOTAL.min(NOTIFY_HISTORY));
}
/// The history as text for the Bell window, newest first, within `out`.
pub(crate) unsafe fn notify_history_text(out: &mut [u8]) -> usize {
    let mut n = 0;
    let cap = out.len();
    let mut put = |bytes: &[u8], n: &mut usize| for &b in bytes { if *n < cap { out[*n] = b; *n += 1; } };
    let total = NOTIFY_TOTAL;
    let mut count = [0u8; 3];
    let digits = { let mut v = total.min(NOTIFY_HISTORY); let mut i = 3; loop { i -= 1; count[i] = b'0' + (v % 10) as u8; v /= 10; if v == 0 || i == 0 { break i; } } };
    put(b"NOTIFICATIONS ", &mut n);
    put(&count[digits..], &mut n);
    put(b"\n", &mut n);
    // Whole entries only; what does not fit is counted in a "+N older" line.
    const OLDER_LINE: usize = 12;
    let mut older = 0usize;
    for t in notify_history() {
        let name = notify_sender_name(t.sender).as_bytes();
        let body = t.body();
        let need = name.len() + 2 + t.summary().len() + 1 + if body.is_empty() { 0 } else { body.len() + 3 };
        if older > 0 || n + need + OLDER_LINE > cap { older += 1; continue; }
        put(name, &mut n);
        put(b": ", &mut n);
        put(t.summary(), &mut n);
        put(b"\n", &mut n);
        if !body.is_empty() { put(b"  ", &mut n); put(body, &mut n); put(b"\n", &mut n); }
    }
    if older > 0 {
        let mut d = [0u8; 3];
        let at = { let mut v = older; let mut i = 3; loop { i -= 1; d[i] = b'0' + (v % 10) as u8; v /= 10; if v == 0 || i == 0 { break i; } } };
        put(b"+", &mut n);
        put(&d[at..], &mut n);
        put(b" older\n", &mut n);
    }
    n
}
