//! Tells each program when the person can no longer see its window, and when they can
//! again (`sex_pdx::app_visibility`), so a hidden player or downloader can pause.
//! Checked a few times a second; a program hears only changes, and a new window starts
//! shown. The GPU service hears which program the person is using (`FRONT_OP`).
use sex_pdx::app_visibility::{self as vis, Why};

/// How often the windows are looked at, in milliseconds.
const EVERY_MS: u64 = 120;
static mut LAST_LOOK: u64 = 0;
/// What each program row was last told: (target, task, hidden-why, delivered).
const ROWS: usize = sex_pdx::app_lifecycle::SLOTS.len();
static mut TOLD: [Option<(u32, u32, Option<Why>)>; ROWS] = [None; ROWS];

/// The program the GPU service was last told is in front (0: none).
static mut FRONT: u32 = 0;

/// Why the window with surface `sid` cannot be seen now, or None when it can.
unsafe fn hidden_why(sid: u64, alt_sid: Option<u64>) -> Option<Why> {
    if crate::lock::locked() { return Some(Why::Locked); }
    let frames = &*core::ptr::addr_of!(crate::FRAMES);
    let owns = |s: u64| s == sid || Some(s) == alt_sid;
    // A program with no frame yet (still opening) counts as shown.
    let Some(frame) = frames.iter().flatten().find(|f| f.tabs.iter().flatten().any(|t| owns(t.surface_id))) else { return None };
    if frame.flags & crate::FRAME_HIDDEN_FLAGS != 0 { return Some(Why::Minimized); }
    if frame.scene_id != crate::ACTIVE_SCENE_IDX { return Some(Why::Workspace); }
    if !frame.tabs[frame.active_tab as usize].is_some_and(|t| owns(t.surface_id)) { return Some(Why::Tab); }
    // A focused full-screen (zoomed) window on the same workspace covers the others
    // there, except floating windows, which stay above it.
    if frame.flags & crate::FRAME_FLAG_FLOATING == 0 {
        let focus = crate::FOCUSED_SURFACE_ID;
        let covered = frames.iter().flatten().any(|f| f.frame_id != frame.frame_id && f.scene_id == frame.scene_id
            && f.flags & crate::FRAME_FLAG_ZOOMED != 0 && f.flags & crate::FRAME_HIDDEN_FLAGS == 0
            && f.tabs[f.active_tab as usize].is_some_and(|t| t.surface_id == focus));
        if covered { return Some(Why::Covered); }
    }
    None
}

pub unsafe fn poll() {
    let now = sex_pdx::get_ticks();
    if now.wrapping_sub(LAST_LOOK) < EVERY_MS { return; }
    LAST_LOOK = now;
    let mut front = 0;
    let told = &mut *core::ptr::addr_of_mut!(TOLD);
    for (i, slot) in (*core::ptr::addr_of!(crate::APP_CUSTODY)).iter().enumerate().take(ROWS) {
        let Some(e) = slot.filter(|e| !e.dead && !e.retired && !e.close_pending) else { told[i] = None; continue };
        let Some(row) = crate::app_catalog::by_surface(e.target, e.surface).filter(|r| r.app == crate::app_catalog::App::Program) else { told[i] = None; continue };
        // A new run (another target or task in this row) starts shown.
        let before = match told[i] { Some((t, k, why)) if t == e.target && k == e.task => why, _ => None };
        let now_why = hidden_why(e.surface, e.shell_surface());
        let focus = crate::FOCUSED_SURFACE_ID;
        if now_why.is_none() && (e.surface == focus || e.shell_surface() == Some(focus)) { front = e.target; }
        if now_why == before { told[i] = Some((e.target, e.task, before)); continue; }
        let (status, _) = crate::pdx_call(row.close_slot, crate::OP_HID_EVENT, vis::wire(now_why), 0, vis::CLASS);
        // A full queue is tried again at the next look.
        if status == sex_pdx::ERR_SERVICE_NOT_READY { continue; }
        told[i] = Some((e.target, e.task, now_why));
        sex_pdx::serial_record!("[shell.program.visibility] pd={} task={} shown={} why={} status={}",
            e.target, e.task, now_why.is_none() as u8, now_why.map_or("-", Why::name), status);
    }
    if front != FRONT {
        use sex_pdx::nvidia_gpu as gpu;
        // Without an NVIDIA GPU there is no route, and nothing to tell.
        let (status, _) = crate::pdx_call(gpu::SHELL_FRONT_SLOT, gpu::FRONT_OP, front as u64, 0, 0);
        if status != sex_pdx::ERR_SERVICE_NOT_READY { FRONT = front; }
    }
}
