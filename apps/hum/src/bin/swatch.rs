// SPDX-License-Identifier: GPL-3.0-only
//! A memory sample, like a swatch cut from the cloth: one serial record of the kernel
//! heap, the machine's free frames and free program memory, then a line per program row
//! that holds pages, and it ends. Leak gates run it in the background (`spawn swatch`)
//! before and after open/close cycles and compare the numbers.
#![no_std]
#![no_main]
use sex_pdx::crash_log as crash;
use sex_pdx::mesh_stats as mesh;
use sex_pdx::system_stats as stats;

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! { sex_pdx::task_finish(1) }

#[derive(Clone, Copy)]
enum PeerCheck {
    Ok(u64),
    Denied,
    Err,
}

impl PeerCheck {
    fn label(self) -> &'static str {
        match self {
            Self::Ok(0) => "0",
            Self::Ok(_) => "restarted",
            Self::Denied => "denied",
            Self::Err => "err",
        }
    }
    fn count(self) -> i64 {
        match self {
            Self::Ok(n) => n as i64,
            Self::Denied | Self::Err => -1,
        }
    }
}

fn slot_restarts(slot: u64, total: &mut u64, checked: &mut u64, denied: &mut u64, errors: &mut u64, non_live: &mut u64) -> PeerCheck {
    match crash::peer_state(slot) {
        Ok(st) => {
            *checked = checked.saturating_add(1);
            let r = st.epoch.saturating_sub(1);
            *total = total.saturating_add(r);
            if !st.live() {
                *non_live = non_live.saturating_add(1);
            }
            PeerCheck::Ok(r)
        }
        Err(crash::DENIED) => {
            *denied = denied.saturating_add(1);
            PeerCheck::Denied
        }
        Err(_) => {
            *errors = errors.saturating_add(1);
            PeerCheck::Err
        }
    }
}

#[no_mangle]
pub extern "C" fn _start() -> ! {
    let k = stats::kernel().unwrap_or_default();
    let o = stats::overview().unwrap_or_default();
    let (denim_packed, denim_store) = stats::packed(0).unwrap_or((0, 0));
    let (mut rows, mut pages, mut pd) = (0u64, 0u64, 0u32);
    let (mut organ_domains, mut total_caps) = (0u64, 0u64);
    while let Some(next) = stats::next(pd) {
        pd = next;
        let dom = stats::domain(pd);
        let dom_pages = dom.map_or(stats::UNKNOWN, |d| d.pages);
        if let Some(org) = mesh::organ(pd) {
            organ_domains += 1;
            total_caps = total_caps.saturating_add(org.capabilities);
            if org.capabilities > 0 || (dom_pages != stats::UNKNOWN && dom_pages > 0) {
                sex_pdx::serial_record!(
                    "[swatch.handles.row] pd={} pku={} caps={} pages={}",
                    pd,
                    org.pku_key,
                    org.capabilities,
                    if dom_pages == stats::UNKNOWN { 0 } else { dom_pages }
                );
            }
        }
        let Some(d) = dom else { continue };
        if d.pages == stats::UNKNOWN || d.pages == 0 { continue; }
        rows += 1;
        pages += d.pages;
        sex_pdx::serial_record!("[swatch.row] pd={} task={} pages={}", pd, d.task, d.pages);
    }
    let (mut total_restarts, mut checked, mut denied, mut errors, mut non_live) = (0u64, 0u64, 0u64, 0u64, 0u64);
    let disp = slot_restarts(sex_pdx::SLOT_DISPLAY, &mut total_restarts, &mut checked, &mut denied, &mut errors, &mut non_live);
    let files = slot_restarts(sex_pdx::SLOT_STORAGE, &mut total_restarts, &mut checked, &mut denied, &mut errors, &mut non_live);
    let shell = slot_restarts(sex_pdx::SLOT_SHELL, &mut total_restarts, &mut checked, &mut denied, &mut errors, &mut non_live);
    let bell = slot_restarts(sex_pdx::SLOT_BELL, &mut total_restarts, &mut checked, &mut denied, &mut errors, &mut non_live);
    let net = slot_restarts(sex_pdx::SLOT_NET, &mut total_restarts, &mut checked, &mut denied, &mut errors, &mut non_live);
    let linen = slot_restarts(sex_pdx::SLOT_LINEN, &mut total_restarts, &mut checked, &mut denied, &mut errors, &mut non_live);
    sex_pdx::serial_record!(
        "[swatch.restarts] total={} checked={} denied={} errors={} non_live={} display={} files={} shell={} bell={} net={} linen={} display_n={} files_n={} shell_n={}",
        total_restarts, checked, denied, errors, non_live,
        disp.label(), files.label(), shell.label(), bell.label(), net.label(), linen.label(),
        disp.count(), files.count(), shell.count()
    );
    sex_pdx::serial_record!(
        "[swatch.handles] domains={} total_caps={} denim_packed={} denim_store={}",
        organ_domains, total_caps, denim_packed, denim_store
    );
    sex_pdx::serial_record!(
        "[swatch.sample] heap_used={} heap_mapped={} heap_blocks={} heap_peak={} free_frames={} free_pages={} rows={} row_pages={} denim_packed={} denim_store={}",
        k.heap_used, k.heap_mapped, k.heap_blocks, k.heap_peak, k.free_frames, o.free_pages, rows, pages, denim_packed, denim_store
    );
    sex_pdx::task_finish(0)
}
