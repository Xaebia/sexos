// SPDX-License-Identifier: GPL-3.0-only
//! Idle telemetry probe (`run bench idle`): blocks for 2 seconds via `Window::next_within`
//! and samples `sex_pdx::system_stats::overview()` and `sex_pdx::mesh_stats::idle_wakeups()`
//! before and after to report idle CPU % and HLT/MWAIT wakeups per second.
//! Note: `idle_wakeups()` and `get_ticks()` are sampled in separate calls (no atomic pair),
//! which is sufficient for delta telemetry over the 2-second window.
use sex_app::Window;

const SETTLE_MS: u64 = 500;
const WINDOW_MS: u64 = 2_000;

fn sleep_blocked(window: &mut Window, ms: u64) {
    let start = sex_pdx::get_ticks();
    loop {
        let elapsed = sex_pdx::get_ticks().saturating_sub(start);
        if elapsed >= ms {
            break;
        }
        let _ = window.next_within((ms - elapsed).max(1));
    }
}

pub fn run(window: &mut Window) -> Result<(u64, u64, u64), &'static str> {
    sleep_blocked(window, SETTLE_MS);
    let before = sex_pdx::system_stats::overview().ok_or("overview unavailable")?;
    let wakeups_before = sex_pdx::mesh_stats::idle_wakeups();
    let t0 = sex_pdx::get_ticks();
    sleep_blocked(window, WINDOW_MS);
    let after = sex_pdx::system_stats::overview().ok_or("overview unavailable")?;
    let wakeups_after = sex_pdx::mesh_stats::idle_wakeups();
    let elapsed_ms = sex_pdx::get_ticks().saturating_sub(t0).max(1);

    let cores = after.cores.max(1);
    let tsc_delta = after.tsc.saturating_sub(before.tsc).max(1);
    let idle_delta = after.idle_cycles.saturating_sub(before.idle_cycles);
    let total_core_cycles = tsc_delta.saturating_mul(cores).max(1);
    // Idle percentage scaled by 10 (e.g. 985 = 98.5%), clamped to 0..=1000.
    let idle_pct_x10 = ((idle_delta as u128 * 1000) / total_core_cycles as u128).min(1000) as u64;

    match (wakeups_before, wakeups_after) {
        (Some((w0, _)), Some((w1, _))) => {
            let wakeups_per_s_x100 =
                sex_pdx::mesh_stats::wakeups_per_s_x100(w0, w1, elapsed_ms);
            sex_pdx::serial_record!(
                "[bench.idle] elapsed_ms={} cores={} idle_pct_x10={} wakeups_per_s_x100={}",
                elapsed_ms,
                cores,
                idle_pct_x10,
                wakeups_per_s_x100
            );
        }
        _ => {
            sex_pdx::serial_record!(
                "[bench.idle] elapsed_ms={} cores={} idle_pct_x10={}",
                elapsed_ms,
                cores,
                idle_pct_x10
            );
        }
    }
    Ok((elapsed_ms, cores, idle_pct_x10))
}
