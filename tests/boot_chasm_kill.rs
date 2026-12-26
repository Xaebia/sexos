// SPDX-License-Identifier: GPL-3.0-only
//! Host regression tests for MW9-A (Boot Chasm Killer):
//! 1. `config_watch` polls `c::GENERATION` immediately at `now = 0` and throttles
//!    subsequent polls until `POLL_TICKS` elapse.
//! 2. `intel::report()` does not invoke `sys_wait_self_ticks(250)` via
//!    `measure_refresh()` on the non-takeover (`!TAKEOVER && !GPU_ACCEL`) boot path.
//! 3. `glyphs::warm()` warms only the primary Geist UI faces and keeps fallback
//!    and script faces lazy instead of synchronously calling `warm_all()`.

use std::path::PathBuf;

const POLL_TICKS: u64 = 500;

/// Mirror of `servers/silk-shell/src/config_watch.rs::poll_due`.
const fn poll_due(last_poll: Option<u64>, now: u64) -> bool {
    match last_poll {
        None => true,
        Some(last) => now.saturating_sub(last) >= POLL_TICKS,
    }
}

fn read_source(rel: &str) -> String {
    if let Ok(text) = std::fs::read_to_string(rel) {
        return text;
    }
    let manifest_dir = option_env!("CARGO_MANIFEST_DIR").unwrap_or(".");
    let path = PathBuf::from(manifest_dir).join(rel);
    std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()))
}

fn extract_fn(src: &str, signature_prefix: &str) -> String {
    let start = src
        .find(signature_prefix)
        .unwrap_or_else(|| panic!("missing function `{signature_prefix}`"));
    let rest = &src[start..];
    let mut depth = 0usize;
    let mut seen_open = false;
    for (idx, ch) in rest.char_indices() {
        match ch {
            '{' => {
                depth += 1;
                seen_open = true;
            }
            '}' => {
                depth -= 1;
                if seen_open && depth == 0 {
                    return rest[..=idx].to_string();
                }
            }
            _ => {}
        }
    }
    panic!("unterminated function `{signature_prefix}`");
}

#[test]
fn config_watch_polls_immediately_at_tick_zero_then_throttles() {
    let mut last_poll: Option<u64> = None;

    // First poll at t = 0 fires immediately instead of waiting 500 ms.
    assert!(poll_due(last_poll, 0));
    last_poll = Some(0);

    // Subsequent polls before POLL_TICKS are throttled.
    for t in [0, 1, 10, 250, POLL_TICKS - 1] {
        assert!(!poll_due(last_poll, t), "unexpected poll at tick {t}");
    }

    // Poll fires again once POLL_TICKS have elapsed.
    assert!(poll_due(last_poll, POLL_TICKS));
    last_poll = Some(POLL_TICKS);
    assert!(!poll_due(last_poll, POLL_TICKS + 499));
    assert!(poll_due(last_poll, POLL_TICKS * 2));

    // After Asked::Set clears `last_poll = None`, even an early tick (< POLL_TICKS)
    // triggers an immediate poll.
    last_poll = None;
    assert!(poll_due(last_poll, 120));

    // Non-monotonic / wrapped tick does not underflow or spuriously fire.
    assert!(!poll_due(Some(1_000), 500));
}

#[test]
fn config_watch_source_uses_option_last_poll_and_inflight_guard() {
    let src = read_source("servers/silk-shell/src/config_watch.rs");
    assert!(src.contains("const POLL_TICKS: u64 = 500;"));
    assert!(src.contains("last_poll: Option<u64>,"));
    assert!(src.contains("last_poll: None,"));
    assert!(!src.contains("last_poll: 0"), "stale `last_poll: 0` found");
    assert!(!src.contains("w.last_poll = 0"), "stale `w.last_poll = 0` found");

    let poll_fn = extract_fn(&src, "pub fn poll()");
    let inflight_pos = poll_fn
        .find("if w.asked != Asked::Nothing { return; }")
        .expect("missing in-flight request guard");
    let due_pos = poll_fn
        .find("if !poll_due(w.last_poll, now) { return; }")
        .expect("missing poll_due check");
    assert!(
        inflight_pos < due_pos,
        "in-flight guard must run before poll_due check"
    );
    assert!(poll_fn.contains("w.last_poll = Some(now);"));

    let receive_fn = extract_fn(&src, "pub fn receive(");
    assert!(
        receive_fn.contains("w.last_poll = None;"),
        "Asked::Set must clear last_poll to None"
    );
}

#[test]
fn intel_report_skips_250ms_measure_refresh_when_not_taking_over() {
    let src = read_source("servers/sexdisplay/src/intel.rs");
    assert!(src.contains("pub const TAKEOVER: bool = false;"));
    assert!(src.contains("pub const GPU_ACCEL: bool = false;"));
    assert!(src.contains("const fn should_measure_boot_refresh() -> bool { TAKEOVER || GPU_ACCEL }"));

    let report_fn = extract_fn(&src, "pub fn report() -> bool");
    assert!(
        !report_fn.contains("sys_wait_self_ticks"),
        "intel::report() must not directly sleep"
    );
    assert!(
        report_fn.contains("if should_measure_boot_refresh() { measure_refresh(&mut bar, p) } else { 0 }"),
        "intel::report() must gate measure_refresh behind should_measure_boot_refresh()"
    );
    assert!(
        report_fn.contains("[display.intel.pipe]") && report_fn.contains("refresh_mhz={}"),
        "intel::report() must preserve [display.intel.pipe] refresh_mhz anchor"
    );
}

#[test]
fn glyphs_warm_keeps_fallback_and_script_faces_lazy() {
    let src = read_source("servers/sexdisplay/src/glyphs.rs");
    let warm_fn = extract_fn(&src, "pub fn warm() -> (bool, u32)");

    assert!(warm_fn.contains("let _ = fonts();"), "primary Geist faces must warm");
    assert!(
        warm_fn.contains("sex_font::stack::set_source(pack_source);"),
        "shared font pack source must still be registered"
    );
    assert!(
        !warm_fn.contains("warm_all("),
        "glyphs::warm() must not synchronously parse all script faces via warm_all()"
    );
    assert!(
        !warm_fn.contains("fallback()"),
        "glyphs::warm() must not synchronously parse all Noto fallback faces"
    );
    assert!(
        warm_fn.contains("sex_font::stack::pack_face("),
        "glyphs::warm() must count pack faces via O(1) directory lookup to preserve [display.fonts]"
    );

    // Verify lazy fallback path remains wired for on-demand non-Latin glyphs.
    let fallback_fn = extract_fn(&src, "fn fallback()");
    assert!(fallback_fn.contains("if FALLBACK_STATE == 0 { load_fallback(); }"));
    assert!(src.contains("fallback().is_some_and(|f| f.draw_cell("));
    assert!(src.contains("fallback().and_then(|fb| fb.outline(scalar))"));
}
