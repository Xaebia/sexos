// SPDX-License-Identifier: GPL-3.0-only
//! Pure engine-selection, page-isolation, and framebuffer-clipping policy for
//! Kaleidoscope's WebKit integration. Kept dependency-free (`core` + `alloc`) so
//! both `apps/web` (`no_std`) and host `rustc --test` unit tests share the exact
//! same logic.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EngineMode {
    WebKit,
    RustFallback,
}

impl EngineMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::WebKit => "webkit",
            Self::RustFallback => "rust",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EngineSelection {
    pub mode: EngineMode,
    pub requested_webkit: bool,
    pub linked: bool,
    pub full_engine: bool,
}

pub fn parse_bool_flag(raw: &str) -> Option<bool> {
    let v = raw.trim();
    if v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("yes") || v.eq_ignore_ascii_case("on") {
        Some(true)
    } else if v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("no") || v.eq_ignore_ascii_case("off") {
        Some(false)
    } else {
        None
    }
}

pub fn parse_config_webkit(text: &str) -> Option<bool> {
    for line in text.lines() {
        let line = line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if let Some((k, v)) = line.split_once('=') {
            if k.trim() == "KALEIDOSCOPE_WEBKIT" {
                let v = v.trim().trim_matches('"').trim_matches('\'');
                if let Some(b) = parse_bool_flag(v) {
                    return Some(b);
                }
            }
        }
    }
    None
}

/// Resolves Kaleidoscope's engine selection from CLI flags, config, link state,
/// and whether `libwebkit_sexos.a` carries the full WPE WebKit engine.
///
/// Only defaults to [`EngineMode::WebKit`] when BOTH `linked` and `full_engine`
/// are true so the non-full shim (`SEXOS_ENABLE_FULL_WPE=OFF`) never hijacks
/// `sex-html`/`sex-js` unless explicitly opted in (`--engine=webkit` or
/// `KALEIDOSCOPE_WEBKIT=1`).
pub fn select_engine(
    args: &str,
    config_webkit: Option<bool>,
    linked: bool,
    full_engine: bool,
) -> EngineSelection {
    let mut cli_override: Option<EngineMode> = None;
    for tok in args.split_ascii_whitespace() {
        if tok == "--engine=webkit" {
            cli_override = Some(EngineMode::WebKit);
        } else if tok == "--engine=rust" {
            cli_override = Some(EngineMode::RustFallback);
        } else if let Some(val) = tok.strip_prefix("KALEIDOSCOPE_WEBKIT=") {
            if let Some(b) = parse_bool_flag(val) {
                cli_override = Some(if b { EngineMode::WebKit } else { EngineMode::RustFallback });
            }
        }
    }
    let default_webkit = linked && full_engine;
    let want_webkit = match cli_override {
        Some(EngineMode::WebKit) => true,
        Some(EngineMode::RustFallback) => false,
        None => config_webkit.unwrap_or(default_webkit),
    };
    let mode = if want_webkit && linked {
        EngineMode::WebKit
    } else {
        EngineMode::RustFallback
    };
    EngineSelection {
        mode,
        requested_webkit: want_webkit,
        linked,
        full_engine,
    }
}

/// Pages that always run on Kaleidoscope's native Rust UI / inspector / form
/// pipeline even when [`EngineMode::WebKit`] is active for general web content.
pub fn url_uses_rust_fallback(url: &str, in_frame: bool, has_post: bool) -> bool {
    in_frame
        || has_post
        || url.starts_with("about:selftest")
        || url == "about:downloads"
        || url == "about:shields"
        || url.starts_with("about:shields?")
        || url.starts_with("about:site?")
        || url == "about:bookmarks"
        || url == "about:extensions"
        || url.starts_with("about:extensions?")
        || url == "about:gpu"
        || url.starts_with("about:gpu?")
        || url == "about:engine"
        || url.starts_with("about:reader?url=")
}

/// True only when the active top-level page actually owns a WebKit view and
/// should paint its framebuffer over the content pane.
pub fn should_blit_webkit(engine: EngineMode, page_uses_webkit: bool, in_frame: bool) -> bool {
    engine == EngineMode::WebKit && page_uses_webkit && !in_frame
}

/// Pure caller/origin gate for web-content navigations (`doc.navigate`, link clicks,
/// and form submissions). Prevents untrusted `http(s)://` / `data:` / `@` pages or
/// iframes from navigating to privileged `about:*` action URLs or local `@` files.
pub fn allow_web_navigation(
    caller_url: &str,
    in_frame: bool,
    target_url: &str,
    http_interstitial_url: Option<&str>,
) -> bool {
    let target = target_url.trim();
    let lower = target.to_ascii_lowercase();
    if lower == "about:blank" {
        return true;
    }
    if lower.starts_with("about:") || target.starts_with('@') {
        if in_frame {
            return false;
        }
        if lower.starts_with("about:http?url=") {
            return http_interstitial_url.is_some_and(|u| u == caller_url);
        }
        if lower.starts_with("about:extensions?") {
            return caller_url == "about:extensions" || caller_url.starts_with("about:extensions?");
        }
        if lower.starts_with("about:downloads?") {
            return caller_url == "about:downloads";
        }
        if lower.starts_with("about:shields?") {
            return caller_url == "about:shields" || caller_url.starts_with("about:shields?");
        }
        if lower.starts_with("about:site?") {
            return caller_url.starts_with("about:site");
        }
        if lower.starts_with("about:gpu?") {
            return caller_url == "about:gpu" || caller_url.starts_with("about:gpu?");
        }
        if lower.starts_with("about:sidepanel") {
            return caller_url == "about:extensions" || caller_url.starts_with("about:extensions?");
        }
        return caller_url.starts_with("about:");
    }
    true
}

/// Copies a WebKit framebuffer into the destination pixel buffer, strictly
/// bounded to `[pane_x .. pane_x + pane_w, top_y .. win_h]`.
#[cfg_attr(not(sexos_webkit), allow(dead_code))]
pub fn blit_frame_pixels(
    dst: &mut [u32],
    win_w: usize,
    win_h: usize,
    pane_x: usize,
    pane_w: usize,
    top_y: usize,
    src: &[u32],
    frame_w: usize,
    frame_h: usize,
    stride: usize,
) -> bool {
    if pane_w == 0 || win_w == 0 || win_h == 0 || stride == 0 {
        return false;
    }
    let copy_w = frame_w.min(pane_w).min(win_w.saturating_sub(pane_x));
    let copy_h = frame_h.min(win_h.saturating_sub(top_y));
    if copy_w == 0 || copy_h == 0 {
        return false;
    }
    for row in 0..copy_h {
        let s_off = row * stride;
        let d_off = (top_y + row) * win_w + pane_x;
        if d_off + copy_w <= dst.len() && s_off + copy_w <= src.len() {
            dst[d_off..d_off + copy_w].copy_from_slice(&src[s_off..s_off + copy_w]);
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn non_full_shim_defaults_to_rust_fallback_and_allows_explicit_opt_in() {
        // Linked non-full shim (SEXOS_ENABLE_FULL_WPE=OFF) MUST default to RustFallback.
        let s = select_engine("https://example.org", None, true, false);
        assert_eq!(s.mode, EngineMode::RustFallback);
        assert!(!s.requested_webkit);
        assert!(s.linked);
        assert!(!s.full_engine);

        // Explicit --engine=webkit or KALEIDOSCOPE_WEBKIT=1 can opt in when linked.
        assert_eq!(
            select_engine("--engine=webkit https://example.org", None, true, false).mode,
            EngineMode::WebKit
        );
        assert_eq!(
            select_engine("", Some(true), true, false).mode,
            EngineMode::WebKit
        );

        // Full engine linked -> defaults to WebKit, respects --engine=rust and config=0.
        assert_eq!(select_engine("https://example.org", None, true, true).mode, EngineMode::WebKit);
        assert_eq!(
            select_engine("--engine=rust https://example.org", None, true, true).mode,
            EngineMode::RustFallback
        );
        let cfg = parse_config_webkit("# comment\nKALEIDOSCOPE_WEBKIT = 0\n");
        assert_eq!(cfg, Some(false));
        assert_eq!(select_engine("", cfg, true, true).mode, EngineMode::RustFallback);
        assert_eq!(select_engine("--engine=webkit", Some(false), true, true).mode, EngineMode::WebKit);

        // Unlinked -> always RustFallback even when forced.
        assert_eq!(select_engine("--engine=webkit", Some(true), false, false).mode, EngineMode::RustFallback);
    }

    #[test]
    fn rust_fallback_pages_never_blit_webkit_and_panes_stay_isolated() {
        for url in [
            "about:downloads",
            "about:selftest",
            "about:selftest-net",
            "about:shields",
            "about:shields?update",
            "about:site?https://example.com",
            "about:bookmarks",
            "about:extensions",
            "about:gpu",
            "about:engine",
            "about:reader?url=https://example.com",
        ] {
            assert!(url_uses_rust_fallback(url, false, false), "expected RustFallback for {url}");
        }
        assert!(url_uses_rust_fallback("https://example.com", true, false));
        assert!(url_uses_rust_fallback("https://example.com", false, true));
        assert!(!url_uses_rust_fallback("https://example.com", false, false));

        // Even in EngineMode::WebKit, a RustFallback page has page_uses_webkit=false -> must not blit.
        assert!(!should_blit_webkit(EngineMode::WebKit, false, false));
        assert!(!should_blit_webkit(EngineMode::WebKit, true, true));
        assert!(!should_blit_webkit(EngineMode::RustFallback, true, false));
        assert!(should_blit_webkit(EngineMode::WebKit, true, false));

        // Verify split-pane clipping leaves chrome (y < top_y) and adjacent pane untouched.
        let mut dst = [0x1122_3344u32; 8 * 4];
        let src = [0xAABB_CCDDu32; 6 * 3];
        assert!(blit_frame_pixels(&mut dst, 8, 4, 2, 3, 1, &src, 6, 3, 6));
        // Row 0 (chrome) untouched:
        assert_eq!(&dst[0..8], &[0x1122_3344u32; 8]);
        // Row 1: cols 0..2 untouched, cols 2..5 overwritten, cols 5..8 untouched:
        assert_eq!(dst[8 + 0], 0x1122_3344);
        assert_eq!(dst[8 + 1], 0x1122_3344);
        assert_eq!(dst[8 + 2], 0xAABB_CCDD);
        assert_eq!(dst[8 + 4], 0xAABB_CCDD);
        assert_eq!(dst[8 + 5], 0x1122_3344);
        assert_eq!(dst[8 + 7], 0x1122_3344);
    }

    #[test]
    fn multi_tab_webkit_state_isolates_tabs_on_switch() {
        #[derive(Clone, Copy, PartialEq, Eq, Debug)]
        struct MockTab {
            id: u32,
            page_uses_webkit: bool,
        }
        let mut active_webkit = true;
        let mut active_id = 1u32;
        let mut tabs = [
            MockTab { id: 1, page_uses_webkit: true },
            MockTab { id: 2, page_uses_webkit: false }, // e.g. about:downloads or RustFallback tab
        ];

        // Simulate swap_tab(0) -> swap_tab(1) when switching from tab 0 (WebKit) to tab 1 (RustFallback).
        core::mem::swap(&mut active_id, &mut tabs[0].id);
        core::mem::swap(&mut active_webkit, &mut tabs[0].page_uses_webkit);
        core::mem::swap(&mut active_id, &mut tabs[1].id);
        core::mem::swap(&mut active_webkit, &mut tabs[1].page_uses_webkit);

        assert_eq!(active_id, 2);
        assert!(!should_blit_webkit(EngineMode::WebKit, active_webkit, false));
        assert!(tabs[0].page_uses_webkit);

        // Switching back restores tab 0's WebKit state cleanly.
        core::mem::swap(&mut active_id, &mut tabs[1].id);
        core::mem::swap(&mut active_webkit, &mut tabs[1].page_uses_webkit);
        core::mem::swap(&mut active_id, &mut tabs[0].id);
        core::mem::swap(&mut active_webkit, &mut tabs[0].page_uses_webkit);

        assert_eq!(active_id, 1);
        assert!(should_blit_webkit(EngineMode::WebKit, active_webkit, false));
        assert!(!tabs[1].page_uses_webkit);
    }

    #[test]
    fn split_waiting_half_and_visiting_respect_column_bounds_and_tab_engine() {
        // Left pane (waiting tab, e.g. while about:bookmarks side panel is active on right):
        // WebKit tab in [0..4], split gap at col 4, RustFallback side panel in [5..10].
        let mut fb = [0x2222_2222u32; 10 * 3];
        let wk_src = [0xDEAD_BEEFu32; 10 * 2];

        // Waiting half uses WebKit -> paint_split / visiting must blit clipped to pane [0..4].
        assert!(should_blit_webkit(EngineMode::WebKit, true, false));
        assert!(blit_frame_pixels(&mut fb, 10, 3, 0, 4, 1, &wk_src, 10, 2, 10));
        // Chrome row 0 untouched:
        assert_eq!(&fb[0..10], &[0x2222_2222u32; 10]);
        // Row 1: cols 0..4 WebKit, col 4 (gap) & cols 5..10 (side panel) untouched:
        assert_eq!(&fb[10..14], &[0xDEAD_BEEFu32; 4]);
        assert_eq!(&fb[14..20], &[0x2222_2222u32; 6]);

        // Side panel (`about:bookmarks`) has page_uses_webkit=false -> must NOT blit when active or visited.
        assert!(!should_blit_webkit(EngineMode::WebKit, false, false));
    }

    #[test]
    fn untrusted_web_pages_cannot_navigate_to_action_about_urls() {
        for target in [
            "about:extensions?remove=adblock",
            "about:extensions?install=https://evil.example/x.crx",
            "about:http?url=http://evil.example/",
            "about:sidepanel?url=about:extensions",
            "about:shields?update",
            "about:downloads?forget=0",
            "about:site?url=https://bank.example/",
            "about:selftest",
            "@Kaleidoscope/bookmarks.tsv",
        ] {
            assert!(
                !allow_web_navigation("https://evil.example/", false, target, None),
                "expected {target} from https page to be blocked"
            );
            assert!(
                !allow_web_navigation("about:extensions", true, target, None),
                "expected {target} from iframe to be blocked"
            );
        }

        // Safe about:blank and ordinary https navigation remain allowed.
        assert!(allow_web_navigation("https://evil.example/", false, "about:blank", None));
        assert!(allow_web_navigation("https://evil.example/", true, "about:blank", None));
        assert!(allow_web_navigation("https://evil.example/", false, "https://other.example/", None));

        // Same-page browser UI actions are permitted for their own about:* origin.
        assert!(allow_web_navigation("about:extensions", false, "about:extensions?toggle=demo", None));
        assert!(allow_web_navigation("about:downloads", false, "about:downloads?cancel=1", None));
        assert!(allow_web_navigation("about:shields", false, "about:shields?update", None));

        // HTTPS-only interstitial allows its own about:http?url= link, and nothing else.
        assert!(allow_web_navigation(
            "http://legacy.example/",
            false,
            "about:http?url=http://legacy.example/",
            Some("http://legacy.example/")
        ));
        assert!(!allow_web_navigation(
            "https://evil.example/",
            false,
            "about:http?url=http://legacy.example/",
            Some("http://legacy.example/")
        ));
    }
}
