// SPDX-License-Identifier: GPL-3.0-only
//! WebKit (WPE SexOS port) engine bridge for Kaleidoscope (`apps/web`).
//!
//! When `libwebkit_sexos.a` is linked (`cfg(sexos_webkit)`), Kaleidoscope boots in
//! [`EngineMode::WebKit`] by default unless overridden with `--engine=rust` or
//! `KALEIDOSCOPE_WEBKIT=0`. If `WebProcess` faults or WebKit is disabled/unlinked,
//! Kaleidoscope cleanly falls back to [`EngineMode::RustFallback`] (`sex-html` + `sex-js`).

use alloc::string::String;
use alloc::vec::Vec;
use sex_app::{files, net, Window};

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

pub fn select_engine(args: &str, config_webkit: Option<bool>, linked: bool) -> EngineSelection {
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
    let want_webkit = match cli_override {
        Some(EngineMode::WebKit) => true,
        Some(EngineMode::RustFallback) => false,
        None => config_webkit.unwrap_or(linked),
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
    }
}

pub fn read_config_webkit(window: &mut Window) -> Option<bool> {
    for path in [&b"Kaleidoscope/config.toml"[..], b"/bin/kaleidoscope.conf"] {
        let Ok(size) = files::size(window, path) else { continue };
        if size == 0 || size > 64 * 1024 {
            continue;
        }
        let mut buf = alloc::vec![0u8; size as usize];
        let Ok(n) = files::read(window, path, &mut buf) else { continue };
        if let Ok(text) = core::str::from_utf8(&buf[..n]) {
            if let Some(v) = parse_config_webkit(text) {
                return Some(v);
            }
        }
    }
    None
}

pub const INPUT_KEY_DOWN: u32 = 1;
pub const INPUT_KEY_UP: u32 = 2;
pub const INPUT_POINTER_MOVE: u32 = 3;
pub const INPUT_POINTER_DOWN: u32 = 4;
pub const INPUT_POINTER_UP: u32 = 5;
pub const INPUT_SCROLL: u32 = 6;
#[cfg_attr(not(sexos_webkit), allow(dead_code))]
pub const INPUT_RESIZE: u32 = 7;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct SexosInputEvent {
    pub kind: u32,
    pub code: u32,
    pub modifiers: u32,
    pub button: u32,
    pub x: i32,
    pub y: i32,
    pub scroll_dx: i32,
    pub scroll_dy: i32,
    pub utf8_len: u32,
    pub utf8: [u8; 8],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
#[cfg_attr(not(sexos_webkit), allow(dead_code))]
pub struct SexosDirtyRect {
    pub x: i32,
    pub y: i32,
    pub w: u32,
    pub h: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
#[cfg_attr(not(sexos_webkit), allow(dead_code))]
pub struct SexosWebFrame {
    pub pixels: *const u32,
    pub width: u32,
    pub height: u32,
    pub stride_pixels: u32,
    pub format: u32,
    pub sequence: u64,
    pub dmabuf_cap_handle: u64,
    pub swapchain_flags: u32,
    pub dirty_count: u32,
    pub dirty_rects: [SexosDirtyRect; 8],
}

impl Default for SexosWebFrame {
    fn default() -> Self {
        Self {
            pixels: core::ptr::null(),
            width: 0,
            height: 0,
            stride_pixels: 0,
            format: 0,
            sequence: 0,
            dmabuf_cap_handle: 0,
            swapchain_flags: 0,
            dirty_count: 0,
            dirty_rects: [SexosDirtyRect::default(); 8],
        }
    }
}

#[repr(C)]
pub struct SexosWebStatus {
    pub loading: u8,
    pub can_go_back: u8,
    pub can_go_forward: u8,
    pub faulted: u8,
    pub full_engine: u8,
    pub swapchain_ready: u8,
    pub reserved: u16,
    pub progress_pct: u32,
    pub web_process_pid: i32,
    pub network_process_pid: i32,
    pub scroll_y: i32,
    pub url: [u8; 1024],
    pub title: [u8; 256],
    pub error: [u8; 256],
}

impl Default for SexosWebStatus {
    fn default() -> Self {
        Self {
            loading: 0,
            can_go_back: 0,
            can_go_forward: 0,
            faulted: 0,
            full_engine: 0,
            swapchain_ready: 0,
            reserved: 0,
            progress_pct: 0,
            web_process_pid: -1,
            network_process_pid: -1,
            scroll_y: 0,
            url: [0; 1024],
            title: [0; 256],
            error: [0; 256],
        }
    }
}

#[repr(C)]
pub struct SexosNetResponse {
    pub status_code: i32,
    pub err_code: i32,
    pub final_url: *mut core::ffi::c_char,
    pub body: *mut u8,
    pub body_len: usize,
}

#[repr(C)]
#[cfg_attr(not(sexos_webkit), allow(dead_code))]
pub struct SexosNetCallbacks {
    pub userdata: *mut core::ffi::c_void,
    pub fetch: Option<
        unsafe extern "C" fn(
            userdata: *mut core::ffi::c_void,
            method: *const core::ffi::c_char,
            url: *const core::ffi::c_char,
            headers_raw: *const core::ffi::c_char,
            body: *const u8,
            body_len: usize,
            out_resp: *mut SexosNetResponse,
        ) -> i32,
    >,
    pub free_response: Option<
        unsafe extern "C" fn(userdata: *mut core::ffi::c_void, resp: *mut SexosNetResponse),
    >,
}

#[repr(C)]
#[cfg_attr(not(sexos_webkit), allow(dead_code))]
pub struct SexosPlatformCallbacks {
    pub userdata: *mut core::ffi::c_void,
    pub swapchain_call: Option<
        unsafe extern "C" fn(
            userdata: *mut core::ffi::c_void,
            opcode: u64,
            arg0: u64,
            arg1: u64,
            arg2: u64,
            out_val: *mut u64,
        ) -> i32,
    >,
    pub pdx_ipc_send: Option<
        unsafe extern "C" fn(
            userdata: *mut core::ffi::c_void,
            target_pid: u32,
            opcode: u64,
            arg0: u64,
            arg1: u64,
        ) -> i32,
    >,
}

#[cfg(sexos_webkit)]
mod ffi {
    use super::*;
    pub enum SexosWebView {}
    extern "C" {
        pub fn sexos_webkit_create(
            width: u32,
            height: u32,
            net_cb: *const SexosNetCallbacks,
            plat_cb: *const SexosPlatformCallbacks,
        ) -> *mut SexosWebView;
        pub fn sexos_webkit_destroy(view: *mut SexosWebView);
        pub fn sexos_webkit_navigate(view: *mut SexosWebView, url: *const core::ffi::c_char) -> i32;
        pub fn sexos_webkit_load_html(
            view: *mut SexosWebView,
            html: *const core::ffi::c_char,
            base_url: *const core::ffi::c_char,
        ) -> i32;
        pub fn sexos_webkit_go_back(view: *mut SexosWebView) -> i32;
        pub fn sexos_webkit_go_forward(view: *mut SexosWebView) -> i32;
        pub fn sexos_webkit_reload(view: *mut SexosWebView) -> i32;
        pub fn sexos_webkit_stop(view: *mut SexosWebView);
        pub fn sexos_webkit_resize(view: *mut SexosWebView, width: u32, height: u32);
        pub fn sexos_webkit_send_input(view: *mut SexosWebView, ev: *const SexosInputEvent);
        pub fn sexos_webkit_tick(view: *mut SexosWebView, now_ms: u64);
        pub fn sexos_webkit_acquire_frame(view: *mut SexosWebView, out_frame: *mut SexosWebFrame) -> i32;
        pub fn sexos_webkit_get_status(view: *const SexosWebView, out_status: *mut SexosWebStatus);
        pub fn sexos_webkit_webprocess_faulted(view: *const SexosWebView) -> i32;
        pub fn sexos_webkit_is_full_engine() -> i32;
    }
}

/// Host-side network context passed to `NetworkSessionSexos` callbacks so WebKit
/// always fetches through `sex_app::net` / `sex-fetch` / `sex-tls` with SexOS `+net`
/// and PKU permissions enforced.
pub struct NetHostContext {
    window: *mut Window,
}

impl NetHostContext {
    unsafe extern "C" fn fetch_cb(
        userdata: *mut core::ffi::c_void,
        method: *const core::ffi::c_char,
        url: *const core::ffi::c_char,
        _headers_raw: *const core::ffi::c_char,
        body: *const u8,
        body_len: usize,
        out_resp: *mut SexosNetResponse,
    ) -> i32 {
        if userdata.is_null() || url.is_null() || out_resp.is_null() {
            return -22;
        }
        let ctx = unsafe { &mut *(userdata as *mut NetHostContext) };
        let window = unsafe { &mut *ctx.window };
        let url_str = unsafe { cstr_to_str(url) };
        let method_str = if method.is_null() { "GET" } else { unsafe { cstr_to_str(method) } };

        if let Some(html) = crate::built_in(url_str) {
            return fill_response(out_resp, 200, url_str, html.as_bytes());
        }
        if let Some(path) = url_str.strip_prefix("@/") {
            let mut full = String::from("@/");
            full.push_str(path);
            let Ok(size) = files::size(window, full.as_bytes()) else {
                return -2;
            };
            let cap = (size as usize).min(16 << 20);
            let mut buf = alloc::vec![0u8; cap];
            let Ok(n) = files::read(window, full.as_bytes(), &mut buf) else {
                return -5;
            };
            buf.truncate(n);
            return fill_response(out_resp, 200, url_str, &buf);
        }

        let body_slice = if body.is_null() || body_len == 0 {
            &[]
        } else {
            unsafe { core::slice::from_raw_parts(body, body_len) }
        };
        let req = sex_fetch::Request {
            method: method_str,
            url: url_str,
            headers: &[],
            body: body_slice,
            trusted_origin: false,
            referrer: None,
        };
        match net::request(window, &req, None, 16 << 20) {
            Ok(resp) => fill_response(out_resp, resp.head.status as i32, url_str, &resp.body),
            Err(net::Error::NotAllowed) => -13,
            Err(_) => -5,
        }
    }

    unsafe extern "C" fn free_cb(_userdata: *mut core::ffi::c_void, resp: *mut SexosNetResponse) {
        if resp.is_null() {
            return;
        }
        let r = unsafe { &mut *resp };
        if !r.final_url.is_null() {
            let mut len = 0usize;
            while unsafe { *r.final_url.add(len) } != 0 {
                len += 1;
            }
            let _ = unsafe { Vec::from_raw_parts(r.final_url as *mut u8, len + 1, len + 1) };
            r.final_url = core::ptr::null_mut();
        }
        if !r.body.is_null() {
            let _ = unsafe { Vec::from_raw_parts(r.body, r.body_len, r.body_len) };
            r.body = core::ptr::null_mut();
            r.body_len = 0;
        }
    }
}

unsafe fn cstr_to_str<'a>(p: *const core::ffi::c_char) -> &'a str {
    let mut len = 0usize;
    while unsafe { *p.add(len) } != 0 {
        len += 1;
    }
    let slice = unsafe { core::slice::from_raw_parts(p as *const u8, len) };
    core::str::from_utf8(slice).unwrap_or("")
}

fn fill_response(out: *mut SexosNetResponse, status: i32, url: &str, body: &[u8]) -> i32 {
    let mut url_bytes = Vec::with_capacity(url.len() + 1);
    url_bytes.extend_from_slice(url.as_bytes());
    url_bytes.push(0);
    let url_ptr = url_bytes.as_mut_ptr() as *mut core::ffi::c_char;
    core::mem::forget(url_bytes);

    let mut body_vec = body.to_vec();
    let body_len = body_vec.len();
    let body_ptr = if body_len == 0 {
        core::ptr::null_mut()
    } else {
        let p = body_vec.as_mut_ptr();
        core::mem::forget(body_vec);
        p
    };

    unsafe {
        (*out).status_code = status;
        (*out).err_code = 0;
        (*out).final_url = url_ptr;
        (*out).body = body_ptr;
        (*out).body_len = body_len;
    }
    0
}

pub struct WebKitSession {
    #[cfg(sexos_webkit)]
    view: *mut ffi::SexosWebView,
    _net_ctx: alloc::boxed::Box<NetHostContext>,
}

impl WebKitSession {
    pub fn is_linked() -> bool {
        cfg!(sexos_webkit)
    }

    pub fn new(window: *mut Window, width: u32, height: u32) -> Option<Self> {
        #[allow(unused_mut)]
        let mut net_ctx = alloc::boxed::Box::new(NetHostContext { window });
        #[cfg(sexos_webkit)]
        {
            let net_cb = SexosNetCallbacks {
                userdata: (&mut *net_ctx as *mut NetHostContext).cast(),
                fetch: Some(NetHostContext::fetch_cb),
                free_response: Some(NetHostContext::free_cb),
            };
            let plat_cb = SexosPlatformCallbacks {
                userdata: core::ptr::null_mut(),
                swapchain_call: None,
                pdx_ipc_send: None,
            };
            let view = unsafe { ffi::sexos_webkit_create(width, height, &net_cb, &plat_cb) };
            if view.is_null() {
                return None;
            }
            return Some(Self { view, _net_ctx: net_ctx });
        }
        #[cfg(not(sexos_webkit))]
        {
            let _ = (width, height, NetHostContext::fetch_cb as unsafe extern "C" fn(_, _, _, _, _, _, _) -> i32, NetHostContext::free_cb as unsafe extern "C" fn(_, _));
            let _ = net_ctx.window;
            None
        }
    }

    pub fn navigate(&mut self, url: &str) -> i32 {
        #[cfg(sexos_webkit)]
        {
            let mut buf = Vec::with_capacity(url.len() + 1);
            buf.extend_from_slice(url.as_bytes());
            buf.push(0);
            unsafe { ffi::sexos_webkit_navigate(self.view, buf.as_ptr().cast()) }
        }
        #[cfg(not(sexos_webkit))]
        {
            let _ = url;
            -1
        }
    }

    pub fn load_html(&mut self, html: &str, base_url: &str) -> i32 {
        #[cfg(sexos_webkit)]
        {
            let mut hbuf = Vec::with_capacity(html.len() + 1);
            hbuf.extend_from_slice(html.as_bytes());
            hbuf.push(0);
            let mut ubuf = Vec::with_capacity(base_url.len() + 1);
            ubuf.extend_from_slice(base_url.as_bytes());
            ubuf.push(0);
            unsafe { ffi::sexos_webkit_load_html(self.view, hbuf.as_ptr().cast(), ubuf.as_ptr().cast()) }
        }
        #[cfg(not(sexos_webkit))]
        {
            let _ = (html, base_url);
            -1
        }
    }

    pub fn go_back(&mut self) -> bool {
        #[cfg(sexos_webkit)]
        { unsafe { ffi::sexos_webkit_go_back(self.view) == 0 } }
        #[cfg(not(sexos_webkit))]
        { false }
    }

    pub fn go_forward(&mut self) -> bool {
        #[cfg(sexos_webkit)]
        { unsafe { ffi::sexos_webkit_go_forward(self.view) == 0 } }
        #[cfg(not(sexos_webkit))]
        { false }
    }

    pub fn reload(&mut self) -> bool {
        #[cfg(sexos_webkit)]
        { unsafe { ffi::sexos_webkit_reload(self.view) == 0 } }
        #[cfg(not(sexos_webkit))]
        { false }
    }

    #[cfg_attr(not(sexos_webkit), allow(dead_code))]
    pub fn stop(&mut self) {
        #[cfg(sexos_webkit)]
        unsafe { ffi::sexos_webkit_stop(self.view) }
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        #[cfg(sexos_webkit)]
        unsafe { ffi::sexos_webkit_resize(self.view, width, height) }
        #[cfg(not(sexos_webkit))]
        let _ = (width, height);
    }

    pub fn send_input(&mut self, ev: &SexosInputEvent) {
        #[cfg(sexos_webkit)]
        unsafe { ffi::sexos_webkit_send_input(self.view, ev) }
        #[cfg(not(sexos_webkit))]
        let _ = ev;
    }

    pub fn tick(&mut self, now_ms: u64) {
        #[cfg(sexos_webkit)]
        unsafe { ffi::sexos_webkit_tick(self.view, now_ms) }
        #[cfg(not(sexos_webkit))]
        let _ = now_ms;
    }

    pub fn webprocess_faulted(&self) -> bool {
        #[cfg(sexos_webkit)]
        { unsafe { ffi::sexos_webkit_webprocess_faulted(self.view) != 0 } }
        #[cfg(not(sexos_webkit))]
        { false }
    }

    pub fn status(&self) -> SexosWebStatus {
        let mut st = SexosWebStatus::default();
        #[cfg(sexos_webkit)]
        unsafe { ffi::sexos_webkit_get_status(self.view, &mut st) };
        #[cfg(not(sexos_webkit))]
        let _ = &mut st;
        st
    }

    pub fn is_full_engine() -> bool {
        #[cfg(sexos_webkit)]
        { unsafe { ffi::sexos_webkit_is_full_engine() != 0 } }
        #[cfg(not(sexos_webkit))]
        { false }
    }

    /// Copy the current WebKit frame into Kaleidoscope's `Window` pixel surface
    /// inside `[pane_x..pane_x+pane_w, top_y..win_h]`.
    pub fn blit_to_pixels(
        &mut self,
        dst: &mut [u32],
        win_w: usize,
        win_h: usize,
        pane_x: usize,
        top_y: usize,
    ) -> bool {
        #[cfg(sexos_webkit)]
        {
            let mut frame = SexosWebFrame::default();
            if unsafe { ffi::sexos_webkit_acquire_frame(self.view, &mut frame) } != 0 || frame.pixels.is_null() {
                return false;
            }
            let copy_w = (frame.width as usize).min(win_w.saturating_sub(pane_x));
            let copy_h = (frame.height as usize).min(win_h.saturating_sub(top_y));
            let stride = frame.stride_pixels as usize;
            let src = unsafe { core::slice::from_raw_parts(frame.pixels, stride.saturating_mul(frame.height as usize)) };
            for row in 0..copy_h {
                let s_off = row * stride;
                let d_off = (top_y + row) * win_w + pane_x;
                if d_off + copy_w <= dst.len() && s_off + copy_w <= src.len() {
                    dst[d_off..d_off + copy_w].copy_from_slice(&src[s_off..s_off + copy_w]);
                }
            }
            true
        }
        #[cfg(not(sexos_webkit))]
        {
            let _ = (dst, win_w, win_h, pane_x, top_y);
            false
        }
    }
}

impl Drop for WebKitSession {
    fn drop(&mut self) {
        #[cfg(sexos_webkit)]
        if !self.view.is_null() {
            unsafe { ffi::sexos_webkit_destroy(self.view) };
            self.view = core::ptr::null_mut();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn engine_selection_respects_link_cli_and_config() {
        // Linked default -> WebKit
        let s = select_engine("https://example.org", None, true);
        assert_eq!(s.mode, EngineMode::WebKit);

        // Linked + --engine=rust -> RustFallback
        let s = select_engine("--engine=rust https://example.org", None, true);
        assert_eq!(s.mode, EngineMode::RustFallback);

        // Linked + KALEIDOSCOPE_WEBKIT=0 in config -> RustFallback
        let cfg = parse_config_webkit("# comment\nKALEIDOSCOPE_WEBKIT = 0\n");
        assert_eq!(cfg, Some(false));
        assert_eq!(select_engine("", cfg, true).mode, EngineMode::RustFallback);

        // Linked + KALEIDOSCOPE_WEBKIT=false config overridden by --engine=webkit
        assert_eq!(select_engine("--engine=webkit", Some(false), true).mode, EngineMode::WebKit);

        // Unlinked -> always RustFallback cleanly
        let s = select_engine("--engine=webkit", Some(true), false);
        assert_eq!(s.mode, EngineMode::RustFallback);
        assert!(s.requested_webkit);
    }
}
