// SPDX-License-Identifier: GPL-3.0-only
//! WebKit (WPE SexOS port) engine bridge for Kaleidoscope (`apps/web`).
//!
//! When `libwebkit_sexos.a` is linked (`cfg(sexos_webkit)`) **and** carries the
//! full WPE WebKit engine (`WebKitSession::is_full_engine()`), Kaleidoscope boots
//! in [`EngineMode::WebKit`] by default unless overridden with `--engine=rust` or
//! `KALEIDOSCOPE_WEBKIT=0`. When only the non-full shim is linked, Kaleidoscope
//! defaults cleanly to [`EngineMode::RustFallback`] (`sex-html` + `sex-js`)
//! unless explicitly opted in.

use alloc::string::String;
use alloc::vec::Vec;
use core::marker::PhantomData;
use core::sync::atomic::{AtomicPtr, Ordering};
use sex_app::{files, net, Window};

pub use crate::webkit_policy::{
    parse_config_webkit, select_engine, should_blit_webkit, url_uses_rust_fallback, EngineMode,
};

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
///
/// Never retains a long-lived `*mut Window`: each `WebKitSession` call that may
/// trigger a network callback binds `&mut Window` exclusively via [`ScopedNetWindow`]
/// for the duration of the FFI call and atomically takes/restores the pointer in
/// [`NetHostContext::fetch_cb`], preventing Stacked-Borrows aliasing UB.
pub struct NetHostContext {
    window: AtomicPtr<Window>,
}

struct ScopedNetWindow<'a> {
    ctx: &'a NetHostContext,
    _window: PhantomData<&'a mut Window>,
}

impl<'a> ScopedNetWindow<'a> {
    fn new(ctx: &'a NetHostContext, window: &'a mut Window) -> Self {
        ctx.window.store(window as *mut Window, Ordering::Release);
        Self {
            ctx,
            _window: PhantomData,
        }
    }
}

impl Drop for ScopedNetWindow<'_> {
    fn drop(&mut self) {
        self.ctx.window.store(core::ptr::null_mut(), Ordering::Release);
    }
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
        let ctx = unsafe { &*(userdata as *const NetHostContext) };
        let win_ptr = ctx.window.swap(core::ptr::null_mut(), Ordering::AcqRel);
        if win_ptr.is_null() {
            return -13;
        }
        let window = unsafe { &mut *win_ptr };
        let rc = Self::fetch_with_window(window, method, url, body, body_len, out_resp);
        ctx.window.store(win_ptr, Ordering::Release);
        rc
    }

    fn fetch_with_window(
        window: &mut Window,
        method: *const core::ffi::c_char,
        url: *const core::ffi::c_char,
        body: *const u8,
        body_len: usize,
        out_resp: *mut SexosNetResponse,
    ) -> i32 {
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

    pub fn new(width: u32, height: u32) -> Option<Self> {
        let net_ctx = alloc::boxed::Box::new(NetHostContext {
            window: AtomicPtr::new(core::ptr::null_mut()),
        });
        #[cfg(sexos_webkit)]
        {
            let net_cb = SexosNetCallbacks {
                userdata: (&*net_ctx as *const NetHostContext).cast_mut().cast(),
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
            let _ = &net_ctx.window;
            let _ = ScopedNetWindow::new;
            None
        }
    }

    pub fn navigate(&mut self, window: &mut Window, url: &str) -> i32 {
        let _guard = ScopedNetWindow::new(&self._net_ctx, window);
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

    pub fn load_html(&mut self, window: &mut Window, html: &str, base_url: &str) -> i32 {
        let _guard = ScopedNetWindow::new(&self._net_ctx, window);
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

    pub fn go_back(&mut self, window: &mut Window) -> bool {
        let _guard = ScopedNetWindow::new(&self._net_ctx, window);
        #[cfg(sexos_webkit)]
        { unsafe { ffi::sexos_webkit_go_back(self.view) == 0 } }
        #[cfg(not(sexos_webkit))]
        { false }
    }

    pub fn go_forward(&mut self, window: &mut Window) -> bool {
        let _guard = ScopedNetWindow::new(&self._net_ctx, window);
        #[cfg(sexos_webkit)]
        { unsafe { ffi::sexos_webkit_go_forward(self.view) == 0 } }
        #[cfg(not(sexos_webkit))]
        { false }
    }

    pub fn reload(&mut self, window: &mut Window) -> bool {
        let _guard = ScopedNetWindow::new(&self._net_ctx, window);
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

    pub fn send_input(&mut self, window: &mut Window, ev: &SexosInputEvent) {
        let _guard = ScopedNetWindow::new(&self._net_ctx, window);
        #[cfg(sexos_webkit)]
        unsafe { ffi::sexos_webkit_send_input(self.view, ev) }
        #[cfg(not(sexos_webkit))]
        let _ = ev;
    }

    pub fn tick(&mut self, window: &mut Window, now_ms: u64) {
        let _guard = ScopedNetWindow::new(&self._net_ctx, window);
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
        pane_w: usize,
        top_y: usize,
    ) -> bool {
        #[cfg(sexos_webkit)]
        {
            let mut frame = SexosWebFrame::default();
            if unsafe { ffi::sexos_webkit_acquire_frame(self.view, &mut frame) } != 0 || frame.pixels.is_null() {
                return false;
            }
            let stride = frame.stride_pixels as usize;
            let src = unsafe { core::slice::from_raw_parts(frame.pixels, stride.saturating_mul(frame.height as usize)) };
            crate::webkit_policy::blit_frame_pixels(
                dst,
                win_w,
                win_h,
                pane_x,
                pane_w,
                top_y,
                src,
                frame.width as usize,
                frame.height as usize,
                stride,
            )
        }
        #[cfg(not(sexos_webkit))]
        {
            let _ = (dst, win_w, win_h, pane_x, pane_w, top_y);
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
