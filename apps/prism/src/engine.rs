// SPDX-License-Identifier: GPL-3.0-only
//! The engine's C face (ports/webkit/host/sexos_web.h), as Rust sees it. Kept by hand:
//! the header is the truth; a change there is made here in the same commit.
#![allow(non_camel_case_types, dead_code)]
use core::ffi::{c_char, c_int, c_void};

#[repr(C)]
pub struct sexos_web_view { _private: [u8; 0] }

#[repr(C)]
pub struct sexos_web_view_host {
    pub context: *mut c_void,
    pub needs_paint: Option<extern "C" fn(*mut c_void, c_int, c_int, c_int, c_int)>,
    pub title: Option<extern "C" fn(*mut c_void, *const c_char)>,
    pub address: Option<extern "C" fn(*mut c_void, *const c_char)>,
    pub loading: Option<extern "C" fn(*mut c_void, c_int, c_int)>,
    pub failed: Option<extern "C" fn(*mut c_void, *const c_char, c_int, *const c_char)>,
    pub cursor: Option<extern "C" fn(*mut c_void, c_int)>,
    pub hover: Option<extern "C" fn(*mut c_void, *const c_char)>,
    pub open: Option<extern "C" fn(*mut c_void, *const c_char)>,
    pub download: Option<extern "C" fn(*mut c_void, *const c_char, *const c_char)>,
    pub visited: Option<extern "C" fn(*mut c_void, *const c_char)>,
    pub console: Option<extern "C" fn(*mut c_void, c_int, *const c_char, *const c_char, c_int)>,
    pub alert: Option<extern "C" fn(*mut c_void, *const c_char)>,
    pub confirm: Option<extern "C" fn(*mut c_void, *const c_char) -> c_int>,
    pub close: Option<extern "C" fn(*mut c_void)>,
}

impl sexos_web_view_host {
    /// A table that tells the host nothing yet.
    pub const fn empty() -> Self {
        Self {
            context: core::ptr::null_mut(), needs_paint: None, title: None, address: None, loading: None, failed: None,
            cursor: None, hover: None, open: None, download: None, visited: None, console: None, alert: None, confirm: None, close: None,
        }
    }
}

pub const SHIFT: c_int = 1;
pub const CONTROL: c_int = 2;
pub const ALT: c_int = 4;
pub const BUTTON_NONE: c_int = -1;

unsafe extern "C" {
    pub fn sexos_web_initialize();
    pub fn sexos_web_add_font(bytes: *const u8, length: usize) -> c_int;
    pub fn sexos_web_pump();
    pub fn sexos_web_view_create(width: c_int, height: c_int) -> *mut sexos_web_view;
    pub fn sexos_web_view_destroy(view: *mut sexos_web_view);
    pub fn sexos_web_view_set_host(view: *mut sexos_web_view, host: *const sexos_web_view_host);
    pub fn sexos_web_view_resize(view: *mut sexos_web_view, width: c_int, height: c_int);
    pub fn sexos_web_view_load_url(view: *mut sexos_web_view, url: *const c_char);
    pub fn sexos_web_view_load_html(view: *mut sexos_web_view, html: *const c_char, length: usize, base_url: *const c_char);
    pub fn sexos_web_view_run_script(view: *mut sexos_web_view, script: *const c_char, length: usize);
    pub fn sexos_web_view_reload(view: *mut sexos_web_view);
    pub fn sexos_web_view_stop(view: *mut sexos_web_view);
    pub fn sexos_web_view_can_go(view: *const sexos_web_view, steps: c_int) -> c_int;
    pub fn sexos_web_view_go(view: *mut sexos_web_view, steps: c_int);
    pub fn sexos_web_view_is_loading(view: *const sexos_web_view) -> c_int;
    pub fn sexos_web_view_title(view: *const sexos_web_view, out: *mut c_char, capacity: usize) -> usize;
    pub fn sexos_web_view_url(view: *const sexos_web_view, out: *mut c_char, capacity: usize) -> usize;
    pub fn sexos_web_view_paint(view: *mut sexos_web_view, pixels: *mut u8, width: c_int, height: c_int, stride: c_int) -> c_int;
    pub fn sexos_web_view_paint_rect(view: *mut sexos_web_view, pixels: *mut u8, width: c_int, height: c_int, stride: c_int, dx: c_int, dy: c_int, dw: c_int, dh: c_int) -> c_int;
    pub fn sexos_web_view_mouse_move(view: *mut sexos_web_view, x: c_int, y: c_int, held: c_int, modifiers: c_int);
    pub fn sexos_web_view_mouse_button(view: *mut sexos_web_view, x: c_int, y: c_int, button: c_int, down: c_int, clicks: c_int, modifiers: c_int);
    pub fn sexos_web_view_wheel(view: *mut sexos_web_view, x: c_int, y: c_int, dx: f32, dy: f32, modifiers: c_int) -> c_int;
    pub fn sexos_web_view_key(view: *mut sexos_web_view, down: c_int, virtual_key: c_int, key: *const c_char, code: *const c_char, text: *const c_char, modifiers: c_int, repeat: c_int) -> c_int;
    pub fn sexos_web_view_set_focused(view: *mut sexos_web_view, focused: c_int);
    pub fn sexos_web_view_set_visible(view: *mut sexos_web_view, visible: c_int);
}
