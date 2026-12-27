// SPDX-License-Identifier: GPL-3.0-only
//! SDL2 for SexOS programs. A C program that uses SDL links this crate and gets a
//! static SDL2 (vendor/SDL2-2.30.9, zlib) built for SexOS. These are the backends:
//!
//! * video: the program's own window. SDL's window surface is the window's pixel
//!   area, and `SDL_UpdateWindowSurface` shows it.
//! * events: keys, pointer and close from Shell, as SDL keyboard, text, mouse and
//!   window events.
//! * audio: the program's sound ring, which Bell mixes into the sound card. SDL's
//!   mixing thread is a sex-libc pthread, so it runs on one of the program's workers.
//! * timers: sex-libc's `clock_gettime` and `nanosleep`.
//!
//! Joysticks, USB/BT game controllers (HIDAPI mapping), Vulkan (`VK_SEXOS_surface`),
//! timers, video and audio are enabled; OpenGL and shared objects are off.
//!
//! The C side (crates/sex-sdl/c) calls the `extern "C"` functions below. Nothing here
//! goes past the program's own window and sound ring, so SDL holds only the authority
//! of the program's BOOT row.
//!
//! A program uses it with `use sex_sdl as _;`. Its build script finds SDL's headers in
//! `DEP_SDL2_INCLUDE` (`#include <SDL.h>`).
pub mod controller;
pub mod vulkan;

#[cfg(target_os = "hermit")]
use sex_libc as _;
pub use sex_fpkit::sdl_bridge;

#[cfg(target_os = "hermit")]
mod shim {
    use core::ffi::{c_char, CStr};
    use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use sex_fpkit::sdl_bridge::{
        SEX_SDL_CLOSE, SEX_SDL_FULLSCREEN, SEX_SDL_KEY, SEX_SDL_KEY_UP, SEX_SDL_MOD_ALT,
        SEX_SDL_MOD_KEYPAD, SEX_SDL_POINTER, SEX_SDL_PTR_DOWN, SEX_SDL_PTR_LEAVE,
        SEX_SDL_PTR_MOVE, SEX_SDL_PTR_UP, SEX_SDL_PTR_WHEEL, SEX_SDL_RESIZE,
    };
    use sex_std::sex_app::{self, sound::Sound, Event, Window};
    use sex_std::sex_pdx::app_pointer::Kind;
    use std::sync::Mutex;

    #[repr(C)]
    pub struct SexSdlEvent {
        kind: i32,
        code: i32,
        shift: i32,
        control: i32,
        text: i32,
        x: i32,
        y: i32,
        buttons: i32,
        pointer: i32,
        detail: i32,
    }

    /// The window is the main task's: SDL's video calls come from the thread that
    /// called SDL_Init, as SDL requires.
    fn window() -> &'static mut Window { sex_std::window() }

    #[no_mangle]
    pub unsafe extern "C" fn sex_sdl_window_pixels(len: *mut u64) -> *mut u32 {
        // SDL keeps its own framebuffer and copies every pixel of it here before each
        // present, so the page need not hold the last frame (see `Window::frame`).
        let window = window();
        let room = window.room();
        let pixels = window.frame(room, 1);
        if !len.is_null() { unsafe { *len = pixels.len() as u64 }; }
        pixels.as_mut_ptr()
    }

    #[no_mangle]
    pub unsafe extern "C" fn sex_sdl_window_size(w: *mut i32, h: *mut i32) {
        let (width, height) = window().size();
        crate::vulkan::set_drawable_size(width as i32, height as i32);
        unsafe { *w = width as i32; *h = height as i32; }
    }

    #[no_mangle]
    pub extern "C" fn sex_sdl_window_surface_id() -> u64 {
        window().surface()
    }

    #[no_mangle]
    pub unsafe extern "C" fn sex_sdl_window_drawable_size(w: *mut i32, h: *mut i32) {
        let (width, height) = window().size();
        crate::vulkan::set_drawable_size(width as i32, height as i32);
        if !w.is_null() { unsafe { *w = width as i32 }; }
        if !h.is_null() { unsafe { *h = height as i32 }; }
    }

    static PRESENTED: AtomicU64 = AtomicU64::new(0);
    static LAST_FULLSCREEN: AtomicBool = AtomicBool::new(false);
    static PENDING_RESIZE: Mutex<Option<(i32, i32)>> = Mutex::new(None);

    #[no_mangle]
    pub extern "C" fn sex_sdl_window_present(w: i32, h: i32) {
        let now_us = sex_std::sex_pdx::get_ticks().saturating_mul(1000);
        let wait_us = crate::vulkan::record_window_present(now_us);
        if wait_us >= 1000 {
            let _ = sex_std::sex_pdx::sys_wait_self_ticks(wait_us / 1000);
        }
        let window = window();
        window.show_pixels(w.max(0) as usize, h.max(0) as usize);
        // The first frames and then one in a thousand, so a game does not flood the record.
        let n = PRESENTED.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 4 || n % 1000 == 0 { sex_std::record(&format!("[sdl.present] n={n} w={w} h={h}")); }
    }

    #[no_mangle]
    pub unsafe extern "C" fn sex_sdl_window_title(title: *const c_char) {
        if title.is_null() { return; }
        let bytes = unsafe { CStr::from_ptr(title) }.to_bytes();
        window().title(bytes);
    }

    fn drain_app_gamepads() {
        while let Some(ev) = sex_app::gamepad::poll() {
            match ev {
                sex_app::gamepad::PadEvent::Attach(info) => {
                    crate::controller::push_live_attach(
                        info.dev_id,
                        info.bus,
                        info.vendor,
                        info.product,
                        info.version,
                    );
                }
                sex_app::gamepad::PadEvent::Report { dev_id, len, data } => {
                    crate::controller::push_live_report(dev_id, data[..len as usize].to_vec());
                }
                sex_app::gamepad::PadEvent::Detach(dev_id) => {
                    crate::controller::detach_live_device(dev_id);
                }
            }
        }
    }

    #[no_mangle]
    pub extern "C" fn sex_sdl_window_set_fullscreen(on: i32) -> i32 {
        let want = on != 0;
        let sent = window().set_fullscreen(want);
        sex_std::record(&format!("[sdl.fullscreen] req={} sent={}", want as u8, sent as u8));
        sent as i32
    }

    #[no_mangle]
    pub extern "C" fn sex_sdl_window_fullscreen() -> i32 {
        window().fullscreen() as i32
    }

    #[no_mangle]
    pub unsafe extern "C" fn sex_sdl_poll(out: *mut SexSdlEvent) -> i32 {
        if let Ok(mut pending) = PENDING_RESIZE.lock() {
            if let Some((w, h)) = pending.take() {
                let e = SexSdlEvent { kind: SEX_SDL_RESIZE, code: 0, shift: 0, control: 0, text: 0, x: w, y: h, buttons: 0, pointer: 0, detail: 0 };
                unsafe { out.write(e) };
                return 1;
            }
        }
        let polled = window().poll();
        drain_app_gamepads();
        let Some(event) = polled else { return 0 };
        let mut e = SexSdlEvent { kind: 0, code: 0, shift: 0, control: 0, text: 0, x: 0, y: 0, buttons: 0, pointer: 0, detail: 0 };
        match event {
            Event::Key(key) => {
                e.kind = SEX_SDL_KEY;
                e.code = key.code as i32;
                e.shift = key.shift as i32;
                e.control = key.control as i32;
                e.text = sex_app::typed(key).map_or(0, |c| c as i32);
                e.detail = (if key.alt { SEX_SDL_MOD_ALT } else { 0 })
                    | (if key.keypad { SEX_SDL_MOD_KEYPAD } else { 0 });
                sex_std::record(&format!("[sdl.key] code={:#04x} shift={} control={} alt={} text={}", key.code, e.shift, e.control, key.alt as i32, e.text));
            }
            Event::KeyUp(key) => {
                e.kind = SEX_SDL_KEY_UP;
                e.code = key.code as i32;
                e.shift = key.shift as i32;
                e.control = key.control as i32;
                e.detail = (if key.alt { SEX_SDL_MOD_ALT } else { 0 })
                    | (if key.keypad { SEX_SDL_MOD_KEYPAD } else { 0 });
            }
            Event::Pointer(p) => {
                e.kind = SEX_SDL_POINTER;
                e.x = p.x as i32;
                e.y = p.y as i32;
                e.buttons = p.buttons as i32;
                (e.pointer, e.detail) = match p.kind {
                    Kind::Move => (SEX_SDL_PTR_MOVE, 0),
                    Kind::Down { button } => (SEX_SDL_PTR_DOWN, button as i32),
                    Kind::Up { button } => (SEX_SDL_PTR_UP, button as i32),
                    Kind::Wheel { steps } => (SEX_SDL_PTR_WHEEL, steps as i32),
                    Kind::Leave => (SEX_SDL_PTR_LEAVE, 0),
                };
            }
            Event::Close => {
                e.kind = SEX_SDL_CLOSE;
                sex_std::record("[sdl.close]");
            }
            Event::Resize { width, height } => {
                let fs_now = window().fullscreen();
                let fs_prev = LAST_FULLSCREEN.swap(fs_now, Ordering::Relaxed);
                if fs_now != fs_prev {
                    if let Ok(mut pending) = PENDING_RESIZE.lock() {
                        *pending = Some((width as i32, height as i32));
                    }
                    e.kind = SEX_SDL_FULLSCREEN;
                    e.detail = fs_now as i32;
                } else {
                    e.kind = SEX_SDL_RESIZE;
                    e.x = width as i32;
                    e.y = height as i32;
                }
            }
            // SDL games take no drops, menus, or visibility changes yet.
            Event::Drop { .. } | Event::DragEnded { .. } | Event::Menu(_) | Event::Hidden(_) | Event::Shown => return 0,
        }
        unsafe { out.write(e) };
        1
    }

    /// The sound ring, shared by SDL's audio thread and the main task. The ring is
    /// memory the whole program maps, so any of its tasks may write it; the mutex
    /// keeps them from writing it at once.
    struct Shared(Option<Sound>);
    unsafe impl Send for Shared {}
    static SOUND: Mutex<Shared> = Mutex::new(Shared(None));

    #[no_mangle]
    pub extern "C" fn sex_sdl_audio_open(rate: u32) -> i32 {
        let Ok(mut guard) = SOUND.lock() else { return 0 };
        let held = &mut guard.0;
        if held.is_none() { *held = Sound::open(); } else if let Some(s) = held.as_mut() { s.reopen(); }
        let Some(sound) = held.as_mut() else { return 0 };
        sound.set_rate(rate);
        sex_std::record(&format!("[sdl.audio.open] rate={rate}"));
        1
    }

    #[no_mangle]
    pub unsafe extern "C" fn sex_sdl_audio_write(frames: *const i16, count: u64) -> u64 {
        let Ok(mut held) = SOUND.lock() else { return 0 };
        let Some(sound) = held.0.as_mut() else { return 0 };
        let frames = unsafe { core::slice::from_raw_parts(frames as *const [i16; 2], count as usize) };
        sound.write(frames) as u64
    }

    #[no_mangle]
    pub extern "C" fn sex_sdl_audio_room() -> u64 {
        SOUND.lock().ok().and_then(|s| s.0.as_ref().map(|s| s.room() as u64)).unwrap_or(0)
    }

    #[no_mangle]
    pub extern "C" fn sex_sdl_audio_pending() -> u64 {
        SOUND.lock().ok().and_then(|s| s.0.as_ref().map(|s| s.pending())).unwrap_or(0)
    }

    #[no_mangle]
    pub extern "C" fn sex_sdl_audio_close() {
        let Ok(mut held) = SOUND.lock() else { return };
        if let Some(sound) = held.0.as_mut() {
            sex_std::record(&format!("[sdl.audio.close] written={} played={}", sound.written(), sound.played()));
            sound.close();
        }
    }

    #[no_mangle]
    pub unsafe extern "C" fn sex_sdl_record(line: *const c_char) {
        if line.is_null() { return; }
        sex_std::record(&unsafe { CStr::from_ptr(line) }.to_string_lossy());
    }
}
