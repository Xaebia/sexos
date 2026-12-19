// SPDX-License-Identifier: GPL-3.0-only
//! Fernbank Island on SexOS: the Foreplay engine's island (walk, climb, swim,
//! surf, drive, fly) in this program's window.
//!
//! The engine runs through `foreplay_showcase::play::host::HostSession`: this
//! program feeds it keys and pointer motion, blits each RGBA frame into the
//! window page (XRGB), and plays its sound into the program's sound ring. The
//! GPU work goes to Vulkan; with the `nvk` feature that is Mesa NVK linked into
//! the program, without it the window says the build has no Vulkan driver.
//!
//! `run fernbank [--spawn plaza|car|surf|skydive|harbor|lookout]
//! [--project Game.fpproject] [--fullscreen] [--frames N] [--width W --height H]`.
//! Serial lines for the x17 check: `[fpkit.ready]`, `[fpkit.frame]` (first four,
//! then every 600th), `[fpkit.closed]`, or `[fpkit.novulkan]` / `[fpkit.error]`.
/// The six calls Mesa NVK's archive makes into the program (GPU service
/// ring, yield, windows), shared with every Mesa program on SexOS.
#[cfg(feature = "nvk")]
#[path = "../../../ports/mesa/service/nvk_platform.rs"]
mod nvk_platform;

use foreplay_showcase::play::host::{HostSession, Key, Mouse};
use sex_libc as _;
use sex_std::sex_app::{sound::Sound, Event};
use std::time::Instant;

/// Without the `nvk` feature nothing provides the Vulkan entry: answer every
/// lookup with null, and never build the renderer (wgpu would abort on it).
#[cfg(not(feature = "nvk"))]
#[unsafe(no_mangle)]
extern "system" fn vk_icdGetInstanceProcAddr(_instance: usize, _name: *const core::ffi::c_char) -> Option<unsafe extern "system" fn()> {
    None
}

/// PS/2 set-1 scancode (what Shell sends) to the game's key.
fn game_key(code: u8) -> Option<Key> {
    Some(match code {
        0x11 => Key::W, 0x1E => Key::A, 0x1F => Key::S, 0x20 => Key::D,
        0x48 => Key::Up, 0x50 => Key::Down, 0x4B => Key::Left, 0x4D => Key::Right,
        0x39 => Key::Space, 0x2A => Key::Shift, 0x36 => Key::ShiftRight, 0x1D => Key::Ctrl,
        0x2E => Key::C, 0x12 => Key::E, 0x21 => Key::F, 0x22 => Key::G, 0x30 => Key::B,
        0x25 => Key::K, 0x24 => Key::J, 0x2D => Key::X, 0x2F => Key::V, 0x10 => Key::Q,
        0x13 => Key::R, 0x0F => Key::Tab,
        0x02..=0x0A => Key::Digit(code - 0x01),
        _ => return None,
    })
}

/// RGBA8 rows into the window's XRGB8888 page.
fn blit(rgba: &[u8], out: &mut [u32]) {
    for (px, o) in rgba.chunks_exact(4).zip(out.iter_mut()) {
        *o = (px[0] as u32) << 16 | (px[1] as u32) << 8 | px[2] as u32;
    }
}

/// One line of text in the window when the island cannot run.
fn show_message(lines: &[&str]) {
    let window = sex_std::window();
    for l in lines {
        println!("{l}");
    }
    while let Some(e) = window.poll() {
        if matches!(e, Event::Close) {
            return;
        }
    }
}

fn main() {
    // Flags this program reads; the rest go to the engine unchanged.
    let mut args = Vec::new();
    let mut frames_limit: Option<u64> = None;
    let mut fullscreen = false;
    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        match a.as_str() {
            "--fullscreen" => fullscreen = true,
            "--windowed" => fullscreen = false,
            "--frames" => frames_limit = it.next().and_then(|v| v.parse().ok()),
            _ => args.push(a),
        }
    }
    sex_std::name_window(b"Fernbank Island");

    if cfg!(not(feature = "nvk")) {
        sex_std::record("[fpkit.novulkan] this build has no Vulkan driver (build with --features nvk)");
        show_message(&[
            "Fernbank Island",
            "This build has no Vulkan driver linked in.",
            "Build apps/fernbank-island with --features nvk (Mesa NVK for the RTX 3070).",
        ]);
        return;
    }

    #[cfg(feature = "nvk")]
    {
        // What a Vulkan loader does first: agree the ICD interface version.
        unsafe extern "C" {
            fn vk_icdNegotiateLoaderICDInterfaceVersion(version: *mut u32) -> i32;
        }
        let mut v: u32 = 5;
        let r = unsafe { vk_icdNegotiateLoaderICDInterfaceVersion(&mut v) };
        sex_std::record(&format!("[fpkit.nvk] icd interface v{v} result={r}"));
    }

    let window = sex_std::window();
    if fullscreen {
        window.set_fullscreen(true);
    }
    let (w, h) = window.size();
    if !args.iter().any(|a| a == "--width") {
        args.extend(["--width".into(), w.max(320).to_string(), "--height".into(), h.max(180).to_string()]);
    }
    let mut session = match HostSession::new(&args) {
        Ok(s) => s,
        Err(e) => {
            sex_std::record(&format!("[fpkit.error] {e}"));
            show_message(&["Fernbank Island could not start:", &e]);
            return;
        }
    };
    let (sw, sh) = session.size();
    sex_std::record(&format!("[fpkit.ready] {sw}x{sh} rate={}", session.sample_rate()));

    let mut sound = Sound::open();
    if let Some(s) = sound.as_mut() {
        s.set_rate(session.sample_rate());
    }
    let mut mix = vec![[0.0f32; 2]; 4096];
    let mut pcm: Vec<[i16; 2]> = Vec::with_capacity(4096);
    let mut last_pointer: Option<(i16, i16)> = None;
    let mut held = (false, false);
    let mut last = Instant::now();
    let mut n: u64 = 0;
    'run: loop {
        while let Some(event) = window.poll() {
            match event {
                Event::Close => break 'run,
                Event::Resize { width, height } => session.resize(width as u32, height as u32),
                Event::Key(k) => {
                    if let Some(key) = game_key(k.code) {
                        session.input().key(key, true);
                    }
                }
                Event::KeyUp(k) => {
                    if let Some(key) = game_key(k.code) {
                        session.input().key(key, false);
                    }
                }
                Event::Pointer(p) => {
                    if let Some((x0, y0)) = last_pointer {
                        session.input().mouse_motion((p.x - x0) as f64, (p.y - y0) as f64);
                    }
                    last_pointer = Some((p.x, p.y));
                    let now = (p.buttons & 1 != 0, p.buttons & 2 != 0);
                    if now.0 != held.0 {
                        session.input().button(Mouse::Left, now.0);
                    }
                    if now.1 != held.1 {
                        session.input().button(Mouse::Right, now.1);
                    }
                    held = now;
                }
                _ => {}
            }
        }
        let now = Instant::now();
        let dt = now.duration_since(last).as_secs_f64();
        last = now;
        let (fw, fh) = session.size();
        let img = session.frame(dt);
        let page = window.frame(fw as usize, fh as usize);
        blit(img.as_raw(), page);
        window.show_frame(fw as usize, fh as usize);
        n += 1;
        if n <= 4 || n % 600 == 0 {
            sex_std::record(&format!("[fpkit.frame] n={n} t={:.2} {:.1}ms", session.time(), dt * 1000.0));
        }
        if let Some(s) = sound.as_mut() {
            let want = s.room().min(mix.len());
            let got = session.audio(&mut mix[..want]);
            pcm.clear();
            pcm.extend(mix[..got].iter().map(|f| [(f[0].clamp(-1.0, 1.0) * 32767.0) as i16, (f[1].clamp(-1.0, 1.0) * 32767.0) as i16]));
            s.write(&pcm);
        }
        if frames_limit.is_some_and(|l| n >= l) {
            break;
        }
    }
    sex_std::record(&format!("[fpkit.closed] frames={n} t={:.2}", session.time()));
}
