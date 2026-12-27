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
//! [--project Game.fpproject] [--fullscreen] [--no-rt] [--frames N] [--width W --height H]`.
//! Serial lines for the x17 check, each ending in `app=fernbank` (so
//! `hw fernbank` finds them): `[fpkit.start]`, `[fpkit.nvk]`, `[fpkit.stage]`,
//! `[fpkit.ready]` (with `ray_query=` and `water_rt=`), `[fpkit.frame]` (first four, then every 30th),
//! `[fpkit.closed] frames=N`; `[fpkit.alive]` every 5 s from a watch thread
//! (stage, frames, heap asked for); `[fpkit.load]` at frame 60 (what the start did, and when); `[fpkit.late]` compares the age of the mouse sample
//! a frame began with and of the one the GPU took last (`--late-test`: without a mouse,
//! `--env FP_LATE_LOOK=0`: late look off); on failure `[fpkit.panic]`, `[fpkit.oom]`,
//! `[fpkit.novulkan]` or `[fpkit.error]`.
/// The six calls Mesa NVK's archive makes into the program (GPU service
/// ring, yield, windows), shared with every Mesa program on SexOS.
#[cfg(feature = "nvk")]
#[path = "../../../ports/mesa/service/nvk_platform.rs"]
mod nvk_platform;
#[cfg(feature = "nvk")]
mod late;

use foreplay_showcase::play::host::{HostSession, Key, Mouse};
use sex_libc as _;
use sex_std::sex_app::{sound::Sound, Event};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::time::{Duration, Instant};

/// One serial line, tagged so `hw fernbank` finds it.
fn log(line: &str) {
    sex_std::record(&format!("{line} app=fernbank"));
}

/// How fast this core is right now: 40 pieces of 100,000 steps that each wait for the one
/// before (one core cycle a step), timed in TSC cycles. The quickest piece gives the clock,
/// the sum over the quickest says how much of the time others had this core. Takes a
/// millisecond or two, so it is only asked for with `--env FP_GPU_TIMES=1`.
fn core_speed() -> String {
    let tsc = || unsafe { core::arch::x86_64::_rdtsc() };
    let core_at = |i: u32| sex_pdx::mesh_stats::core(i).map_or(0, |c| c.running);
    let (mut best, mut worst, all) = (u64::MAX, 0, tsc());
    for _ in 0..40 {
        let from = tsc();
        // SAFETY: only counts down a register.
        unsafe { core::arch::asm!("2:", "dec {n}", "jnz 2b", n = inout(reg) 100_000u64 => _, options(nomem, nostack)) };
        let took = tsc() - from;
        (best, worst) = (best.min(took), worst.max(took));
    }
    let all = tsc() - all;
    let busy: Vec<String> = (0..16).map(|i| core_at(i).to_string()).collect();
    format!("[fpkit.core] best={best} worst={worst} all={all} cores={}", busy.join(","))
}

/// Where the run is, for the watch thread: an index into `STAGES`.
static STAGE: AtomicUsize = AtomicUsize::new(0);
const STAGES: [&str; 6] = ["start", "nvk", "window", "engine-load", "playing", "closing"];
static FRAMES: AtomicU64 = AtomicU64::new(0);
/// Bytes the program holds from its heap right now (by this allocator).
static HEAP_BYTES: AtomicUsize = AtomicUsize::new(0);

fn stage(i: usize) {
    STAGE.store(i, Relaxed);
    log(&format!("[fpkit.stage] {} heap_mb={}", STAGES[i], HEAP_BYTES.load(Relaxed) >> 20));
}

/// The system heap, counting bytes and naming a refused allocation on the
/// serial record (std aborts after it with only a console message).
struct Counted;
unsafe impl GlobalAlloc for Counted {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(l) };
        self.note(p, l.size());
        p
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        let p = unsafe { System.alloc_zeroed(l) };
        self.note(p, l.size());
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        HEAP_BYTES.fetch_sub(l.size(), Relaxed);
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, new: usize) -> *mut u8 {
        let q = unsafe { System.realloc(p, l, new) };
        if q.is_null() {
            self.note(q, new);
        } else {
            HEAP_BYTES.fetch_sub(l.size(), Relaxed);
            HEAP_BYTES.fetch_add(new, Relaxed);
        }
        q
    }
}
impl Counted {
    fn note(&self, p: *mut u8, size: usize) {
        if p.is_null() {
            // Once only: recording may itself need the heap.
            static TOLD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if TOLD.swap(true, Relaxed) {
                return;
            }
            // No allocation here: a fixed buffer only.
            let mut buf = [0u8; 160];
            let mut w = std::io::Cursor::new(&mut buf[..]);
            let _ = std::io::Write::write_fmt(&mut w, format_args!(
                "[fpkit.oom] asked={size} held_mb={} stage={} app=fernbank",
                HEAP_BYTES.load(Relaxed) >> 20, STAGES[STAGE.load(Relaxed)]));
            let n = w.position() as usize;
            sex_std::record(std::str::from_utf8(&buf[..n]).unwrap_or("[fpkit.oom] app=fernbank"));
        } else {
            HEAP_BYTES.fetch_add(size, Relaxed);
        }
    }
}
#[global_allocator]
static ALLOC: Counted = Counted;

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
    let mut fixed_dt: Option<f64> = None;
    let mut no_copy = false;
    let mut pause = Duration::ZERO;
    let mut fullscreen = false;
    let mut late_test = false;
    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        match a.as_str() {
            "--fullscreen" => fullscreen = true,
            "--windowed" => fullscreen = false,
            // The camera swings by itself from samples made every millisecond, to measure
            // input age (`[fpkit.late]`) with nobody at the mouse.
            "--late-test" => late_test = true,
            // Plain (screen-space) water even where the GPU has ray queries.
            // SAFETY: still single-threaded here; the engine reads FP_RT later.
            "--no-rt" => unsafe { std::env::set_var("FP_RT", "0") },
            "--frames" => frames_limit = it.next().and_then(|v| v.parse().ok()),
            // `--fixed-dt S`: step the game by S seconds a frame instead of wall time
            // (0 = render only, no simulation ticks; 0.008333 = one 120 Hz tick).
            "--fixed-dt" => fixed_dt = it.next().and_then(|v| v.parse().ok()),
            // `--pause-ms N`: do nothing for N ms before every frame. If the GPU works meanwhile,
            // `wait_ms` in [fpkit.time] falls by as much.
            "--pause-ms" => pause = Duration::from_millis(it.next().and_then(|v| v.parse().ok()).unwrap_or(0)),
            // Still render, submit and wait, but don't copy the pixels out (black screen).
            "--no-readback-copy" => no_copy = true,
            // `--env KEY=VALUE` (repeatable): set an engine switch for this run, e.g.
            // GRASS_OFF=1, FP_NO_CROWD=1, FP_VISBUF=0, FP_NO_CLUSTER_CULL=1, GC_OFF=1,
            // to find which pass costs the GPU time on the x17.
            // SAFETY: still single-threaded here.
            "--env" => {
                if let Some((k, v)) = it.next().as_deref().and_then(|kv| kv.split_once('=')) {
                    unsafe { std::env::set_var(k, v) };
                    // Mesa's C code reads its own table (NVK_DEBUG), not Rust std's.
                    if let (Ok(k), Ok(v)) = (std::ffi::CString::new(k), std::ffi::CString::new(v)) {
                        unsafe { sex_libc::setenv(k.as_ptr(), v.as_ptr(), 1) };
                    }
                    log(&format!("[fpkit.env] {k}={v}"));
                }
            }
            _ => args.push(a),
        }
    }
    // What takes long to build (cliffs, cave, clusters) is kept in this program's own folder.
    if std::env::var_os("FP_CACHE_DIR").is_none() {
        // SAFETY: still single-threaded here.
        unsafe { std::env::set_var("FP_CACHE_DIR", "cache") };
    }
    if std::env::var_os("WGPU_PIPELINE_FILE").is_none() {
        // SAFETY: as above.
        unsafe { std::env::set_var("WGPU_PIPELINE_FILE", "cache/pipelines.bin") };
    }
    sex_std::name_window(b"Fernbank Island");
    log(&format!("[fpkit.start] args={:?} frames_limit={frames_limit:?}", args));
    // A panic aborts (panic = "abort") with its message only in the console:
    // put it on the serial record too.
    std::panic::set_hook(Box::new(|info| {
        // on one line: `hw fpkit` shows only the line with the tag
        let why = info.to_string().replace('\n', " ");
        log(&format!("[fpkit.panic] stage={} {why}", STAGES[STAGE.load(Relaxed)]));
    }));
    // A watch thread, so a long load or a hang still says where it is.
    let started = Instant::now();
    let _ = std::thread::Builder::new().name("fpkit-watch".into()).spawn(move || loop {
        std::thread::sleep(Duration::from_secs(5));
        log(&format!("[fpkit.alive] stage={} frames={} heap_mb={} t={}s",
            STAGES[STAGE.load(Relaxed)], FRAMES.load(Relaxed), HEAP_BYTES.load(Relaxed) >> 20,
            started.elapsed().as_secs()));
    });

    // A second one that looks often: when the picture stands still, it says which step the
    // frame is in and what every core runs. `late_ms` is how long this thread itself was
    // kept waiting beyond its sleep.
    let _ = std::thread::Builder::new().name("fpkit-freeze".into()).spawn(|| {
        use foreplay_showcase::steps;
        let mut seen = (0, (0, 0));
        let mut since = Instant::now();
        let mut said = 0u32;
        loop {
            let asleep = Instant::now();
            std::thread::sleep(Duration::from_millis(50));
            let late_ms = asleep.elapsed().as_millis().saturating_sub(50);
            let now = (FRAMES.load(Relaxed), steps::parts());
            if now != seen || now.0 == 0 {
                if said > 0 {
                    log(&format!("[fpkit.freeze] over n={} after {}ms", now.0, since.elapsed().as_millis()));
                }
                (seen, since, said) = (now, Instant::now(), 0);
                continue;
            }
            let still = since.elapsed().as_millis() as u32;
            if still >= 300 << said && said < 5 {
                said += 1;
                let cores: Vec<String> = (0..32)
                    .map_while(sex_pdx::mesh_stats::core)
                    .map(|c| c.running.to_string())
                    .collect();
                log(&format!("[fpkit.freeze] n={} still={still}ms step={} parts={:?} late_ms={late_ms} cores={}",
                    now.0, steps::now(), now.1, cores.join(",")));
            }
        }
    });

    if cfg!(not(feature = "nvk")) {
        log("[fpkit.novulkan] this build has no Vulkan driver (build with --features nvk)");
        show_message(&[
            "Fernbank Island",
            "This build has no Vulkan driver linked in.",
            "Build apps/fernbank-island with --features nvk (Mesa NVK for the RTX 3070).",
        ]);
        return;
    }

    #[cfg(feature = "nvk")]
    {
        stage(1);
        // What a Vulkan loader does first: agree the ICD interface version.
        unsafe extern "C" {
            fn vk_icdNegotiateLoaderICDInterfaceVersion(version: *mut u32) -> i32;
        }
        let mut v: u32 = 5;
        let r = unsafe { vk_icdNegotiateLoaderICDInterfaceVersion(&mut v) };
        log(&format!("[fpkit.nvk] icd interface v{v} result={r}"));
    }

    stage(2);
    let window = sex_std::window();
    if fullscreen {
        window.set_fullscreen(true);
    }
    let (w, h) = window.size();
    if !args.iter().any(|a| a == "--width") {
        args.extend(["--width".into(), w.max(320).to_string(), "--height".into(), h.max(180).to_string()]);
    }
    stage(3);
    let mut session = match HostSession::new(&args) {
        Ok(s) => s,
        Err(e) => {
            log(&format!("[fpkit.error] {e}"));
            show_message(&["Fernbank Island could not start:", &e]);
            return;
        }
    };
    session.set_skip_readback_copy(no_copy);
    let (sw, sh) = session.size();
    log(&format!("[fpkit.ready] {sw}x{sh} rate={} {}", session.sample_rate(), session.gpu_summary()));

    stage(4);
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
    // The GPU turns each frame to the newest mouse sample (ports/mesa/winsys/sexos_nvk_late.h).
    #[cfg(feature = "nvk")]
    let mut late = late::Late::start(&mut session, late_test);
    #[cfg(not(feature = "nvk"))]
    let _ = late_test;
    // time outside session/blit/show, from the previous frame: window events, audio mix
    let (mut events_ms, mut audio_ms) = (0.0f64, 0.0f64);
    'run: loop {
        let te = Instant::now();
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
        #[cfg(feature = "nvk")]
        late.begin(&mut session, last_pointer);
        let now = Instant::now();
        events_ms = (now - te).as_secs_f64() * 1000.0;
        let dt = now.duration_since(last).as_secs_f64();
        last = now;
        let (fw, fh) = session.size();
        // Where the frame goes: game step + render + readback (session.frame), copy
        // into the window page (blit), hand the page to the compositor (show).
        if !pause.is_zero() {
            std::thread::sleep(pause);
        }
        let t0 = Instant::now();
        let t_before = session.time();
        session.frame(fixed_dt.unwrap_or(dt));
        let img = session.image();
        let t1 = Instant::now();
        let page = window.frame(fw as usize, fh as usize);
        blit(img.as_raw(), page);
        let t2 = Instant::now();
        window.show_frame(fw as usize, fh as usize);
        let t3 = Instant::now();
        #[cfg(feature = "nvk")]
        if let Some(line) = late.shown(&session) {
            log(&line);
        }
        n += 1;
        FRAMES.store(n, Relaxed);
        if n <= 4 || dt > 0.5 || n % 30 == 0 || (n <= 120 && n % 10 == 0) {
            let ticks = ((session.time() - t_before) * 120.0).round() as u32;
            log(&format!(
                "[fpkit.frame] n={n} t={:.2} {:.1}ms ticks={ticks} session_ms={:.1} blit_ms={:.1} show_ms={:.1} events_ms={events_ms:.1} audio_ms={audio_ms:.1}",
                session.time(),
                dt * 1000.0,
                (t1 - t0).as_secs_f64() * 1000.0,
                (t2 - t1).as_secs_f64() * 1000.0,
                (t3 - t2).as_secs_f64() * 1000.0,
            ));
            // the renderer's split, on its own line (long lines get cut in the log)
            log(&format!("[fpkit.time] n={n} {}", session.timing()));
            log(&format!("[fpkit.gpu] n={n} {}", session.gpu_times()));
            if std::env::var_os("FP_GPU_TIMES").is_some() {
                log(&format!("{} n={n}", core_speed()));
            }
        }
        // memory on the card by name; making the list takes a moment
        if n % 240 == 0 {
            log(&format!("[fpkit.vram] n={n} {}", session.gpu_memory(12)));
        }
        // the log may have rolled past the start by now, so what it did comes again here, and later
        // what the game builds while it runs
        if n >= 60 && n % 60 == 0 {
            for line in foreplay_showcase::load_log::take().iter().filter(|l| !l.contains("[riviera]")) {
                log(&format!("[fpkit.load] {line}"));
            }
        }
        let ta = Instant::now();
        if let Some(s) = sound.as_mut() {
            let want = s.room().min(mix.len());
            let got = session.audio(&mut mix[..want]);
            pcm.clear();
            pcm.extend(mix[..got].iter().map(|f| [(f[0].clamp(-1.0, 1.0) * 32767.0) as i16, (f[1].clamp(-1.0, 1.0) * 32767.0) as i16]));
            s.write(&pcm);
        }
        audio_ms = ta.elapsed().as_secs_f64() * 1000.0;
        if frames_limit.is_some_and(|l| n >= l) {
            break;
        }
    }
    stage(5);
    log(&format!("[fpkit.closed] frames={n} t={:.2}", session.time()));
}
