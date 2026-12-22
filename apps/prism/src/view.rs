// SPDX-License-Identifier: GPL-3.0-only
//! One window, one page: the loop that carries events in and pixels out.
use crate::{engine as e, keep::Keep, keys, net::Net};
use core::ffi::{c_char, c_int, c_void, CStr};
use sex_app::Event;
use sex_pdx::app_pointer::{Kind, Pointer};
use std::ffi::CString;
use std::time::Instant;

const START_PAGE: &str = include_str!("start.html");
/// `run prism about:check`: a page whose script answers a typed key in the title, for the
/// gate (scripts/prism_gate.py) and for a first look on new hardware.
const CHECK_PAGE: &str = "<!doctype html><meta charset=utf-8><title>check</title><style>body{font:20px sans-serif;margin:40px}input{font:inherit;padding:8px;width:20em}#sq{width:60px;height:60px;background:#f0f;margin-top:20px}</style><p>Type here: the title follows.</p><input id=i autofocus><div id=sq></div><script>var i=document.getElementById('i');i.focus();i.addEventListener('input',function(){document.title='typed '+i.value});document.addEventListener('keydown',function(e){if(e.key==='F2')document.title='key '+e.code+' '+e.keyCode});document.title='check '+(6*7)+' '+document.querySelectorAll('input').length</script>";

/// What the engine told us since the loop last looked. The engine calls back on the
/// thread that runs the loop, inside calls the loop makes, so plain fields serve.
#[derive(Default)]
struct Told {
    dirty: bool,
    title: Option<String>,
    address: Option<String>,
    loading: Option<(bool, i32)>,
    failed: Option<(String, i32, String)>,
    open: Vec<String>,
    console: u32,
}

fn told<'a>(context: *mut c_void) -> &'a mut Told { unsafe { &mut *(context as *mut Told) } }
fn text(p: *const c_char) -> String { if p.is_null() { String::new() } else { unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned() } }

extern "C" fn needs_paint(c: *mut c_void, _x: c_int, _y: c_int, _w: c_int, _h: c_int) { told(c).dirty = true; }
extern "C" fn title(c: *mut c_void, t: *const c_char) { told(c).title = Some(text(t)); }
extern "C" fn address(c: *mut c_void, u: *const c_char) { told(c).address = Some(text(u)); }
extern "C" fn loading(c: *mut c_void, on: c_int, percent: c_int) { told(c).loading = Some((on != 0, percent)); }
extern "C" fn failed(c: *mut c_void, u: *const c_char, code: c_int, m: *const c_char) { told(c).failed = Some((text(u), code, text(m))); }
extern "C" fn open(c: *mut c_void, u: *const c_char) { told(c).open.push(text(u)); }
extern "C" fn console(c: *mut c_void, level: c_int, m: *const c_char, source: *const c_char, line: c_int) {
    // The first lines of a page's console go to the system log: enough to see why a page
    // is blank, not enough to flood it.
    let t = told(c);
    t.console += 1;
    if t.console <= 40 { sex_std::record(&format!("[prism.console] level={level} line={line} source={} {}", text(source), text(m))); }
}

fn c(s: &str) -> CString { CString::new(s.replace('\0', "")).unwrap_or_default() }

/// HTML for a load that failed: the address, what went wrong, in the page area itself.
fn failure_page(url: &str, code: i32, message: &str) -> String {
    let esc = |s: &str| s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;");
    format!(
        "<!doctype html><meta charset=utf-8><title>Page not loaded</title><style>body{{font:16px sans-serif;margin:12vh auto;max-width:34em;padding:0 2em;color:#222}}h1{{font-size:22px}}code{{background:#eee;padding:2px 5px;border-radius:4px;word-break:break-all}}p.s{{color:#777;font-size:13px}}</style><h1>This page could not be loaded</h1><p><code>{}</code></p><p>{}</p><p class=s>Code {code}</p>",
        esc(url), esc(if message.is_empty() { "The address did not answer." } else { message })
    )
}

fn modifiers(shift: bool, control: bool, alt: bool) -> c_int {
    (if shift { e::SHIFT } else { 0 }) | (if control { e::CONTROL } else { 0 }) | (if alt { e::ALT } else { 0 })
}

pub fn run(start: Option<String>) {
    // The network host reaches the window too (a page's synchronous request runs the
    // network from inside the engine), so the loop holds it by pointer and borrows it
    // afresh for each use.
    let window_at: *mut sex_app::Window = sex_std::window();
    macro_rules! window { () => { unsafe { &mut *window_at } } }
    window!().title(b"Prism");
    // Tab, F-keys and friends belong to the page while it has focus.
    window!().want_keys(sex_pdx::app_key::DESKTOP_KEYS);
    let (mut width, mut height) = window!().size();
    let (target, task) = sex_std::identity();

    // Before the first view: the engine asks for an origin's storage the first time a
    // page touches it.
    let mut keep = Keep::install(window_at);
    // Until the window knows its screen: the window's own size, never smaller than a laptop's.
    crate::desk::install(window_at, (width.max(1920), height.max(1080)));
    let mut told_box = Box::new(Told::default());
    let context = &mut *told_box as *mut Told as *mut c_void;
    let view = unsafe {
        e::sexos_web_initialize();
        let mut faces = 0;
        // The desktop's own typefaces, from memory (sex-font): Geist for text, Geist Mono
        // and JetBrains Mono for code, Noto for the scripts and symbols Geist lacks.
        for font in [
            sex_font::GEIST_SANS, sex_font::GEIST_SANS_BOLD, sex_font::GEIST_SANS_ITALIC, sex_font::GEIST_SANS_BOLD_ITALIC,
            sex_font::GEIST_SANS_MEDIUM, sex_font::GEIST_SANS_SEMIBOLD,
            sex_font::GEIST_MONO, sex_font::GEIST_MONO_BOLD, sex_font::GEIST_MONO_ITALIC, sex_font::GEIST_MONO_BOLD_ITALIC,
            sex_font::JETBRAINS_MONO, sex_font::JETBRAINS_MONO_BOLD,
            sex_font::fallback::NOTO_SYMBOLS, sex_font::fallback::NOTO_CJK, sex_font::fallback::NOTO_ARABIC,
            sex_font::fallback::NOTO_HEBREW, sex_font::fallback::NOTO_DEVANAGARI, sex_font::fallback::NOTO_THAI,
        ] {
            faces += e::sexos_web_add_font(font.as_ptr(), font.len());
        }
        let view = e::sexos_web_view_create(width as c_int, height as c_int);
        let mut host = e::sexos_web_view_host::empty();
        host.context = context;
        host.needs_paint = Some(needs_paint);
        host.title = Some(title);
        host.address = Some(address);
        host.loading = Some(loading);
        host.failed = Some(failed);
        host.open = Some(open);
        host.console = Some(console);
        e::sexos_web_view_set_host(view, &host);
        e::sexos_web_view_set_focused(view, 1);
        sex_std::record(&format!("[prism.ready] target={target} task={task} fonts={faces} size={width}x{height}"));
        view
    };

    let load_html = |html: &str, base: &str| unsafe { e::sexos_web_view_load_html(view, html.as_ptr() as *const c_char, html.len(), c(base).as_ptr()) };
    let load_url = |url: &str| unsafe { e::sexos_web_view_load_url(view, c(url).as_ptr()) };
    match start.as_deref() {
        Some("about:check") => load_html(CHECK_PAGE, "about:check"),
        Some(url) if !url.is_empty() && url != "about:start" => load_url(url),
        _ => load_html(START_PAGE, "about:start"),
    }

    let mut net = Net::install(window_at);
    if let Some(text) = keep.cookies() { net.load_cookies(&text); }
    let mut cookies_checked = Instant::now();
    let mut frames = 0u64;
    let mut titles = 0u32;
    let mut was_loading = false;
    let (mut last_click, mut clicks, mut click_at) = (Instant::now(), 0, (0i32, 0i32));
    let mut pointer = (0i32, 0i32);
    told_box.dirty = true;
    let mut net_busy = false;
    'run: loop {
        // Up to 8 ms for the first event, then whatever else is already waiting: a burst
        // of pointer moves is handled before one paint, not one paint each.
        // While replies are arriving the loop turns every millisecond.
        let mut event = window!().next_within(if net_busy { 1 } else { 8 });
        let mut handled = 0;
        while let Some(ev) = event {
            match ev {
                Event::Close => break 'run,
                Event::Resize { width: w, height: h } => {
                    (width, height) = (w, h);
                    unsafe { e::sexos_web_view_resize(view, w as c_int, h as c_int) };
                    told_box.dirty = true;
                }
                Event::Key(k) | Event::KeyUp(k) => {
                    let down = matches!(ev, Event::Key(_));
                    let (vk, code, named) = keys::names(k.code);
                    let m = modifiers(k.shift, k.control, k.alt);
                    // The view's own keys, until Kaleidoscope's bar drives it.
                    let own = down && match (vk, k.control, k.alt) {
                        (0x25, false, true) => { unsafe { e::sexos_web_view_go(view, -1) }; true }
                        (0x27, false, true) => { unsafe { e::sexos_web_view_go(view, 1) }; true }
                        (0x52, true, false) | (0x74, false, false) => { unsafe { e::sexos_web_view_reload(view) }; true }
                        (0x1b, false, false) if was_loading => { unsafe { e::sexos_web_view_stop(view) }; true }
                        _ => false,
                    };
                    if !own {
                        let typed = if down && named.is_empty() { k.char().map(String::from).unwrap_or_default() } else { String::new() };
                        let key = if named.is_empty() { k.char().map(String::from).unwrap_or_else(|| "Unidentified".into()) } else { named.to_string() };
                        unsafe { e::sexos_web_view_key(view, down as c_int, vk, c(&key).as_ptr(), c(code).as_ptr(), c(&typed).as_ptr(), m, 0) };
                    }
                }
                Event::Pointer(Pointer { x, y, buttons, kind, mods }) => {
                    let (x, y) = (x as i32, y as i32);
                    let m = mods as c_int; // SHIFT 1, CONTROL 2, ALT 4 on both sides
                    match kind {
                        Kind::Move => {
                            pointer = (x, y);
                            let held = if buttons & 1 != 0 { 0 } else if buttons & 4 != 0 { 1 } else if buttons & 2 != 0 { 2 } else { e::BUTTON_NONE };
                            unsafe { e::sexos_web_view_mouse_move(view, x, y, held, m) };
                        }
                        Kind::Down { button } => {
                            // Presses close in time and place count up: double and triple clicks.
                            let near = (x - click_at.0).abs() <= 4 && (y - click_at.1).abs() <= 4;
                            clicks = if near && last_click.elapsed().as_millis() < 450 { clicks + 1 } else { 1 };
                            (last_click, click_at) = (Instant::now(), (x, y));
                            unsafe { e::sexos_web_view_mouse_button(view, x, y, button as c_int, 1, clicks, m) };
                        }
                        Kind::Up { button } => unsafe { e::sexos_web_view_mouse_button(view, x, y, button as c_int, 0, clicks.max(1), m) },
                        // One step of the wheel is three lines of text.
                        Kind::Wheel { steps } => { unsafe { e::sexos_web_view_wheel(view, pointer.0, pointer.1, 0.0, steps as f32 * 57.0, m) }; }
                        Kind::Leave => unsafe { e::sexos_web_view_mouse_move(view, -1, -1, e::BUTTON_NONE, m) },
                    }
                }
                Event::Hidden(_) => unsafe { e::sexos_web_view_set_focused(view, 0) },
                Event::Shown => { unsafe { e::sexos_web_view_set_focused(view, 1) }; told_box.dirty = true; }
                _ => {}
            }
            handled += 1;
            event = if handled < 64 { window!().poll() } else { None };
        }

        // The network: start what the engine asked for, hand over what arrived. Again at
        // once while bytes keep coming, so a fast connection is not held to the loop's pace.
        for _ in 0..16 {
            net_busy = net.step(window!());
            if !net.take_moved() { break; }
        }
        unsafe { e::sexos_web_pump() };
        // Cookies that changed go to Files, at most every two seconds.
        if cookies_checked.elapsed().as_millis() >= 2000 {
            cookies_checked = Instant::now();
            if let Some(text) = net.cookies_to_save() { keep.save_cookies(&text); }
        }

        if let Some(t) = told_box.title.take() {
            titles += 1;
            if titles <= 50 { sex_std::record(&format!("[prism.title] {t}")); }
            let shown = if t.is_empty() { "Prism".to_string() } else { format!("{t} - Prism") };
            window!().title(shown.as_bytes());
        }
        if let Some((url, code, message)) = told_box.failed.take() {
            sex_std::record(&format!("[prism.failed] code={code} url={url} message={message}"));
            load_html(&failure_page(&url, code, &message), &url);
        }
        // A page asking for a new window gets its address in this one, for now.
        if let Some(url) = told_box.open.pop() { told_box.open.clear(); load_url(&url); }
        if let Some((on, _percent)) = told_box.loading.take() {
            if was_loading && !on {
                let mut title = [0u8; 256];
                let mut url = [0u8; 1024];
                unsafe {
                    e::sexos_web_view_title(view, title.as_mut_ptr() as *mut c_char, title.len());
                    e::sexos_web_view_url(view, url.as_mut_ptr() as *mut c_char, url.len());
                }
                let (asked, failed) = net.counts();
                sex_std::record(&format!("[prism.loaded] title={:?} url={} requests={asked} failed={failed}", text(title.as_ptr() as *const c_char), text(url.as_ptr() as *const c_char)));
                told_box.dirty = true;
            }
            was_loading = on;
        }

        if told_box.dirty && width > 0 && height > 0 {
            told_box.dirty = false;
            let began = Instant::now();
            let pixels = window!().frame(width, height);
            if pixels.len() >= width * height {
                let painted = unsafe { e::sexos_web_view_paint(view, pixels.as_mut_ptr() as *mut u8, width as c_int, height as c_int, (width * 4) as c_int) };
                if painted != 0 {
                    frames += 1;
                    if frames <= 3 || frames % 300 == 0 {
                        let ink = pixels[..width * height].iter().filter(|&&p| p & 0xff_ffff != 0xff_ffff).count();
                        sex_std::record(&format!("[prism.frame] n={frames} ink={ink} ms={}", began.elapsed().as_millis()));
                    }
                    window!().show_pixels(width, height);
                }
            }
        }
    }
    if let Some(text) = net.cookies_to_save() { keep.save_cookies(&text); }
    unsafe { e::sexos_web_view_destroy(view) };
    sex_std::record(&format!("[prism.closed] kept={}", keep.writes));
}
