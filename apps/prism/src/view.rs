// SPDX-License-Identifier: GPL-3.0-only
//! One window: a toolbar on top and the page under it, both drawn by the engine. The
//! toolbar is a small page of Prism's own (bar.html); the loop carries events in to
//! whichever of the two they belong to, and pixels out.
use crate::{engine as e, keep::Keep, keys, media::Media, net::Net};
use core::ffi::{c_char, c_int, c_void, CStr};
use sex_app::Event;
use sex_pdx::app_pointer::{Kind, Pointer};
use std::ffi::CString;
use std::time::Instant;

const START_PAGE: &str = include_str!("start.html");
const BAR_PAGE: &str = include_str!("bar.html");
/// The toolbar's height, in pixels.
const BAR: usize = 44;
/// `run prism about:check`: a page whose script answers a typed key in the title, for the
/// gate (scripts/prism_gate.py) and for a first look on new hardware.
const CHECK_PAGE: &str = "<!doctype html><meta charset=utf-8><title>check</title><style>body{font:20px sans-serif;margin:40px}input{font:inherit;padding:8px;width:20em}#sq{width:60px;height:60px;background:#f0f;margin-top:20px}</style><p>Type here: the title follows.</p><input id=i autofocus><div id=sq></div><script>var i=document.getElementById('i');i.focus();i.addEventListener('input',function(){document.title='typed '+i.value});document.addEventListener('keydown',function(e){if(e.key==='F2')document.title='key '+e.code+' '+e.keyCode});document.title='check '+(6*7)+' '+document.querySelectorAll('input').length</script>";

/// What a view told us since the loop last looked. The engine calls back on the thread
/// that runs the loop, inside calls the loop makes, so plain fields serve.
#[derive(Default)]
struct Told {
    dirty: bool,
    title: Option<String>,
    address: Option<String>,
    loading: Option<(bool, i32)>,
    /// A load began since the window last looked: a page given as text starts and ends
    /// inside one turn of the engine, and only the end would be seen.
    began: bool,
    failed: Option<(String, i32, String)>,
    open: Vec<String>,
    console: u32,
    /// The toolbar's words to the window (its console lines that begin "prism:").
    said: Vec<String>,
}

fn told<'a>(context: *mut c_void) -> &'a mut Told { unsafe { &mut *(context as *mut Told) } }
fn text(p: *const c_char) -> String { if p.is_null() { String::new() } else { unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned() } }

extern "C" fn needs_paint(c: *mut c_void, _x: c_int, _y: c_int, _w: c_int, _h: c_int) { told(c).dirty = true; }
extern "C" fn title(c: *mut c_void, t: *const c_char) { told(c).title = Some(text(t)); }
extern "C" fn address(c: *mut c_void, u: *const c_char) { told(c).address = Some(text(u)); }
extern "C" fn loading(c: *mut c_void, on: c_int, percent: c_int) { let t = told(c); t.began |= on != 0; t.loading = Some((on != 0, percent)); }
extern "C" fn failed(c: *mut c_void, u: *const c_char, code: c_int, m: *const c_char) { told(c).failed = Some((text(u), code, text(m))); }
extern "C" fn open(c: *mut c_void, u: *const c_char) { told(c).open.push(text(u)); }
extern "C" fn console(c: *mut c_void, level: c_int, m: *const c_char, source: *const c_char, line: c_int) {
    // The first lines of a page's console go to the system log: enough to see why a page
    // is blank, not enough to flood it.
    let t = told(c);
    t.console += 1;
    if t.console <= 40 { sex_std::record(&format!("[prism.console] level={level} line={line} source={} {}", text(source), text(m))); }
}
/// Only the toolbar's view has this one: a web page's console can say nothing to the window.
extern "C" fn bar_console(c: *mut c_void, _level: c_int, m: *const c_char, _source: *const c_char, _line: c_int) {
    let m = text(m);
    match m.strip_prefix("prism:") {
        Some(word) => told(c).said.push(word.to_string()),
        None => sex_std::record(&format!("[prism.bar] {m}")),
    }
}

fn c(s: &str) -> CString { CString::new(s.replace('\0', "")).unwrap_or_default() }

/// A string as a script literal.
fn quoted(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""), '\\' => out.push_str("\\\\"), '\n' => out.push_str("\\n"), '\r' => out.push_str("\\r"),
            '<' => out.push_str("\\x3c"), '\u{2028}' => out.push_str("\\u2028"), '\u{2029}' => out.push_str("\\u2029"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\x{:02x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// What was typed into the address field, as an address: one as it stands, a host name
/// with https in front, anything else as a search.
pub fn address_for(typed: &str) -> String {
    let t = typed.trim();
    let has_scheme = t.split_once(':').is_some_and(|(s, rest)| {
        !s.is_empty() && s.bytes().all(|b| b.is_ascii_alphanumeric() || b"+.-".contains(&b)) && s.as_bytes()[0].is_ascii_alphabetic()
            && (rest.starts_with("//") || matches!(s, "about" | "data" | "javascript" | "blob" | "file"))
    });
    if has_scheme { return t.to_string(); }
    let host = t.split(['/', '?', '#']).next().unwrap_or("");
    let host_only = host.rsplit_once(':').map_or(host, |(h, port)| if port.bytes().all(|b| b.is_ascii_digit()) { h } else { host });
    let looks_like_host = !t.contains(' ') && (host_only == "localhost" || (host_only.contains('.') && !host_only.starts_with('.') && !host_only.ends_with('.')));
    if looks_like_host { return format!("https://{t}"); }
    let mut q = String::new();
    for b in t.bytes() {
        if b.is_ascii_alphanumeric() || b"-_.~".contains(&b) { q.push(b as char) } else if b == b' ' { q.push('+') } else { q.push_str(&format!("%{b:02X}")) }
    }
    format!("https://duckduckgo.com/?q={q}")
}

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

#[derive(Clone, Copy, PartialEq, Eq)]
enum Part { Bar, Page }

/// One of the window's two views and what it told the loop.
struct Side { view: *mut e::sexos_web_view, told: Box<Told> }

impl Side {
    fn new(width: usize, height: usize, toolbar: bool) -> Side {
        let mut told = Box::new(Told::default());
        let view = unsafe { e::sexos_web_view_create(width.max(1) as c_int, height.max(1) as c_int) };
        let mut host = e::sexos_web_view_host::empty();
        host.context = &mut *told as *mut Told as *mut c_void;
        host.needs_paint = Some(needs_paint);
        if toolbar {
            host.console = Some(bar_console);
        } else {
            host.title = Some(title);
            host.address = Some(address);
            host.loading = Some(loading);
            host.failed = Some(failed);
            host.open = Some(open);
            host.console = Some(console);
        }
        unsafe { e::sexos_web_view_set_host(view, &host) };
        told.dirty = true;
        Side { view, told }
    }
    fn load_html(&self, html: &str, base: &str) { unsafe { e::sexos_web_view_load_html(self.view, html.as_ptr() as *const c_char, html.len(), c(base).as_ptr()) } }
    fn load_url(&self, url: &str) { unsafe { e::sexos_web_view_load_url(self.view, c(url).as_ptr()) } }
    fn run(&self, script: &str) { unsafe { e::sexos_web_view_run_script(self.view, script.as_ptr() as *const c_char, script.len()) } }
    fn focus(&self, on: bool) { unsafe { e::sexos_web_view_set_focused(self.view, on as c_int) } }
    fn can_go(&self, steps: c_int) -> bool { unsafe { e::sexos_web_view_can_go(self.view, steps) != 0 } }
    fn go(&self, steps: c_int) { unsafe { e::sexos_web_view_go(self.view, steps) } }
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
    let faces = unsafe {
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
        faces
    };
    let mut net = Net::install(window_at);
    let mut media = Media::install(window_at);
    if let Some(text) = keep.cookies() { net.load_cookies(&text); }
    let mut cookies_checked = Instant::now();

    let mut bar = Side::new(width, BAR, true);
    let mut page = Side::new(width, height.saturating_sub(BAR), false);
    bar.load_html(BAR_PAGE, "about:prism-bar");
    let mut focus = Part::Page;
    page.focus(true);
    sex_std::record(&format!("[prism.ready] target={target} task={task} fonts={faces} size={width}x{height}"));

    let visit = |page: &Side, typed: &str| match typed.trim() {
        "about:check" => page.load_html(CHECK_PAGE, "about:check"),
        "" | "about:start" => page.load_html(START_PAGE, "about:start"),
        other => page.load_url(&address_for(other)),
    };
    visit(&page, start.as_deref().unwrap_or(""));

    let mut frames = 0u64;
    let mut titles = 0u32;
    let mut was_loading = false;
    let mut bar_ready = false;
    let (mut shown_address, mut shown_loading) = (String::new(), (false, 0));
    let (mut last_click, mut clicks, mut click_at) = (Instant::now(), 0, (0i32, 0i32));
    let mut pointer = (0i32, 0i32);
    // The view a held button belongs to: a drag that began in the page stays the page's.
    let mut held: Option<Part> = None;
    let mut net_busy = false;
    'run: loop {
        // Up to 8 ms for the first event, then whatever else is already waiting: a burst
        // of pointer moves is handled before one paint, not one paint each. While replies
        // are arriving the loop turns every millisecond.
        let mut event = window!().next_within(if net_busy { 1 } else { 8 });
        let mut handled = 0;
        while let Some(ev) = event {
            match ev {
                Event::Close => break 'run,
                Event::Resize { width: w, height: h } => {
                    (width, height) = (w, h);
                    unsafe {
                        e::sexos_web_view_resize(bar.view, w.max(1) as c_int, BAR as c_int);
                        e::sexos_web_view_resize(page.view, w.max(1) as c_int, h.saturating_sub(BAR).max(1) as c_int);
                    }
                    (bar.told.dirty, page.told.dirty) = (true, true);
                }
                Event::Key(k) | Event::KeyUp(k) => {
                    let down = matches!(ev, Event::Key(_));
                    let (vk, code, named) = keys::names(k.code);
                    let m = modifiers(k.shift, k.control, k.alt);
                    // The window's own keys.
                    let own = down && match (vk, k.control, k.alt) {
                        (0x25, false, true) => { page.go(-1); true }
                        (0x27, false, true) => { page.go(1); true }
                        (0x52, true, false) | (0x74, false, false) => { unsafe { e::sexos_web_view_reload(page.view) }; true }
                        (0x4c, true, false) | (0x75, false, false) => {
                            focus = Part::Bar; page.focus(false); bar.focus(true); bar.run("focusAddress()"); true
                        }
                        (0x1b, false, false) if was_loading && focus == Part::Page => { unsafe { e::sexos_web_view_stop(page.view) }; true }
                        _ => false,
                    };
                    if !own {
                        let typed = if down && named.is_empty() { k.char().map(String::from).unwrap_or_default() } else { String::new() };
                        let key = if named.is_empty() { k.char().map(String::from).unwrap_or_else(|| "Unidentified".into()) } else { named.to_string() };
                        let to = if focus == Part::Bar { bar.view } else { page.view };
                        unsafe { e::sexos_web_view_key(to, down as c_int, vk, c(&key).as_ptr(), c(code).as_ptr(), c(&typed).as_ptr(), m, 0) };
                    }
                }
                Event::Pointer(Pointer { x, y, buttons, kind, mods }) => {
                    let (x, y) = (x as i32, y as i32);
                    let m = mods as c_int; // SHIFT 1, CONTROL 2, ALT 4 on both sides
                    let over = if (y as usize) < BAR && y >= 0 { Part::Bar } else { Part::Page };
                    let part = held.unwrap_or(over);
                    let (to, py) = if part == Part::Bar { (bar.view, y) } else { (page.view, y - BAR as i32) };
                    match kind {
                        Kind::Move => {
                            pointer = (x, y);
                            let button = if buttons & 1 != 0 { 0 } else if buttons & 4 != 0 { 1 } else if buttons & 2 != 0 { 2 } else { e::BUTTON_NONE };
                            // The view the pointer just left hears that it left.
                            if held.is_none() {
                                let other = if part == Part::Bar { page.view } else { bar.view };
                                unsafe { e::sexos_web_view_mouse_move(other, -1, -1, e::BUTTON_NONE, m) };
                            }
                            unsafe { e::sexos_web_view_mouse_move(to, x, py, button, m) };
                        }
                        Kind::Down { button } => {
                            held = Some(part);
                            if focus != part {
                                focus = part;
                                bar.focus(part == Part::Bar);
                                page.focus(part == Part::Page);
                                if part == Part::Page { bar.run("leaveAddress()"); }
                            }
                            // Presses close in time and place count up: double and triple clicks.
                            let near = (x - click_at.0).abs() <= 4 && (y - click_at.1).abs() <= 4;
                            clicks = if near && last_click.elapsed().as_millis() < 450 { clicks + 1 } else { 1 };
                            (last_click, click_at) = (Instant::now(), (x, y));
                            unsafe { e::sexos_web_view_mouse_button(to, x, py, button as c_int, 1, clicks, m) };
                        }
                        Kind::Up { button } => {
                            unsafe { e::sexos_web_view_mouse_button(to, x, py, button as c_int, 0, clicks.max(1), m) };
                            if buttons == 0 { held = None; }
                        }
                        // One step of the wheel is three lines of text.
                        Kind::Wheel { steps } => {
                            let (to, py) = if over == Part::Bar { (bar.view, pointer.1) } else { (page.view, pointer.1 - BAR as i32) };
                            unsafe { e::sexos_web_view_wheel(to, pointer.0, py, 0.0, steps as f32 * 57.0, m) };
                        }
                        Kind::Leave => unsafe {
                            e::sexos_web_view_mouse_move(bar.view, -1, -1, e::BUTTON_NONE, m);
                            e::sexos_web_view_mouse_move(page.view, -1, -1, e::BUTTON_NONE, m);
                        },
                    }
                }
                Event::Hidden(_) => { bar.focus(false); page.focus(false); }
                Event::Shown => {
                    bar.focus(focus == Part::Bar); page.focus(focus == Part::Page);
                    (bar.told.dirty, page.told.dirty) = (true, true);
                }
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
        // Streams a page plays: decode what is due, fetch what comes next.
        net_busy |= media.step(window!());
        unsafe { e::sexos_web_pump() };
        // Cookies that changed go to Files, at most every two seconds.
        if cookies_checked.elapsed().as_millis() >= 2000 {
            cookies_checked = Instant::now();
            if let Some(text) = net.cookies_to_save() { keep.save_cookies(&text); }
        }

        // What the toolbar asked for.
        for word in core::mem::take(&mut bar.told.said) {
            let to_page = |focus: &mut Part| { *focus = Part::Page; bar.focus(false); page.focus(true); };
            match word.split_once(' ').unwrap_or((&word, "")) {
                ("ready", _) => { bar_ready = true; shown_address.clear(); shown_loading = (false, -1); }
                ("go", typed) => { to_page(&mut focus); visit(&page, typed); }
                ("back", _) => page.go(-1),
                ("forward", _) => page.go(1),
                ("reload", _) => unsafe { e::sexos_web_view_reload(page.view) },
                ("stop", _) => unsafe { e::sexos_web_view_stop(page.view) },
                ("page", _) => to_page(&mut focus),
                _ => {}
            }
        }

        if let Some(t) = page.told.title.take() {
            titles += 1;
            if titles <= 50 { sex_std::record(&format!("[prism.title] {t}")); }
            let shown = if t.is_empty() { "Prism".to_string() } else { format!("{t} - Prism") };
            window!().title(shown.as_bytes());
        }
        if let Some((url, code, message)) = page.told.failed.take() {
            sex_std::record(&format!("[prism.failed] code={code} url={url} message={message}"));
            page.load_html(&failure_page(&url, code, &message), &url);
        }
        // A page asking for a new window gets its address in this one, for now.
        if let Some(url) = page.told.open.pop() { page.told.open.clear(); page.load_url(&url); }
        let mut now_address = page.told.address.take();
        if let Some((on, percent)) = page.told.loading.take() {
            let began = core::mem::take(&mut page.told.began);
            if (was_loading || began) && !on {
                let mut title = [0u8; 256];
                let mut url = [0u8; 1024];
                unsafe {
                    e::sexos_web_view_title(page.view, title.as_mut_ptr() as *mut c_char, title.len());
                    e::sexos_web_view_url(page.view, url.as_mut_ptr() as *mut c_char, url.len());
                }
                let (asked, failed) = net.counts();
                let url = text(url.as_ptr() as *const c_char);
                sex_std::record(&format!("[prism.loaded] title={:?} url={url} requests={asked} failed={failed}", text(title.as_ptr() as *const c_char)));
                now_address.get_or_insert(url);
                page.told.dirty = true;
            }
            was_loading = on;
            if bar_ready && shown_loading != (on, percent) {
                shown_loading = (on, percent);
                bar.run(&format!("setLoading({on},{percent});setNav({},{})", page.can_go(-1), page.can_go(1)));
            }
        }
        // The toolbar shows where the page is; Prism's own pages show an empty field.
        if let Some(a) = now_address {
            let a = if a.starts_with("about:") { String::new() } else { a };
            if bar_ready && a != shown_address {
                bar.run(&format!("setAddress({});setNav({},{})", quoted(&a), page.can_go(-1), page.can_go(1)));
                shown_address = a;
            }
        }

        if (bar.told.dirty || page.told.dirty) && width > 0 && height > BAR {
            (bar.told.dirty, page.told.dirty) = (false, false);
            let began = Instant::now();
            let pixels = window!().frame(width, height);
            if pixels.len() >= width * height {
                // The frame the window lends is not the last one shown: both parts are
                // painted every time, the toolbar into the top rows, the page under it.
                let (top, rest) = pixels.split_at_mut(width * BAR);
                let stride = (width * 4) as c_int;
                let painted = unsafe {
                    e::sexos_web_view_paint(bar.view, top.as_mut_ptr() as *mut u8, width as c_int, BAR as c_int, stride)
                        & e::sexos_web_view_paint(page.view, rest.as_mut_ptr() as *mut u8, width as c_int, (height - BAR) as c_int, stride)
                };
                if painted != 0 {
                    frames += 1;
                    if frames <= 3 || frames % 300 == 0 {
                        let ink = rest[..width * (height - BAR)].iter().filter(|&&p| p & 0xff_ffff != 0xff_ffff).count();
                        sex_std::record(&format!("[prism.frame] n={frames} ink={ink} ms={}", began.elapsed().as_millis()));
                    }
                    window!().show_pixels(width, height);
                } else {
                    (bar.told.dirty, page.told.dirty) = (true, true);
                }
            }
        }
    }
    if let Some(text) = net.cookies_to_save() { keep.save_cookies(&text); }
    net.close(window!());
    unsafe { e::sexos_web_view_destroy(page.view); e::sexos_web_view_destroy(bar.view); }
    let (hits, renewed, cached) = net.cache_counts();
    sex_std::record(&format!("[prism.closed] kept={} cache=hits:{hits},renewed:{renewed},kept:{cached}", keep.writes));
}

#[cfg(test)]
mod tests {
    use super::address_for;
    #[test]
    fn typed_addresses() {
        assert_eq!(address_for("example.org/a b"), "https://duckduckgo.com/?q=example.org%2Fa+b");
        assert_eq!(address_for("example.org/a"), "https://example.org/a");
        assert_eq!(address_for("http://10.0.2.2:8000/net/"), "http://10.0.2.2:8000/net/");
        assert_eq!(address_for("localhost:8080"), "https://localhost:8080");
        assert_eq!(address_for("rust microkernel"), "https://duckduckgo.com/?q=rust+microkernel");
        assert_eq!(address_for("about:check"), "about:check");
        assert_eq!(address_for("what is c++: a guide"), "https://duckduckgo.com/?q=what+is+c%2B%2B%3A+a+guide");
    }
}
