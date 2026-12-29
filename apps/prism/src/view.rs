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
const BAR: usize = 78;
/// More tabs than this and a new one is not opened: every tab is a live page.
const MOST_TABS: usize = 24;
/// `run prism about:check`: a page whose script answers a typed key in the title, for the
/// gate (scripts/prism_gate.py) and for a first look on new hardware.
const CHECK_PAGE: &str = "<!doctype html><meta charset=utf-8><title>check</title><style>body{font:20px sans-serif;margin:40px}input{font:inherit;padding:8px;width:20em}#sq{width:60px;height:60px;background:#f0f;margin-top:20px}</style><p>Type here: the title follows.</p><input id=i autofocus><div id=sq></div><script>var i=document.getElementById('i');i.focus();i.addEventListener('input',function(){document.title='typed '+i.value});document.addEventListener('keydown',function(e){if(e.key==='F2')document.title='key '+e.code+' '+e.keyCode});document.title='check '+(6*7)+' '+document.querySelectorAll('input').length</script>";

/// View-local accumulated dirty rectangle, clamped to view bounds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct DirtyRect {
    x: i32,
    y: i32,
    w: i32,
    h: i32,
}

impl DirtyRect {
    const EMPTY: Self = Self { x: 0, y: 0, w: 0, h: 0 };

    fn is_empty(&self) -> bool { self.w <= 0 || self.h <= 0 }
    fn clear(&mut self) { *self = Self::EMPTY; }

    fn mark_full(&mut self, max_w: i32, max_h: i32) {
        if max_w > 0 && max_h > 0 {
            *self = Self { x: 0, y: 0, w: max_w, h: max_h };
        } else {
            self.clear();
        }
    }

    fn is_full(&self, max_w: i32, max_h: i32) -> bool {
        max_w > 0 && max_h > 0 && self.x == 0 && self.y == 0 && self.w == max_w && self.h == max_h
    }

    fn clamped(&self, max_w: i32, max_h: i32) -> Self {
        let mut out = Self::EMPTY;
        if !self.is_empty() {
            out.union_clamped(self.x, self.y, self.w, self.h, max_w, max_h);
        }
        out
    }

    fn union_clamped(&mut self, x: i32, y: i32, w: i32, h: i32, max_w: i32, max_h: i32) {
        if w <= 0 || h <= 0 || max_w <= 0 || max_h <= 0 { return; }
        let x0 = (x as i64).clamp(0, max_w as i64) as i32;
        let y0 = (y as i64).clamp(0, max_h as i64) as i32;
        let x1 = (x as i64 + w as i64).clamp(0, max_w as i64) as i32;
        let y1 = (y as i64 + h as i64).clamp(0, max_h as i64) as i32;
        if x1 <= x0 || y1 <= y0 { return; }
        if self.is_empty() {
            *self = Self { x: x0, y: y0, w: x1 - x0, h: y1 - y0 };
        } else {
            let nx0 = self.x.min(x0);
            let ny0 = self.y.min(y0);
            let nx1 = (self.x + self.w).max(x1);
            let ny1 = (self.y + self.h).max(y1);
            *self = Self { x: nx0, y: ny0, w: nx1 - nx0, h: ny1 - ny0 };
        }
    }
}

/// What a view told us since the loop last looked. The engine calls back on the thread
/// that runs the loop, inside calls the loop makes, so plain fields serve.
#[derive(Default)]
struct Told {
    dirty: DirtyRect,
    bounds: (i32, i32),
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

extern "C" fn needs_paint(c: *mut c_void, x: c_int, y: c_int, w: c_int, h: c_int) {
    let t = told(c);
    let (bw, bh) = t.bounds;
    t.dirty.union_clamped(x as i32, y as i32, w as i32, h as i32, bw, bh);
}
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Part { Bar, Page }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PointerAction {
    Move { part: Part, x: i32, py: i32, button: i32, mods: i32 },
    Leave { part: Part, mods: i32 },
    Wheel { part: Part, x: i32, py: i32, steps: i32, mods: i32 },
}

/// Coalesces burst pointer moves and wheel ticks while preserving exact ordering before
/// discrete events and sending leave `(-1, -1)` only on real `Bar <-> Page` transitions.
#[derive(Default)]
struct PointerCoalescer {
    last_over: Option<Part>,
    pending_move: Option<(Part, i32, i32, i32, i32, bool)>,
    pending_wheel: Option<(Part, i32, i32, i32, i32)>,
}

impl PointerCoalescer {
    fn flush_move(&mut self, emit: &mut impl FnMut(PointerAction)) {
        if let Some((part, x, py, button, mods, is_held)) = self.pending_move.take() {
            if !is_held {
                if let Some(prev) = self.last_over {
                    if prev != part {
                        emit(PointerAction::Leave { part: prev, mods });
                    }
                }
            }
            emit(PointerAction::Move { part, x, py, button, mods });
            self.last_over = Some(part);
        }
    }

    fn flush_wheel(&mut self, emit: &mut impl FnMut(PointerAction)) {
        if let Some((part, x, py, steps, mods)) = self.pending_wheel.take() {
            if steps != 0 {
                emit(PointerAction::Wheel { part, x, py, steps, mods });
            }
        }
    }

    fn flush_all(&mut self, emit: &mut impl FnMut(PointerAction)) {
        self.flush_move(emit);
        self.flush_wheel(emit);
    }

    fn push_move(
        &mut self,
        part: Part,
        x: i32,
        py: i32,
        button: i32,
        mods: i32,
        is_held: bool,
        emit: &mut impl FnMut(PointerAction),
    ) {
        self.flush_wheel(emit);
        self.pending_move = Some((part, x, py, button, mods, is_held));
    }

    fn push_wheel(
        &mut self,
        part: Part,
        x: i32,
        py: i32,
        steps: i32,
        mods: i32,
        emit: &mut impl FnMut(PointerAction),
    ) {
        self.flush_move(emit);
        if let Some((wp, wx, wpy, ref mut wsteps, wm)) = self.pending_wheel {
            if wp == part && wx == x && wpy == py && wm == mods {
                *wsteps = wsteps.saturating_add(steps);
                return;
            }
        }
        self.flush_wheel(emit);
        self.pending_wheel = Some((part, x, py, steps, mods));
    }

    fn before_button(
        &mut self,
        part: Part,
        mods: i32,
        is_held: bool,
        emit: &mut impl FnMut(PointerAction),
    ) {
        self.flush_all(emit);
        if !is_held {
            if let Some(prev) = self.last_over {
                if prev != part {
                    emit(PointerAction::Leave { part: prev, mods });
                }
            }
        }
        self.last_over = Some(part);
    }

    fn on_leave(&mut self, mods: i32, emit: &mut impl FnMut(PointerAction)) {
        self.flush_wheel(emit);
        self.pending_move = None;
        if let Some(prev) = self.last_over.take() {
            emit(PointerAction::Leave { part: prev, mods });
        }
    }
}

/// One of the window's views (the toolbar, or a tab's page) and what it told the loop.
struct Side {
    view: *mut e::sexos_web_view,
    told: Box<Told>,
    /// A tab's own state: what its strip entry shows, and what the toolbar shows while
    /// the tab is the one in front.
    title: String,
    address: String,
    loading: (bool, i32),
    was_loading: bool,
}

impl Side {
    fn new(width: usize, height: usize, toolbar: bool) -> Side {
        let mut told = Box::new(Told::default());
        let (bw, bh) = (width.max(1) as i32, height.max(1) as i32);
        let view = unsafe { e::sexos_web_view_create(bw as c_int, bh as c_int) };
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
        told.bounds = (bw, bh);
        told.dirty.mark_full(bw, bh);
        Side { view, told, title: String::new(), address: String::new(), loading: (false, 0), was_loading: false }
    }
    fn mark_full_dirty(&mut self) {
        let (bw, bh) = self.told.bounds;
        self.told.dirty.mark_full(bw, bh);
    }
    fn resize(&mut self, width: usize, height: usize) {
        let (bw, bh) = (width.max(1) as i32, height.max(1) as i32);
        self.told.bounds = (bw, bh);
        unsafe { e::sexos_web_view_resize(self.view, bw as c_int, bh as c_int) };
        self.told.dirty.mark_full(bw, bh);
    }
    fn load_html(&self, html: &str, base: &str) { unsafe { e::sexos_web_view_load_html(self.view, html.as_ptr() as *const c_char, html.len(), c(base).as_ptr()) } }
    fn load_url(&self, url: &str) { unsafe { e::sexos_web_view_load_url(self.view, c(url).as_ptr()) } }
    fn run(&self, script: &str) { unsafe { e::sexos_web_view_run_script(self.view, script.as_ptr() as *const c_char, script.len()) } }
    fn focus(&self, on: bool) { unsafe { e::sexos_web_view_set_focused(self.view, on as c_int) } }
    fn set_visible(&self, on: bool) { unsafe { e::sexos_web_view_set_visible(self.view, on as c_int) } }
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
    // The tabs: each a page of its own. `cur` is the one in front.
    let mut tabs = vec![Side::new(width, height.saturating_sub(BAR), false)];
    let mut cur = 0usize;
    let mut strip_stale = true;
    bar.load_html(BAR_PAGE, "about:prism-bar");
    let mut focus = Part::Page;
    tabs[cur].focus(true);
    sex_std::record(&format!("[prism.ready] target={target} task={task} fonts={faces} size={width}x{height}"));

    let visit = |page: &Side, typed: &str| match typed.trim() {
        "about:check" => page.load_html(CHECK_PAGE, "about:check"),
        "" | "about:start" => page.load_html(START_PAGE, "about:start"),
        other => page.load_url(&address_for(other)),
    };
    visit(&tabs[cur], start.as_deref().unwrap_or(""));

    let mut frames = 0u64;
    let mut titles = 0u32;
    let mut bar_ready = false;
    let (mut shown_address, mut shown_loading) = (String::new(), (false, 0));
    // The tab the toolbar's address and progress were last sent for.
    let mut shown_for = usize::MAX;
    let (mut last_click, mut clicks, mut click_at) = (Instant::now(), 0, (0i32, 0i32));
    let mut coalescer = PointerCoalescer::default();
    // The view a held button belongs to: a drag that began in the page stays the page's.
    let mut held: Option<Part> = None;
    let mut net_busy = false;
    let mut force_full_frame = true;
    // The last tab was closed: the window goes with it.
    let mut quit = false;
    macro_rules! emit_pointer { ($action:expr) => {{
        match $action {
            PointerAction::Move { part, x, py, button, mods } => {
                let to = if part == Part::Bar { bar.view } else { tabs[cur].view };
                unsafe { e::sexos_web_view_mouse_move(to, x, py, button as c_int, mods as c_int) };
            }
            PointerAction::Leave { part, mods } => {
                let to = if part == Part::Bar { bar.view } else { tabs[cur].view };
                unsafe { e::sexos_web_view_mouse_move(to, -1, -1, e::BUTTON_NONE, mods as c_int) };
            }
            PointerAction::Wheel { part, x, py, steps, mods } => {
                let to = if part == Part::Bar { bar.view } else { tabs[cur].view };
                unsafe { e::sexos_web_view_wheel(to, x, py, 0.0, steps as f32 * 57.0, mods as c_int) };
            }
        }
    }} }
    // Bring tab `$to` to the front: the old one loses keys & visibility, the toolbar is told anew.
    macro_rules! front { ($to:expr) => {{
        let to: usize = $to;
        if to < tabs.len() {
            coalescer.flush_all(&mut |a| emit_pointer!(a));
            if to != cur {
                unsafe { e::sexos_web_view_mouse_move(tabs[cur].view, -1, -1, e::BUTTON_NONE, 0) };
                tabs[cur].focus(false);
                tabs[cur].set_visible(false);
                cur = to;
                if coalescer.last_over == Some(Part::Page) { coalescer.last_over = None; }
            }
            tabs[cur].set_visible(true);
            tabs[cur].focus(focus == Part::Page);
            tabs[cur].mark_full_dirty();
            held = None;
            shown_address.clear(); shown_loading = (false, -1); shown_for = usize::MAX;
            strip_stale = true;
            let t = &tabs[cur].title;
            let shown = if t.is_empty() { "Prism".to_string() } else { format!("{t} - Prism") };
            window!().title(shown.as_bytes());
        }
    }} }
    // A new tab behind the last one, in front at once.
    macro_rules! new_tab { ($typed:expr) => {{
        if tabs.len() < MOST_TABS {
            tabs.push(Side::new(width, height.saturating_sub(BAR), false));
            let at = tabs.len() - 1;
            visit(&tabs[at], $typed);
            sex_std::record(&format!("[prism.tab] opened n={} of={}", at + 1, tabs.len()));
            front!(at);
        }
    }} }
    // Close tab `$at`; the window goes with its last tab.
    macro_rules! close_tab { ($at:expr) => {{
        let at: usize = $at;
        if at < tabs.len() {
            if tabs.len() == 1 { quit = true; } else {
            coalescer.flush_all(&mut |a| emit_pointer!(a));
            let gone = tabs.remove(at);
            unsafe { e::sexos_web_view_destroy(gone.view) };
            sex_std::record(&format!("[prism.tab] closed n={} left={}", at + 1, tabs.len()));
            let next = if at < cur { cur - 1 } else { cur.min(tabs.len() - 1) };
            if at == cur && coalescer.last_over == Some(Part::Page) { coalescer.last_over = None; }
            cur = next.min(tabs.len() - 1);
            front!(next);
            }
        }
    }} }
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
                    coalescer.flush_all(&mut |a| emit_pointer!(a));
                    (width, height) = (w, h);
                    bar.resize(w, BAR);
                    let page_h = h.saturating_sub(BAR);
                    for tab in &mut tabs { tab.resize(w, page_h); }
                    force_full_frame = true;
                }
                Event::Key(k) | Event::KeyUp(k) => {
                    coalescer.flush_all(&mut |a| emit_pointer!(a));
                    let down = matches!(ev, Event::Key(_));
                    let (vk, code, named) = keys::names(k.code);
                    let m = modifiers(k.shift, k.control, k.alt);
                    // The window's own keys.
                    let tab_key = down && k.control && !k.alt && match vk {
                        0x54 => { new_tab!(""); focus = Part::Bar; tabs[cur].focus(false); bar.focus(true); bar.run("focusAddress()"); true }
                        0x57 => { close_tab!(cur); true }
                        0x09 => { let n = tabs.len(); front!(if k.shift { (cur + n - 1) % n } else { (cur + 1) % n }); true }
                        0x31..=0x38 => { front!((vk - 0x31) as usize); true }
                        0x39 => { front!(tabs.len() - 1); true }
                        _ => false,
                    };
                    let own = tab_key || down && match (vk, k.control, k.alt) {
                        (0x25, false, true) => { tabs[cur].go(-1); true }
                        (0x27, false, true) => { tabs[cur].go(1); true }
                        (0x52, true, false) | (0x74, false, false) => { unsafe { e::sexos_web_view_reload(tabs[cur].view) }; true }
                        (0x4c, true, false) | (0x75, false, false) => {
                            focus = Part::Bar; tabs[cur].focus(false); bar.focus(true); bar.run("focusAddress()"); true
                        }
                        (0x1b, false, false) if tabs[cur].was_loading && focus == Part::Page => { unsafe { e::sexos_web_view_stop(tabs[cur].view) }; true }
                        _ => false,
                    };
                    if !own {
                        let typed = if down && named.is_empty() { k.char().map(String::from).unwrap_or_default() } else { String::new() };
                        let key = if named.is_empty() { k.char().map(String::from).unwrap_or_else(|| "Unidentified".into()) } else { named.to_string() };
                        let to = if focus == Part::Bar { bar.view } else { tabs[cur].view };
                        unsafe { e::sexos_web_view_key(to, down as c_int, vk, c(&key).as_ptr(), c(code).as_ptr(), c(&typed).as_ptr(), m, 0) };
                    }
                }
                Event::Pointer(Pointer { x, y, buttons, kind, mods }) => {
                    let (x, y) = (x as i32, y as i32);
                    let m = mods as c_int; // SHIFT 1, CONTROL 2, ALT 4 on both sides
                    let over = if y >= 0 && (y as usize) < BAR { Part::Bar } else { Part::Page };
                    let part = held.unwrap_or(over);
                    let (to, py) = if part == Part::Bar { (bar.view, y) } else { (tabs[cur].view, y - BAR as i32) };
                    match kind {
                        Kind::Move => {
                            let button = if buttons & 1 != 0 { 0 } else if buttons & 4 != 0 { 1 } else if buttons & 2 != 0 { 2 } else { e::BUTTON_NONE };
                            coalescer.push_move(part, x, py, button as i32, m as i32, held.is_some(), &mut |a| emit_pointer!(a));
                        }
                        Kind::Down { button } => {
                            coalescer.before_button(part, m as i32, held.is_some(), &mut |a| emit_pointer!(a));
                            held = Some(part);
                            if focus != part {
                                focus = part;
                                bar.focus(part == Part::Bar);
                                tabs[cur].focus(part == Part::Page);
                                if part == Part::Page { bar.run("leaveAddress()"); }
                            }
                            // Presses close in time and place count up: double and triple clicks.
                            let near = (x - click_at.0).abs() <= 4 && (y - click_at.1).abs() <= 4;
                            clicks = if near && last_click.elapsed().as_millis() < 450 { clicks + 1 } else { 1 };
                            (last_click, click_at) = (Instant::now(), (x, y));
                            unsafe { e::sexos_web_view_mouse_button(to, x, py, button as c_int, 1, clicks, m) };
                        }
                        Kind::Up { button } => {
                            coalescer.before_button(part, m as i32, held.is_some(), &mut |a| emit_pointer!(a));
                            unsafe { e::sexos_web_view_mouse_button(to, x, py, button as c_int, 0, clicks.max(1), m) };
                            if buttons == 0 { held = None; }
                        }
                        // One step of the wheel is three lines of text; always use the event's own (x, y).
                        Kind::Wheel { steps } => {
                            let wpy = if over == Part::Bar { y } else { y - BAR as i32 };
                            coalescer.push_wheel(over, x, wpy, steps as i32, m as i32, &mut |a| emit_pointer!(a));
                        }
                        Kind::Leave => {
                            coalescer.on_leave(m as i32, &mut |a| emit_pointer!(a));
                        }
                    }
                }
                Event::Hidden(_) => {
                    coalescer.on_leave(0, &mut |a| emit_pointer!(a));
                    bar.focus(false);
                    bar.set_visible(false);
                    tabs[cur].focus(false);
                    tabs[cur].set_visible(false);
                }
                Event::Shown => {
                    bar.set_visible(true);
                    tabs[cur].set_visible(true);
                    bar.focus(focus == Part::Bar);
                    tabs[cur].focus(focus == Part::Page);
                    bar.mark_full_dirty();
                    tabs[cur].mark_full_dirty();
                    force_full_frame = true;
                }
                _ => {}
            }
            handled += 1;
            event = if handled < 64 { window!().poll() } else { None };
        }
        coalescer.flush_all(&mut |a| emit_pointer!(a));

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
            macro_rules! to_page { () => {{ focus = Part::Page; bar.focus(false); tabs[cur].focus(true); }} }
            match word.split_once(' ').unwrap_or((&word, "")) {
                ("ready", _) => { bar_ready = true; shown_address.clear(); shown_loading = (false, -1); shown_for = usize::MAX; strip_stale = true; }
                ("go", typed) => { to_page!(); visit(&tabs[cur], typed); }
                ("new", _) => { new_tab!(""); focus = Part::Bar; tabs[cur].focus(false); bar.focus(true); bar.run("focusAddress()"); }
                ("tab", n) => { if let Ok(n) = n.parse::<usize>() { front!(n); to_page!(); } }
                ("close", n) => { if let Ok(n) = n.parse::<usize>() { close_tab!(n); } }
                ("back", _) => tabs[cur].go(-1),
                ("forward", _) => tabs[cur].go(1),
                ("reload", _) => unsafe { e::sexos_web_view_reload(tabs[cur].view) },
                ("stop", _) => unsafe { e::sexos_web_view_stop(tabs[cur].view) },
                ("page", _) => to_page!(),
                _ => {}
            }
        }

        if quit { break 'run; }
        // What each tab's page told the window; only the one in front moves the toolbar.
        let mut wanted: Vec<String> = Vec::new();
        for at in 0..tabs.len() {
            let page = &mut tabs[at];
            if let Some(t) = page.told.title.take() {
                titles += 1;
                if titles <= 50 { sex_std::record(&format!("[prism.title] {t}")); }
                if at == cur {
                    let shown = if t.is_empty() { "Prism".to_string() } else { format!("{t} - Prism") };
                    window!().title(shown.as_bytes());
                }
                page.title = t;
                strip_stale = true;
            }
            if let Some((url, code, message)) = page.told.failed.take() {
                sex_std::record(&format!("[prism.failed] code={code} url={url} message={message}"));
                page.load_html(&failure_page(&url, code, &message), &url);
            }
            // A page asking for a new window gets a new tab.
            wanted.append(&mut page.told.open);
            if let Some(a) = page.told.address.take() { page.address = a; }
            if let Some((on, percent)) = page.told.loading.take() {
                let began = core::mem::take(&mut page.told.began);
                if (page.was_loading || began) && !on {
                    let mut title = [0u8; 256];
                    let mut url = [0u8; 1024];
                    unsafe {
                        e::sexos_web_view_title(page.view, title.as_mut_ptr() as *mut c_char, title.len());
                        e::sexos_web_view_url(page.view, url.as_mut_ptr() as *mut c_char, url.len());
                    }
                    let (asked, failed) = net.counts();
                    let url = text(url.as_ptr() as *const c_char);
                    sex_std::record(&format!("[prism.loaded] title={:?} url={url} requests={asked} failed={failed}", text(title.as_ptr() as *const c_char)));
                    page.address = url;
                    page.mark_full_dirty();
                }
                page.was_loading = on;
                page.loading = (on, percent);
                strip_stale |= at != cur;
            }
        }
        for url in wanted.into_iter().take(4) { new_tab!(&url); }
        if bar_ready {
            let page = &tabs[cur];
            // The toolbar shows where the page is; Prism's own pages show an empty field.
            let a = if page.address.starts_with("about:") { "" } else { page.address.as_str() };
            if shown_for != cur || shown_loading != page.loading || a != shown_address {
                bar.run(&format!("setAddress({});setLoading({},{});setNav({},{})", quoted(a), page.loading.0, page.loading.1, page.can_go(-1), page.can_go(1)));
                (shown_for, shown_loading, shown_address) = (cur, page.loading, a.to_string());
            }
            if strip_stale {
                strip_stale = false;
                let list: Vec<String> = tabs.iter().map(|t| {
                    let name = if !t.title.is_empty() { t.title.as_str() } else if t.address.is_empty() || t.address.starts_with("about:") { "New tab" } else { t.address.as_str() };
                    format!("[{},{}]", quoted(&name.chars().take(60).collect::<String>()), t.loading.0)
                }).collect();
                bar.run(&format!("setTabs([{}],{cur})", list.join(",")));
            }
        }

        if (!bar.told.dirty.is_empty() || !tabs[cur].told.dirty.is_empty()) && width > 0 && height > BAR {
            let (w, bar_h, page_h) = (width as i32, BAR as i32, (height - BAR) as i32);
            if force_full_frame || frames == 0 {
                bar.told.dirty.mark_full(w, bar_h);
                tabs[cur].told.dirty.mark_full(w, page_h);
            }
            let bar_rect = bar.told.dirty.clamped(w, bar_h);
            let page_rect = tabs[cur].told.dirty.clamped(w, page_h);
            bar.told.dirty.clear();
            tabs[cur].told.dirty.clear();
            if !bar_rect.is_empty() || !page_rect.is_empty() {
                let full_frame = bar_rect.is_full(w, bar_h) && page_rect.is_full(w, page_h);
                let began = Instant::now();
                let mut painted_ok = false;
                let mut log_ink: Option<usize> = None;
                {
                    // Full frames skip the double-buffer carry; partial updates preserve untouched
                    // toolbar/page pixels so bar ticks never repaint the page and vice versa.
                    let pixels = if full_frame {
                        window!().frame(width, height)
                    } else {
                        let buf = window!().pixels();
                        let n = (width * height).min(buf.len());
                        &mut buf[..n]
                    };
                    if pixels.len() >= width * height {
                        let (top, rest) = pixels.split_at_mut(width * BAR);
                        let stride = (width * 4) as c_int;
                        let bar_ok = bar_rect.is_empty() || unsafe {
                            e::sexos_web_view_paint_rect(
                                bar.view, top.as_mut_ptr() as *mut u8, w as c_int, bar_h as c_int, stride,
                                bar_rect.x as c_int, bar_rect.y as c_int, bar_rect.w as c_int, bar_rect.h as c_int,
                            ) != 0
                        };
                        let page_ok = page_rect.is_empty() || unsafe {
                            e::sexos_web_view_paint_rect(
                                tabs[cur].view, rest.as_mut_ptr() as *mut u8, w as c_int, page_h as c_int, stride,
                                page_rect.x as c_int, page_rect.y as c_int, page_rect.w as c_int, page_rect.h as c_int,
                            ) != 0
                        };
                        if bar_ok && page_ok {
                            painted_ok = true;
                            let next_frame = frames + 1;
                            if next_frame <= 3 || next_frame % 300 == 0 {
                                log_ink = Some(rest[..width * (height - BAR)].iter().filter(|&&p| p & 0xff_ffff != 0xff_ffff).count());
                            }
                        }
                    }
                }
                if painted_ok {
                    force_full_frame = false;
                    frames += 1;
                    if let Some(ink) = log_ink {
                        sex_std::record(&format!("[prism.frame] n={frames} ink={ink} ms={}", began.elapsed().as_millis()));
                    }
                    if !bar_rect.is_empty() {
                        window!().mark_dirty(bar_rect.x, bar_rect.y, bar_rect.w as u32, bar_rect.h as u32);
                    }
                    if !page_rect.is_empty() {
                        window!().mark_dirty(page_rect.x, page_rect.y + bar_h, page_rect.w as u32, page_rect.h as u32);
                    }
                    window!().show_pixels(width, height);
                } else {
                    if !bar_rect.is_empty() { bar.told.dirty.union_clamped(bar_rect.x, bar_rect.y, bar_rect.w, bar_rect.h, w, bar_h); }
                    if !page_rect.is_empty() { tabs[cur].told.dirty.union_clamped(page_rect.x, page_rect.y, page_rect.w, page_rect.h, w, page_h); }
                    if full_frame { force_full_frame = true; }
                }
            }
        }
    }
    if let Some(text) = net.cookies_to_save() { keep.save_cookies(&text); }
    net.close(window!());
    unsafe { for tab in &tabs { e::sexos_web_view_destroy(tab.view); } e::sexos_web_view_destroy(bar.view); }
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
