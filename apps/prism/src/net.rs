// SPDX-License-Identifier: GPL-3.0-only
//! The engine's network, on SexOS's own stack: each request WebKit starts becomes one
//! `sex_app::net::Exchange` (name lookup, connection, TLS and HTTP/1.1 by the network
//! service and sex-fetch), polled from the window's loop, never blocking it. Redirects
//! are WebKit's to follow (it owns the cross-origin rules); the cookie jar is ours
//! (`sex_fetch::Jar`, the one Kaleidoscope uses).
//!
//! The engine calls in (`start`, `cancel`, `wait`, cookies) from inside calls this
//! program makes to it, on the same thread. So what it says is only noted down in
//! [`Shared`]; [`Net::step`] acts on the notes between those calls.
use core::ffi::{c_char, c_int, c_void, CStr};
use crate::cache::{self, Cache, Look};
use sex_app::net::{self, Exchange};
use sex_app::Window;
use sex_fetch::{Jar, Request, Url};
use std::collections::VecDeque;
use std::ffi::CString;

#[repr(C)]
pub struct SexOSNetworkHost {
    context: *mut c_void,
    start: Option<extern "C" fn(*mut c_void, u64, *const c_char, *const c_char, *const c_char, *const u8, usize) -> c_int>,
    cancel: Option<extern "C" fn(*mut c_void, u64)>,
    wait: Option<extern "C" fn(*mut c_void)>,
    cookies: Option<extern "C" fn(*mut c_void, *const c_char, *const c_char, c_int, *mut c_char, usize) -> usize>,
    set_cookie: Option<extern "C" fn(*mut c_void, *const c_char, *const c_char, *const c_char, c_int)>,
}

unsafe extern "C" {
    fn sexos_network_set_host(host: *const SexOSNetworkHost);
    fn sexos_network_response(load: u64, status: c_int, headers: *const c_char);
    fn sexos_network_data(load: u64, bytes: *const u8, length: usize);
    fn sexos_network_finish(load: u64, error: c_int, message: *const c_char);
}

/// Replies larger than this fail (a page, a script, a picture; media will stream).
const MAX_BODY: usize = 96 << 20;
/// Exchanges going at once; the rest wait their turn in the order asked.
const MAX_GOING: usize = 12;

struct Ask { load: u64, method: String, url: String, headers: Vec<(String, String)>, body: Vec<u8> }
struct Going {
    load: u64, url: Url, ex: Exchange, told_head: bool, streamed: bool, seen: usize,
    /// The address as asked, when the cache may answer for it or keep its answer.
    key: Option<String>,
    /// This asks the server whether what the cache holds is still good.
    asking_again: bool,
    /// The cache's copy went to the engine (a 304 came): the exchange's own body is nothing.
    served: bool,
    /// What to keep when the answer is whole: the plan, the header lines, the body so far.
    keep: Option<(cache::Plan, String, Vec<u8>)>,
    /// The body's length as its head gave it, once the body is taken as it comes.
    total: Option<u64>,
}

/// What the engine's calls leave for the loop, and the jar both sides read.
struct Shared {
    asks: VecDeque<Ask>,
    cancelled: Vec<u64>,
    jar: Jar,
    /// Counts answers handed to the engine, for `wait`.
    delivered: u64,
    net: *mut Net,
    window: *mut Window,
}

pub struct Net { shared: *mut Shared, going: Vec<Going>, started: u64, failed: u64, moved: bool, saved: u64, cache: Cache,
    /// How often each address (without its query) was asked for, to name a page that asks without end.
    asked: std::collections::HashMap<String, u32> }

fn wall() -> u64 { sex_pdx::civil_time_ms().unwrap_or(0) / 1000 }
fn text(p: *const c_char) -> String { if p.is_null() { String::new() } else { unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned() } }
fn shared<'a>(context: *mut c_void) -> &'a mut Shared { unsafe { &mut *(context as *mut Shared) } }

extern "C" fn start(context: *mut c_void, load: u64, method: *const c_char, url: *const c_char, headers: *const c_char, body: *const u8, length: usize) -> c_int {
    let url = text(url);
    if Url::parse(&url).is_err() { return 0; }
    let headers = text(headers).lines().filter_map(|l| l.split_once(':').map(|(k, v)| (k.trim().to_string(), v.trim().to_string()))).collect();
    let body = if body.is_null() || length == 0 { Vec::new() } else { unsafe { core::slice::from_raw_parts(body, length) }.to_vec() };
    shared(context).asks.push_back(Ask { load, method: text(method), url, headers, body });
    1
}

extern "C" fn cancel(context: *mut c_void, load: u64) {
    let s = shared(context);
    s.asks.retain(|a| a.load != load);
    s.cancelled.push(load);
}

/// A page asked for an answer before it goes on (a synchronous request): run the
/// network from here until something was delivered or nothing is left to wait for.
extern "C" fn wait(context: *mut c_void) {
    let (net, window, before) = { let s = shared(context); (s.net, s.window, s.delivered) };
    if net.is_null() || window.is_null() { return; }
    let began = sex_pdx::get_ticks();
    loop {
        let busy = unsafe { (*net).step(&mut *window) };
        if shared(context).delivered != before || !busy || sex_pdx::get_ticks().saturating_sub(began) > 60_000 { return; }
        let _ = sex_pdx::sys_wait_self_ticks(2);
    }
}

extern "C" fn cookies(context: *mut c_void, url: *const c_char, _first_party: *const c_char, for_script: c_int, out: *mut c_char, capacity: usize) -> usize {
    let Ok(url) = Url::parse(&text(url)) else { return 0 };
    let s = shared(context);
    let value = if for_script != 0 { s.jar.script_view(&url, wall()) } else { s.jar.header(&url, wall()).unwrap_or_default() };
    if !out.is_null() && capacity > 0 {
        let n = value.len().min(capacity - 1);
        unsafe { core::ptr::copy_nonoverlapping(value.as_ptr(), out as *mut u8, n); *out.add(n) = 0; }
    }
    value.len()
}

extern "C" fn set_cookie(context: *mut c_void, url: *const c_char, _first_party: *const c_char, cookie: *const c_char, from_script: c_int) {
    let Ok(url) = Url::parse(&text(url)) else { return };
    let s = shared(context);
    if from_script != 0 { s.jar.store_from_script(&url, &text(cookie), wall()) } else { s.jar.store(&url, &text(cookie), wall()) }
}

fn c(s: &str) -> CString { CString::new(s.replace('\0', "")).unwrap_or_default() }

impl Net {
    /// Gives the engine its network. The returned box must outlive the engine's loads:
    /// the program keeps it until it ends.
    pub fn install(window: *mut Window) -> Box<Net> {
        let shared = Box::into_raw(Box::new(Shared { asks: VecDeque::new(), cancelled: Vec::new(), jar: Jar::new(), delivered: 0, net: core::ptr::null_mut(), window }));
        let mut net = Box::new(Net { shared, going: Vec::new(), started: 0, failed: 0, moved: false, saved: 0, cache: Cache::new(), asked: std::collections::HashMap::new() });
        unsafe { (*shared).net = &mut *net; }
        let host = Box::leak(Box::new(SexOSNetworkHost {
            context: shared as *mut c_void, start: Some(start), cancel: Some(cancel), wait: Some(wait), cookies: Some(cookies), set_cookie: Some(set_cookie),
        }));
        unsafe { sexos_network_set_host(host) };
        net
    }

    fn shared(&self) -> &mut Shared { unsafe { &mut *self.shared } }
    fn was_cancelled(&self, load: u64) -> bool { self.shared().cancelled.contains(&load) }
    /// Cookies kept from an earlier run (the jar's own saved text).
    pub fn load_cookies(&mut self, text: &str) { self.shared().jar = Jar::load(text, wall()); self.saved = self.shared().jar.changes(); }
    /// The jar's text to save, when cookies changed since the last time this gave one.
    pub fn cookies_to_save(&mut self) -> Option<String> {
        let now = self.shared().jar.changes();
        if now == self.saved { return None; }
        self.saved = now;
        Some(self.shared().jar.save(wall()))
    }
    /// Answers given from the cache, renewed by a 304, and kept, so far.
    pub fn cache_counts(&self) -> (u64, u64, u64) { (self.cache.hits, self.cache.renewed, self.cache.kept) }
    /// The program is ending: the cache's index goes to Files now.
    pub fn close(&mut self, window: &mut Window) { self.cache.save(window, None); }
    /// Requests started and failed so far, for the log.
    pub fn counts(&self) -> (u64, u64) { (self.started, self.failed) }
    /// Whether bytes came in or a request began or ended since this was last asked: the
    /// loop turns again at once while that is so, and rests when it is not.
    pub fn take_moved(&mut self) -> bool { core::mem::take(&mut self.moved) }

    fn fail(&mut self, load: u64, e: net::Error) {
        self.failed += 1;
        if self.was_cancelled(load) { return; }
        // 60 is the code the engine reads as "the certificate was refused".
        let code = match e { net::Error::Certificate => 60, net::Error::NoName => 6, net::Error::Connect => 7, net::Error::TooSlow => 28, net::Error::Offline => 1, net::Error::NotAllowed => 2, _ => 56 };
        let message = c(&String::from_utf8_lossy(net::message(e)));
        self.shared().delivered += 1;
        unsafe { sexos_network_finish(load, code, message.as_ptr()) };
    }

    /// One turn of every request: starts what was asked, takes what arrived, tells the
    /// engine. True while anything is still asked for or going.
    pub fn step(&mut self, window: &mut Window) -> bool {
        // What the engine gave up on since the last turn.
        let cancelled = core::mem::take(&mut self.shared().cancelled);
        if !cancelled.is_empty() {
            let mut kept = Vec::with_capacity(self.going.len());
            for mut g in core::mem::take(&mut self.going) {
                if cancelled.contains(&g.load) { g.ex.cancel(window) } else { kept.push(g) }
            }
            self.going = kept;
        }
        // What it asked for, in order, while there is room.
        while self.going.len() < MAX_GOING {
            let Some(ask) = self.shared().asks.pop_front() else { break };
            let Ok(url) = Url::parse(&ask.url) else { self.fail(ask.load, net::Error::Address); continue };
            let fits = cache::request_fits(&ask.method, ask.body.is_empty(), &ask.headers);
            let mut again = Vec::new();
            if fits && !cache::request_bypasses(&ask.headers) {
                match self.cache.lookup(window, &ask.url, wall()) {
                    Look::Fresh(lines, body) => {
                        self.moved = true;
                        self.shared().delivered += 1;
                        unsafe { sexos_network_response(ask.load, 200, c(&lines).as_ptr()) };
                        if !body.is_empty() && !self.was_cancelled(ask.load) { unsafe { sexos_network_data(ask.load, body.as_ptr(), body.len()) }; }
                        if !self.was_cancelled(ask.load) { unsafe { sexos_network_finish(ask.load, 0, core::ptr::null()) }; }
                        continue;
                    }
                    Look::Stale(etag, modified) => {
                        if !etag.is_empty() { again.push(("If-None-Match", etag)); }
                        if !modified.is_empty() { again.push(("If-Modified-Since", modified)); }
                    }
                    Look::Miss => {}
                }
            }
            let cookie = self.shared().jar.header(&url, wall());
            let referrer = ask.headers.iter().find(|(k, _)| k.eq_ignore_ascii_case("referer")).map(|(_, v)| v.clone());
            let headers: Vec<(&str, &str)> = ask.headers.iter().filter(|(k, _)| !k.eq_ignore_ascii_case("referer") && !k.eq_ignore_ascii_case("cookie")).map(|(k, v)| (k.as_str(), v.as_str())).chain(again.iter().map(|(k, v)| (*k, v.as_str()))).collect();
            // The engine is the browser here: the Origin it wrote is the true one.
            let request = Request { method: &ask.method, url: &ask.url, headers: &headers, body: &ask.body, trusted_origin: true, referrer: referrer.as_deref() };
            self.started += 1;
            // Every 250 requests, say which addresses were asked for most: a page that keeps
            // asking (a failed request tried again, an advertisement's loop) names itself.
            if self.asked.len() < 4096 || self.asked.contains_key(ask.url.split('?').next().unwrap_or("")) {
                *self.asked.entry(ask.url.split('?').next().unwrap_or("").to_string()).or_insert(0) += 1;
            }
            if self.started % 250 == 0 {
                let mut most: Vec<(&String, &u32)> = self.asked.iter().collect();
                most.sort_by(|a, b| b.1.cmp(a.1));
                let said: Vec<String> = most.iter().take(4).map(|(u, n)| format!("{n}x {}", u.chars().take(110).collect::<String>())).collect();
                sex_std::record(&format!("[prism.net.busy] asked={} failed={} most: {}", self.started, self.failed, said.join(" | ")));
            }
            self.moved = true;
            // HTTP/2 where the site has it: some sites turn away a browser that only speaks HTTP/1.1.
            // Trusted browser caller: preserve WebKit's own Sec-Fetch-* and Sec-CH-UA* headers.
            match Exchange::start_trusted_browser(window, &request, cookie.as_deref(), MAX_BODY).map(Exchange::prefer_h2) {
                Ok(ex) => self.going.push(Going { load: ask.load, url, ex, told_head: false, streamed: false, seen: 0, key: fits.then(|| ask.url.clone()), asking_again: !again.is_empty(), served: false, keep: None, total: None }),
                Err(e) => self.fail(ask.load, e),
            }
        }
        // What arrived. Telling the engine can make it cancel this or any other load,
        // which lands in `cancelled`: looked at before each further word about a load.
        let mut i = 0;
        while i < self.going.len() {
            let load = self.going[i].load;
            let polled = self.going[i].ex.poll(window);
            let done = match polled {
                Ok(done) => done,
                Err(e) => { self.going.remove(i); self.moved = true; self.fail(load, e); continue }
            };
            let got = self.going[i].ex.received();
            if got != self.going[i].seen || done { self.going[i].seen = got; self.moved = true; }
            if !self.going[i].told_head {
                if let Some(head) = self.going[i].ex.head() {
                    self.going[i].told_head = true;
                    let now = wall();
                    for cookie in head.all("set-cookie") { self.shared().jar.store(&self.going[i].url, cookie, now); }
                    // The body reaches the engine unframed and unpacked: the headers that
                    // describe its packing would mislead it. Cookies stay with the jar.
                    let mut lines = String::new();
                    for (k, v) in &head.headers {
                        if matches!(k.as_str(), "content-encoding" | "transfer-encoding" | "content-length" | "set-cookie" | "set-cookie2") { continue; }
                        lines.push_str(k); lines.push_str(": "); lines.push_str(v); lines.push('\n');
                    }
                    let (status, head_headers) = (head.status, head.headers.clone());
                    let key = self.going[i].key.clone();
                    self.shared().delivered += 1;
                    if status == 304 && self.going[i].asking_again {
                        // Still good: the engine gets what is kept, as the 200 it was.
                        self.going[i].served = true;
                        match key.and_then(|k| self.cache.renewed(window, &k, &head_headers, now, sex_fetch::parse_http_date)) {
                            Some((kept_lines, body)) => {
                                unsafe { sexos_network_response(load, 200, c(&kept_lines).as_ptr()) };
                                if !body.is_empty() && !self.was_cancelled(load) { unsafe { sexos_network_data(load, body.as_ptr(), body.len()) }; }
                            }
                            // The kept copy went missing between the ask and the answer.
                            None => { let mut g = self.going.remove(i); g.ex.cancel(window); self.fail(load, net::Error::Failed); continue; }
                        }
                    } else {
                        if let Some(plan) = key.and_then(|_| cache::plan(status, &head_headers, now, sex_fetch::parse_http_date)) { self.going[i].keep = Some((plan, lines.clone(), Vec::new())); }
                        unsafe { sexos_network_response(load, status as c_int, c(&lines).as_ptr()) };
                    }
                }
            }
            if self.going[i].told_head && !self.going[i].served && !self.was_cancelled(load) {
                let mut piece = Vec::new();
                let length = self.going[i].ex.stream(&mut piece);
                if let Some(Some(n)) = length { self.going[i].total = Some(n); }
                if length.is_some() && !piece.is_empty() {
                    self.going[i].streamed = true;
                    let over = match &mut self.going[i].keep { Some((_, _, body)) => { body.extend_from_slice(&piece); body.len() > cache::MAX_ENTRY } None => false };
                    if over { self.going[i].keep = None; }
                    self.shared().delivered += 1;
                    unsafe { sexos_network_data(load, piece.as_ptr(), piece.len()) };
                }
            }
            if !done { i += 1; continue; }
            let mut g = self.going.remove(i);
            if self.was_cancelled(load) { continue; }
            if !g.told_head { self.fail(load, net::Error::Failed); continue; }
            if g.served {
                self.shared().delivered += 1;
                unsafe { sexos_network_finish(load, 0, core::ptr::null()) };
                continue;
            }
            let (key, keep, streamed, total) = (g.key.take(), g.keep.take(), g.streamed, g.total);
            match g.ex.finish() {
                Ok(reply) => {
                    self.shared().delivered += 1;
                    if let (Some(key), Some((plan, lines, so_far))) = (key, keep) {
                        self.cache.store(window, &key, &plan, &lines, if streamed { &so_far } else { &reply.body }, wall());
                    }
                    if !g.streamed && !reply.body.is_empty() { unsafe { sexos_network_data(load, reply.body.as_ptr(), reply.body.len()) }; }
                    if !self.was_cancelled(load) { unsafe { sexos_network_finish(load, 0, core::ptr::null()) }; }
                }
                // A streamed body was taken as it came: nothing is left to decode.
                Err(_) if g.streamed => {
                    self.shared().delivered += 1;
                    // Kept only when every byte the head promised came.
                    if let (Some(key), Some((plan, lines, so_far))) = (key, keep) {
                        if total == Some(so_far.len() as u64) { self.cache.store(window, &key, &plan, &lines, &so_far, wall()); }
                    }
                    unsafe { sexos_network_finish(load, 0, core::ptr::null()) }
                }
                Err(e) => self.fail(load, e),
            }
        }
        // Nothing may run after the last load ends, so the index is written then; while
        // loads go on, at most every few seconds.
        let busy = !self.going.is_empty() || !self.shared().asks.is_empty();
        self.cache.save(window, if busy { Some(wall()) } else { None });
        busy
    }
}
