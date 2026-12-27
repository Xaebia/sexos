// SPDX-License-Identifier: GPL-3.0-only
//! Dedicated Service Worker JS execution realm (`#![no_std]` + `alloc`).
//!
//! Executes `sw.js` inside an isolated [`Script<Document>`] realm with Service Worker
//! lifecycle (`install`, `activate`), `ExtendableEvent.waitUntil`, `CacheStorage` (`self.caches`),
//! and `FetchEvent.respondWith(Response | Promise<Response>)` support.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::rc::Rc;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::cell::RefCell;

use serde_json::Value;

use crate::{Document, Error, FetchAsk, Limits, Script};

/// A cached HTTP entry synchronized between Rust `CacheStorage` and the JS `self.caches` API.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SwCacheEntry {
    pub url: String,
    pub status: u16,
    pub content_type: String,
    pub body: Vec<u8>,
}

/// A synthetic or proxied HTTP response produced by a `FetchEvent.respondWith(...)` handler.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SwResponse {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl SwResponse {
    /// Returns the `Content-Type` header value if present, else `"application/octet-stream"`.
    pub fn content_type(&self) -> &str {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case("content-type"))
            .map(|(_, v)| v.as_str())
            .filter(|v| !v.is_empty())
            .unwrap_or("application/octet-stream")
    }

    /// Serializes response headers into CRLF-delimited lines.
    pub fn header_lines(&self) -> String {
        let mut out = String::new();
        for (k, v) in &self.headers {
            out.push_str(k);
            out.push_str(": ");
            out.push_str(v);
            out.push_str("\r\n");
        }
        out
    }
}

#[derive(Default)]
struct SwBridgeState {
    caches: BTreeMap<String, Vec<SwCacheEntry>>,
    dirty_cache_puts: Vec<(String, SwCacheEntry)>,
    lifecycle_done: BTreeMap<String, bool>,
    fetch_replies: BTreeMap<u64, Result<SwResponse, String>>,
    has_fetch_listener: bool,
}

/// Isolated `sw.js` execution realm backed by `quickjs.wasm` / native QuickJS.
pub struct SwWorker {
    pub scope: String,
    pub script_url: String,
    script: Script<Document>,
    state: Rc<RefCell<SwBridgeState>>,
    next_fetch_req_id: u64,
    pub installed: bool,
    pub activated: bool,
}

const SW_PRELUDE: &str = r#"
(function(global) {
  const __swHost = global.__initServiceWorkerRealm && global.__initServiceWorkerRealm();
  if (!__swHost) throw new Error('ServiceWorker host bridge unavailable');
  global.self = global;

  function toU8(bytes) {
    if (bytes == null) return new Uint8Array(0);
    if (bytes instanceof Uint8Array) return bytes;
    if (bytes instanceof ArrayBuffer) return new Uint8Array(bytes);
    if (ArrayBuffer.isView(bytes)) return new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    if (typeof Blob !== 'undefined' && bytes instanceof Blob && bytes._b) return bytes._b;
    return new TextEncoder().encode(String(bytes));
  }
  function b64Encode(u8) {
    let out = '';
    const CHUNK = 0x4000;
    for (let i = 0; i < u8.length; i += CHUNK) {
      out += String.fromCharCode.apply(null, u8.subarray(i, i + CHUNK));
    }
    return btoa(out);
  }
  function b64Decode(str) {
    if (!str) return new Uint8Array(0);
    const bin = atob(str);
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }

  async function extractResponse(resp) {
    if (!(resp instanceof Response)) throw new TypeError('FetchEvent.respondWith requires a Response');
    const hdrs = [];
    if (resp.headers && typeof resp.headers.entries === 'function') {
      for (const pair of resp.headers.entries()) hdrs.push([String(pair[0]), String(pair[1])]);
    }
    let u8;
    if (resp._stream || (resp._id !== null && resp._id !== undefined) || (typeof ReadableStream !== 'undefined' && resp._src instanceof ReadableStream)) {
      u8 = new Uint8Array(await resp.arrayBuffer());
    } else {
      u8 = toU8(resp._src);
    }
    return { status: resp.status || 200, headers: hdrs, bodyB64: b64Encode(u8) };
  }

  class ExtendableEvent extends Event {
    constructor(type, init) {
      super(type, init);
      this._promises = [];
    }
    waitUntil(p) {
      this._promises.push(Promise.resolve(p));
    }
  }
  class InstallEvent extends ExtendableEvent {}
  class ActivateEvent extends ExtendableEvent {}
  class FetchEvent extends ExtendableEvent {
    constructor(type, init) {
      super(type, init);
      init = init || {};
      this.request = init.request;
      this.clientId = init.clientId || '';
      this.resultingClientId = '';
      this.preloadResponse = Promise.resolve(undefined);
      this._responded = false;
      this._responsePromise = null;
    }
    respondWith(p) {
      if (this._responded) throw new DOMException('FetchEvent already responded', 'InvalidStateError');
      this._responded = true;
      this._responsePromise = Promise.resolve(p);
    }
  }
  global.ExtendableEvent = ExtendableEvent;
  global.InstallEvent = InstallEvent;
  global.ActivateEvent = ActivateEvent;
  global.FetchEvent = FetchEvent;

  class SwCache {
    constructor(name) { this._name = String(name); }
    async match(request) {
      const url = typeof request === 'string' ? new URL(request, location.href).href : request.url;
      const raw = __swHost('cache_match', this._name, url);
      if (!raw) return undefined;
      const meta = JSON.parse(raw);
      return new Response(b64Decode(meta.bodyB64 || ''), {
        status: meta.status || 200,
        headers: { 'content-type': meta.contentType || 'application/octet-stream' }
      });
    }
    async put(request, response) {
      const url = typeof request === 'string' ? new URL(request, location.href).href : request.url;
      const data = await extractResponse(response);
      const ct = (data.headers.find(h => h[0].toLowerCase() === 'content-type') || [])[1] || 'application/octet-stream';
      __swHost('cache_put', this._name, JSON.stringify({ url, status: data.status, contentType: ct }), data.bodyB64);
    }
    async add(request) {
      const resp = await fetch(request);
      if (!resp.ok) throw new TypeError('Request failed with status ' + resp.status);
      return this.put(request, resp);
    }
    async addAll(requests) {
      for (const req of requests || []) await this.add(req);
    }
    async delete(request) {
      const url = typeof request === 'string' ? new URL(request, location.href).href : request.url;
      return __swHost('cache_delete', this._name, url) === '1';
    }
    async keys() {
      const raw = __swHost('cache_keys', this._name);
      return (raw ? JSON.parse(raw) : []).map(u => new Request(u));
    }
  }
  global.caches = {
    async open(name) { return new SwCache(name); },
    async match(request, opts) {
      const url = typeof request === 'string' ? new URL(request, location.href).href : request.url;
      const name = opts && opts.cacheName ? String(opts.cacheName) : '';
      const raw = __swHost('cache_match', name, url);
      if (!raw) return undefined;
      const meta = JSON.parse(raw);
      return new Response(b64Decode(meta.bodyB64 || ''), {
        status: meta.status || 200,
        headers: { 'content-type': meta.contentType || 'application/octet-stream' }
      });
    },
    async has(name) { return __swHost('cache_has', String(name)) === '1'; },
    async delete(name) { return __swHost('cache_drop', String(name)) === '1'; },
    async keys() { const r = __swHost('cache_names'); return r ? JSON.parse(r) : []; }
  };

  const _origAdd = global.addEventListener.bind(global);
  global.addEventListener = function(type, fn, opts) {
    if (type === 'fetch' && typeof fn === 'function') __swHost('has_fetch', '1');
    return _origAdd(type, fn, opts);
  };
  let _onFetchHandler = null;
  Object.defineProperty(global, 'onfetch', {
    configurable: true,
    get() { return _onFetchHandler; },
    set(fn) {
      _onFetchHandler = typeof fn === 'function' ? fn : null;
      if (_onFetchHandler) __swHost('has_fetch', '1');
    }
  });
  global.skipWaiting = () => Promise.resolve();
  global.clients = {
    claim: () => Promise.resolve(),
    matchAll: () => Promise.resolve([]),
    openWindow: () => Promise.resolve(null),
  };

  global.__swDispatchLifecycle = function(kind, scope, scriptUrl) {
    if (!global.registration || global.registration.scope !== scope) {
      global.registration = { scope, scriptURL: scriptUrl, update: () => Promise.resolve(), unregister: () => Promise.resolve(true) };
    }
    const ev = kind === 'install' ? new InstallEvent('install') : new ActivateEvent(kind);
    global.dispatchEvent(ev);
    const prop = global['on' + kind];
    if (typeof prop === 'function') prop.call(global, ev);
    Promise.all(ev._promises).then(
      () => __swHost('lifecycle_done', kind, '1'),
      () => __swHost('lifecycle_done', kind, '0')
    );
  };

  global.__swDispatchFetch = function(reqId, method, url, hdrs) {
    const req = new Request(url, { method: method || 'GET', headers: hdrs || {} });
    const ev = new FetchEvent('fetch', { request: req });
    global.dispatchEvent(ev);
    if (!ev._responded && typeof _onFetchHandler === 'function') _onFetchHandler.call(global, ev);
    if (!ev._responded || !ev._responsePromise) {
      __swHost('fetch_pass', String(reqId));
      return false;
    }
    ev._responsePromise
      .then(extractResponse)
      .then(
        data => __swHost('fetch_reply', String(reqId), JSON.stringify({ status: data.status, headers: data.headers }), data.bodyB64),
        err => __swHost('fetch_err', String(reqId), String(err && err.message ? err.message : err))
      );
    return true;
  };
})(globalThis);
"#;

impl SwWorker {
    /// Starts a dedicated background Service Worker realm and evaluates `source`.
    pub fn new(scope: &str, script_url: &str, source: &str, clock: fn() -> u64) -> Result<Self, Error> {
        let state = Rc::new(RefCell::new(SwBridgeState::default()));
        let bridge_state = Rc::clone(&state);
        let mut doc = Document::new(
            sex_html::dom::Dom::new(),
            script_url,
            (1, 1),
            clock,
        );
        doc.service_worker = Some(Rc::new(move |_, args| {
            handle_sw_host(&bridge_state, args)
        }));
        let mut script = Script::new(doc, Limits::default())?;
        let init_reg = format!(
            "globalThis.registration = {{ scope: {}, scriptURL: {}, update: () => Promise.resolve(), unregister: () => Promise.resolve(true) }};",
            serde_json::to_string(scope).unwrap_or_else(|_| String::from("\"\"")),
            serde_json::to_string(script_url).unwrap_or_else(|_| String::from("\"\"")),
        );
        script.eval(&init_reg, "sw:reg")?;
        script.eval(SW_PRELUDE, "sw:prelude")?;
        script.eval(source, script_url)?;
        Ok(Self {
            scope: String::from(scope),
            script_url: String::from(script_url),
            script,
            state,
            next_fetch_req_id: 1,
            installed: false,
            activated: false,
        })
    }

    /// Returns `true` if `sw.js` registered at least one `'fetch'` listener (`addEventListener` or `onfetch`).
    pub fn has_fetch_listener(&self) -> bool {
        self.state.borrow().has_fetch_listener
    }

    /// Seeds or updates a cache entry inside this Service Worker's `self.caches` view.
    pub fn seed_cache(&mut self, bucket: &str, entry: SwCacheEntry) {
        let mut st = self.state.borrow_mut();
        let entries = st.caches.entry(String::from(bucket)).or_default();
        if let Some(slot) = entries.iter_mut().find(|e| e.url == entry.url) {
            *slot = entry;
        } else {
            entries.push(entry);
        }
    }

    /// Drains cache entries written by `sw.js` (`cache.put` / `cache.addAll`) so the browser host can persist them.
    pub fn drain_cache_puts(&mut self) -> Vec<(String, SwCacheEntry)> {
        core::mem::take(&mut self.state.borrow_mut().dirty_cache_puts)
    }

    /// Drains pending outbound `fetch()` requests initiated inside `sw.js` (e.g. `cache.addAll` or `fetch(event.request)`).
    pub fn take_fetches(&mut self) -> Vec<FetchAsk> {
        core::mem::take(&mut self.script.page_mut().fetches)
    }

    /// Delivers a network response (or status `0` failure) back into `sw.js` for a `FetchAsk`.
    pub fn supply_fetch(
        &mut self,
        ask_id: u32,
        status: u16,
        final_url: &str,
        headers: &str,
        body: Vec<u8>,
    ) -> Result<(), Error> {
        let n = body.len();
        self.script.page_mut().keep_head(ask_id, final_url, headers);
        self.script.page_mut().keep_body(ask_id, status, body);
        self.script.dispatch(&format!("fetched\t{ask_id}\t{status}\t{n}"))?;
        let _ = self.pump_microtasks(4)?;
        Ok(())
    }

    /// Runs `install` or `activate` lifecycle event in the worker realm and pumps microtasks.
    pub fn dispatch_lifecycle(&mut self, kind: &str) -> Result<bool, Error> {
        self.state.borrow_mut().lifecycle_done.remove(kind);
        let call = format!(
            "globalThis.__swDispatchLifecycle({}, {}, {});",
            serde_json::to_string(kind).unwrap_or_else(|_| String::from("\"install\"")),
            serde_json::to_string(&self.scope).unwrap_or_else(|_| String::from("\"\"")),
            serde_json::to_string(&self.script_url).unwrap_or_else(|_| String::from("\"\"")),
        );
        self.script.eval(&call, "sw:lifecycle")?;
        for _ in 0..8 {
            if self.state.borrow().lifecycle_done.contains_key(kind) {
                break;
            }
            if self.script.dispatch("tick")? < 0 {
                break;
            }
        }
        let ok = self
            .state
            .borrow()
            .lifecycle_done
            .get(kind)
            .copied()
            .unwrap_or(true);
        if ok {
            if kind == "install" {
                self.installed = true;
            } else if kind == "activate" {
                self.activated = true;
            }
        }
        Ok(ok)
    }

    /// Begins a `FetchEvent` dispatch and returns the worker-local request id if `respondWith` was invoked.
    pub fn begin_fetch(
        &mut self,
        method: &str,
        url: &str,
        headers: &[(String, String)],
    ) -> Result<Option<u64>, Error> {
        let req_id = self.next_fetch_req_id;
        self.next_fetch_req_id += 1;
        let hdrs_json = serde_json::to_string(headers).unwrap_or_else(|_| String::from("[]"));
        let call = format!(
            "globalThis.__swDispatchFetch({req_id}, {}, {}, {});",
            serde_json::to_string(if method.is_empty() { "GET" } else { method })
                .unwrap_or_else(|_| String::from("\"GET\"")),
            serde_json::to_string(url).unwrap_or_else(|_| String::from("\"\"")),
            hdrs_json,
        );
        self.script.eval(&call, "sw:fetch")?;
        let _ = self.pump_microtasks(4)?;
        let is_pass = matches!(
            self.state.borrow().fetch_replies.get(&req_id),
            Some(Err(why)) if why == "__PASS__"
        );
        if is_pass {
            self.state.borrow_mut().fetch_replies.remove(&req_id);
            return Ok(None);
        }
        Ok(Some(req_id))
    }

    /// Pumps the worker's microtask/timer queue up to `max_ticks` ticks.
    pub fn pump_microtasks(&mut self, max_ticks: usize) -> Result<(), Error> {
        for _ in 0..max_ticks {
            if self.script.dispatch("tick")? < 0 {
                break;
            }
        }
        Ok(())
    }

    /// Takes a completed `FetchEvent.respondWith(...)` outcome if available.
    pub fn take_fetch_reply(&mut self, req_id: u64) -> Option<Result<SwResponse, String>> {
        let out = self.state.borrow_mut().fetch_replies.remove(&req_id)?;
        match out {
            Err(ref s) if s == "__PASS__" => None,
            other => Some(other),
        }
    }

    /// Runs a full synchronous `FetchEvent` cycle using `net_fetch` to satisfy any `fetch(...)` calls inside `sw.js`.
    pub fn dispatch_fetch_with_network(
        &mut self,
        method: &str,
        url: &str,
        headers: &[(String, String)],
        mut net_fetch: impl FnMut(&FetchAsk) -> (u16, String, Vec<u8>),
    ) -> Result<Option<SwResponse>, Error> {
        let Some(req_id) = self.begin_fetch(method, url, headers)? else {
            return Ok(None);
        };
        for _ in 0..16 {
            if let Some(reply) = self.take_fetch_reply(req_id) {
                return match reply {
                    Ok(r) => Ok(Some(r)),
                    Err(_) => Ok(None),
                };
            }
            let asks = self.take_fetches();
            if asks.is_empty() {
                if self.script.dispatch("tick")? < 0 {
                    break;
                }
            } else {
                for ask in asks {
                    let (st, hdrs, body) = net_fetch(&ask);
                    self.supply_fetch(ask.id, st, &ask.url, &hdrs, body)?;
                }
            }
        }
        match self.take_fetch_reply(req_id) {
            Some(Ok(r)) => Ok(Some(r)),
            _ => Ok(None),
        }
    }
}

fn handle_sw_host(state: &Rc<RefCell<SwBridgeState>>, args: &[&str]) -> Option<String> {
    let verb = *args.first()?;
    let a = *args.get(1).unwrap_or(&"");
    let b = *args.get(2).unwrap_or(&"");
    let c = *args.get(3).unwrap_or(&"");
    match verb {
        "realm_check" => Some(String::from("1")),
        "has_fetch" => {
            state.borrow_mut().has_fetch_listener = true;
            Some(String::from("1"))
        }
        "lifecycle_done" => {
            state
                .borrow_mut()
                .lifecycle_done
                .insert(String::from(a), b == "1");
            Some(String::from("1"))
        }
        "fetch_pass" => {
            if let Ok(id) = a.parse::<u64>() {
                state
                    .borrow_mut()
                    .fetch_replies
                    .insert(id, Err(String::from("__PASS__")));
            }
            Some(String::from("1"))
        }
        "fetch_err" => {
            if let Ok(id) = a.parse::<u64>() {
                state
                    .borrow_mut()
                    .fetch_replies
                    .insert(id, Err(String::from(b)));
            }
            Some(String::from("1"))
        }
        "fetch_reply" => {
            let id = a.parse::<u64>().ok()?;
            let meta: Value = serde_json::from_str(b).ok()?;
            let status = meta.get("status").and_then(|v| v.as_u64()).unwrap_or(200) as u16;
            let mut headers = Vec::new();
            if let Some(arr) = meta.get("headers").and_then(|v| v.as_array()) {
                for item in arr {
                    if let Some(pair) = item.as_array() {
                        if let (Some(k), Some(v)) = (
                            pair.first().and_then(|x| x.as_str()),
                            pair.get(1).and_then(|x| x.as_str()),
                        ) {
                            headers.push((String::from(k), String::from(v)));
                        }
                    }
                }
            }
            let body = b64_decode(c).unwrap_or_default();
            state
                .borrow_mut()
                .fetch_replies
                .insert(id, Ok(SwResponse { status, headers, body }));
            Some(String::from("1"))
        }
        "cache_put" => {
            let meta: Value = serde_json::from_str(b).ok()?;
            let url = String::from(meta.get("url").and_then(|v| v.as_str())?);
            let status = meta.get("status").and_then(|v| v.as_u64()).unwrap_or(200) as u16;
            let ct = String::from(
                meta.get("contentType")
                    .and_then(|v| v.as_str())
                    .unwrap_or("application/octet-stream"),
            );
            let body = b64_decode(c).unwrap_or_default();
            let entry = SwCacheEntry {
                url: url.clone(),
                status,
                content_type: ct,
                body,
            };
            let mut st = state.borrow_mut();
            let bucket = st.caches.entry(String::from(a)).or_default();
            if let Some(slot) = bucket.iter_mut().find(|e| e.url == url) {
                *slot = entry.clone();
            } else {
                bucket.push(entry.clone());
            }
            st.dirty_cache_puts.push((String::from(a), entry));
            Some(String::from("1"))
        }
        "cache_match" => {
            let st = state.borrow();
            let find_in = |entries: &[SwCacheEntry]| -> Option<String> {
                let e = entries.iter().find(|e| e.url == b)?;
                Some(
                    serde_json::json!({
                        "status": e.status,
                        "contentType": e.content_type,
                        "bodyB64": b64_encode(&e.body),
                    })
                    .to_string(),
                )
            };
            if a.is_empty() {
                for entries in st.caches.values() {
                    if let Some(hit) = find_in(entries) {
                        return Some(hit);
                    }
                }
                None
            } else {
                st.caches.get(a).and_then(|entries| find_in(entries))
            }
        }
        "cache_delete" => {
            let mut st = state.borrow_mut();
            if let Some(entries) = st.caches.get_mut(a) {
                let before = entries.len();
                entries.retain(|e| e.url != b);
                return Some(String::from(if entries.len() < before { "1" } else { "0" }));
            }
            Some(String::from("0"))
        }
        "cache_keys" => {
            let st = state.borrow();
            let urls: Vec<&str> = st
                .caches
                .get(a)
                .map(|v| v.iter().map(|e| e.url.as_str()).collect())
                .unwrap_or_default();
            Some(serde_json::to_string(&urls).unwrap_or_else(|_| String::from("[]")))
        }
        "cache_has" => Some(String::from(if state.borrow().caches.contains_key(a) {
            "1"
        } else {
            "0"
        })),
        "cache_drop" => Some(String::from(if state.borrow_mut().caches.remove(a).is_some() {
            "1"
        } else {
            "0"
        })),
        "cache_names" => {
            let st = state.borrow();
            let names: Vec<&str> = st.caches.keys().map(|s| s.as_str()).collect();
            Some(serde_json::to_string(&names).unwrap_or_else(|_| String::from("[]")))
        }
        _ => None,
    }
}

const B64_TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

pub fn b64_encode(input: &[u8]) -> String {
    let mut out = String::with_capacity(((input.len() + 2) / 3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = *chunk.get(1).unwrap_or(&0) as u32;
        let b2 = *chunk.get(2).unwrap_or(&0) as u32;
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(B64_TABLE[((n >> 18) & 63) as usize] as char);
        out.push(B64_TABLE[((n >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 {
            B64_TABLE[((n >> 6) & 63) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            B64_TABLE[(n & 63) as usize] as char
        } else {
            '='
        });
    }
    out
}

pub fn b64_decode(input: &str) -> Option<Vec<u8>> {
    let bytes: Vec<u8> = input
        .bytes()
        .filter(|b| !b.is_ascii_whitespace())
        .collect();
    if bytes.len() % 4 != 0 {
        return None;
    }
    let val = |c: u8| -> Option<u32> {
        match c {
            b'A'..=b'Z' => Some((c - b'A') as u32),
            b'a'..=b'z' => Some((c - b'a' + 26) as u32),
            b'0'..=b'9' => Some((c - b'0' + 52) as u32),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    };
    let mut out = Vec::with_capacity((bytes.len() / 4) * 3);
    for chunk in bytes.chunks_exact(4) {
        let a = val(chunk[0])?;
        let b = val(chunk[1])?;
        let pad2 = chunk[2] == b'=';
        let pad3 = chunk[3] == b'=';
        let c = if pad2 { 0 } else { val(chunk[2])? };
        let d = if pad3 { 0 } else { val(chunk[3])? };
        let n = (a << 18) | (b << 12) | (c << 6) | d;
        out.push((n >> 16) as u8);
        if !pad2 {
            out.push(((n >> 8) & 0xff) as u8);
        }
        if !pad3 {
            out.push((n & 0xff) as u8);
        }
    }
    Some(out)
}
