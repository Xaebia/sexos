// SPDX-License-Identifier: GPL-3.0-only
//! Non-blocking media source cache for `qupid-player`.
//!
//! Decouples HTTP Range / progressive streaming and local SexOS file reads from
//! FFmpeg's decoder callbacks so the UI (and PiP gallery browsing) stays 60fps
//! responsive while buffering or seeking. Supports:
//! - HTTP 206 Partial Content (256 KiB chunked range cache with prefetch + LRU eviction)
//! - HTTP 200 OK (progressive/single-shot streams)
//! - HTTP 301/302/303/307/308 redirects (up to 5 hops, common on Stremio/Debrid CDNs)
//! - Direct local SexOS files via `sex_app::files`

use alloc::{
    boxed::Box,
    collections::VecDeque,
    format,
    rc::Rc,
    string::{String, ToString},
    vec::Vec,
};
use core::cell::RefCell;
use sex_app::{files, net, Window};
use sex_media::{Decoder, Player, Source};

const PIECE: u64 = 512 * 1024;
const CACHE_LIMIT: usize = 12 * 1024 * 1024;
const VIDEO_START_BYTES: u64 = PIECE;
const LIVE_START_BYTES: u64 = 128 * 1024;
const AHEAD_BYTES: u64 = 256 * 1024;
const PREFETCH_BYTES: u64 = 4 * PIECE;
const RESUME_BYTES: u64 = 2 * PIECE;
const RETRY_LIMIT: u8 = 6;
const MAX_REDIRECTS: u8 = 5;

struct Chunk {
    start: u64,
    bytes: Vec<u8>,
}

impl Chunk {
    fn end(&self) -> u64 {
        self.start + self.bytes.len() as u64
    }
}

struct Cache {
    pieces: VecDeque<Chunk>,
    bytes: usize,
    total: Option<u64>,
    hint: u64,
    wanted: Option<u64>,
    live: bool,
    eof_reached: bool,
    short: bool,
}

impl Cache {
    fn new(live: bool, total: Option<u64>) -> Self {
        Self {
            pieces: VecDeque::new(),
            bytes: 0,
            total,
            hint: 0,
            wanted: Some(0),
            live,
            eof_reached: false,
            short: false,
        }
    }

    fn find(&self, at: u64) -> Option<&Chunk> {
        self.pieces
            .iter()
            .find(|chunk| chunk.start <= at && at < chunk.end())
    }

    fn reach(&self, at: u64) -> u64 {
        let mut end = at;
        while let Some(chunk) = self.find(end) {
            end = chunk.end();
        }
        end
    }

    fn want(&mut self, at: u64) {
        if self.total.is_none_or(|total| at < total) {
            self.wanted = Some(at);
        }
    }

    fn insert(&mut self, start: u64, bytes: Vec<u8>) {
        if bytes.is_empty() {
            return;
        }
        if let Some(index) = self.pieces.iter().position(|chunk| chunk.start == start) {
            self.bytes -= self.pieces.remove(index).unwrap().bytes.len();
        }
        self.bytes += bytes.len();
        self.pieces.push_back(Chunk { start, bytes });
        while self.bytes > CACHE_LIMIT && self.pieces.len() > 2 {
            // Keep container header (start == 0) and active piece.
            let furthest = self
                .pieces
                .iter()
                .enumerate()
                .filter(|(_, chunk)| chunk.start != 0 && chunk.start != start)
                .max_by_key(|(_, chunk)| chunk.start.abs_diff(self.hint))
                .map(|(index, _)| index)
                .unwrap_or(0);
            self.bytes -= self.pieces.remove(furthest).unwrap().bytes.len();
        }
    }

    fn needed(&mut self) -> Option<u64> {
        if self.eof_reached {
            return None;
        }
        if let Some(at) = self.wanted.take() {
            let start = if self.live { at } else { at / PIECE * PIECE };
            if self.find(at).is_none() && self.total.is_none_or(|total| start < total) {
                return Some(start);
            }
        }
        let edge = self.reach(self.hint);
        (edge - self.hint < PREFETCH_BYTES && self.total.is_none_or(|total| edge < total))
            .then_some(edge)
    }

    fn buffered_bytes(&self) -> u64 {
        self.reach(self.hint).saturating_sub(self.hint)
    }
}

struct BufferedSource(Rc<RefCell<Cache>>);

impl Source for BufferedSource {
    fn len(&self) -> Option<u64> {
        self.0.borrow().total
    }

    fn read_at(&mut self, at: u64, out: &mut [u8]) -> Option<usize> {
        let mut cache = self.0.borrow_mut();
        cache.hint = at;
        if let Some(chunk) = cache.find(at) {
            let offset = (at - chunk.start) as usize;
            let n = out.len().min(chunk.bytes.len() - offset);
            out[..n].copy_from_slice(&chunk.bytes[offset..offset + n]);
            return Some(n);
        }
        if cache.eof_reached || cache.total.is_some_and(|total| at >= total) {
            return Some(0);
        }
        cache.want(at);
        None
    }

    fn available(&self, at: u64) -> u64 {
        let mut cache = self.0.borrow_mut();
        cache.hint = at;
        let edge = cache.reach(at);
        if cache.eof_reached || cache.total.is_some_and(|total| edge >= total) {
            return u64::MAX;
        }
        if edge == at {
            cache.want(at);
        }
        edge - at
    }

    fn ahead(&self) -> u64 {
        AHEAD_BYTES
    }

    fn have(&self, at: u64, len: u64) -> bool {
        let here = self.available(at) >= len;
        self.0.borrow_mut().short = !here;
        here
    }

    fn growing(&self) -> bool {
        self.0.borrow().live
    }
}

struct ActiveRequest {
    at: u64,
    exchange: net::Exchange,
}

struct RemoteStream {
    url: String,
    request: Option<ActiveRequest>,
    retry_at: u64,
    retries: u8,
    redirects: u8,
}

impl RemoteStream {
    fn start(&self, window: &mut Window, at: u64) -> Result<ActiveRequest, net::Error> {
        let range = format!("bytes={}-{}", at, at + PIECE - 1);
        let headers = [("Range", range.as_str())];
        let request = sex_fetch::Request {
            method: "GET",
            url: &self.url,
            headers: &headers,
            body: &[],
            trusted_origin: false,
            referrer: None,
        };
        let exchange = net::Exchange::start(window, &request, None, PIECE as usize)?;
        Ok(ActiveRequest { at, exchange })
    }

    fn cancel(&mut self, window: &mut Window) {
        if let Some(mut req) = self.request.take() {
            req.exchange.cancel(window);
        }
    }

    fn retry(&mut self, cache: &mut Cache, at: u64, message: &str) -> Result<(), String> {
        self.retries += 1;
        if self.retries > RETRY_LIMIT {
            return Err(String::from(message));
        }
        self.retry_at = sex_pdx::get_ticks().saturating_add(160);
        cache.want(at);
        Ok(())
    }

    fn pump(&mut self, window: &mut Window, cache: &Rc<RefCell<Cache>>) -> Result<(), String> {
        // Cancel stale in-flight request if a seek jumped away from it.
        if self.request.as_ref().is_some_and(|req| {
            cache
                .borrow()
                .wanted
                .is_some_and(|at| at < req.at || at >= req.at + PIECE)
        }) {
            self.cancel(window);
            self.retries = 0;
            self.retry_at = 0;
        }

        if self.request.is_none() {
            if sex_pdx::get_ticks() < self.retry_at {
                return Ok(());
            }
            let Some(at) = cache.borrow_mut().needed() else {
                return Ok(());
            };
            match self.start(window, at) {
                Ok(req) => self.request = Some(req),
                Err(err) => {
                    let msg = core::str::from_utf8(net::message(err))
                        .unwrap_or("Media connection failed.");
                    return self.retry(&mut cache.borrow_mut(), at, msg);
                }
            }
        }

        let req = self.request.as_mut().unwrap();
        let begun = sex_pdx::get_ticks();
        let result = loop {
            match req.exchange.poll(window) {
                Ok(false) if req.exchange.idle() == 0 && sex_pdx::get_ticks() - begun < 3 => {}
                Ok(false) => return Ok(()),
                result => break result,
            }
        };

        let req = self.request.take().unwrap();
        let response = result.and_then(|_| req.exchange.finish());
        let mut cache_ref = cache.borrow_mut();
        let response = match response {
            Ok(r) => r,
            Err(err) => {
                let msg =
                    core::str::from_utf8(net::message(err)).unwrap_or("Media download failed.");
                return self.retry(&mut cache_ref, req.at, msg);
            }
        };

        let status = response.head.status;
        // Follow HTTP redirects (common for Stremio / Debrid / CDN stream links).
        if matches!(status, 301 | 302 | 303 | 307 | 308) {
            if let Some(loc) = response.head.get("location") {
                if self.redirects < MAX_REDIRECTS && !loc.is_empty() {
                    self.redirects += 1;
                    self.url = String::from(loc);
                    self.retries = 0;
                    cache_ref.want(req.at);
                    return Ok(());
                }
            }
            return Err(format!("Redirect failed (HTTP {})", status));
        }

        if status == 416 {
            if let Some(size) = response
                .head
                .get("content-range")
                .and_then(|r| r.strip_prefix("bytes */"))
                .and_then(|s| s.parse().ok())
            {
                cache_ref.total = Some(size);
                cache_ref.eof_reached = true;
                return Ok(());
            }
            cache_ref.eof_reached = true;
            return Ok(());
        }

        if status == 503 || status == 408 || status == 429 {
            return self.retry(&mut cache_ref, req.at, "Stream source busy; retrying...");
        }

        if status == 200 {
            // Server ignored Range and returned the full payload (or a progressive chunk).
            let len = response.body.len() as u64;
            cache_ref.total = Some(len);
            cache_ref.eof_reached = true;
            cache_ref.insert(0, response.body);
            self.retries = 0;
            return Ok(());
        }

        if status != 206 {
            return Err(format!("Media stream returned HTTP {}.", status));
        }

        if let Some((start, end, total)) = response
            .head
            .get("content-range")
            .and_then(sex_fetch::pieces::content_range)
        {
            if start == req.at && end >= start && (end - start + 1) == response.body.len() as u64 {
                if let Some(t) = total {
                    cache_ref.total = Some(t);
                }
                cache_ref.insert(start, response.body);
                self.retries = 0;
                return Ok(());
            }
        }

        // Fallback if server returned 206 with valid body but non-standard Content-Range.
        if !response.body.is_empty() {
            let n = response.body.len() as u64;
            if n < PIECE {
                cache_ref.total = Some(req.at + n);
            }
            cache_ref.insert(req.at, response.body);
            self.retries = 0;
            return Ok(());
        }

        Err("Stream returned an invalid range response.".to_string())
    }
}

enum InputKind {
    Remote(RemoteStream),
    LocalFile(Vec<u8>),
}

/// Manages non-blocking source buffering and lazy `sex_media::Player` creation.
pub struct MediaSource {
    input: InputKind,
    cache: Rc<RefCell<Cache>>,
    open_threshold: u64,
    pub max_w: usize,
    pub max_h: usize,
}

impl MediaSource {
    /// Open an HTTP/HTTPS (or localhost Swingers) URL with non-blocking range buffering.
    pub fn open_url(url: &str, live: bool, max_w: usize, max_h: usize) -> Self {
        Self {
            input: InputKind::Remote(RemoteStream {
                url: String::from(url),
                request: None,
                retry_at: 0,
                retries: 0,
                redirects: 0,
            }),
            cache: Rc::new(RefCell::new(Cache::new(live, None))),
            open_threshold: if live { LIVE_START_BYTES } else { VIDEO_START_BYTES },
            max_w: max_w.max(320),
            max_h: max_h.max(180),
        }
    }

    /// Open a local SexOS file using chunked `sex_app::files::read_at` (handles arbitrarily
    /// large movies with bounded RAM via the same 6 MiB LRU piece cache).
    pub fn open_file(window: &mut Window, path: &[u8], max_w: usize, max_h: usize) -> Result<Self, String> {
        let size = files::size(window, path).map_err(|e| {
            core::str::from_utf8(files::message(e))
                .unwrap_or("Could not open local media.")
                .to_string()
        })?;
        if size == 0 {
            return Err("Media file is empty.".to_string());
        }
        Ok(Self {
            input: InputKind::LocalFile(path.to_vec()),
            cache: Rc::new(RefCell::new(Cache::new(false, Some(size)))),
            open_threshold: size.min(VIDEO_START_BYTES),
            max_w: max_w.max(320),
            max_h: max_h.max(180),
        })
    }

    /// Pump non-blocking network or chunked local-file I/O for one tick.
    pub fn pump(&mut self, window: &mut Window) -> Result<(), String> {
        match &mut self.input {
            InputKind::Remote(remote) => remote.pump(window, &self.cache)?,
            InputKind::LocalFile(path) => {
                if let Some(at) = self.cache.borrow_mut().needed() {
                    let mut buf = alloc::vec![0u8; PIECE as usize];
                    let n = files::read_at(window, path, at, &mut buf).map_err(|e| {
                        core::str::from_utf8(files::message(e))
                            .unwrap_or("Local media read failed.")
                            .to_string()
                    })?;
                    buf.truncate(n);
                    if n == 0 {
                        self.cache.borrow_mut().eof_reached = true;
                    } else {
                        self.cache.borrow_mut().insert(at, buf);
                    }
                }
            }
        }
        Ok(())
    }

    /// Cancel any in-flight HTTP request cleanly.
    pub fn cancel(&mut self, window: &mut Window) {
        if let InputKind::Remote(remote) = &mut self.input {
            remote.cancel(window);
        }
    }

    /// Buffer progress percentage (0..=100) while waiting to open the decoder.
    pub fn initial_buffer_pct(&self) -> u8 {
        if self.open_threshold == 0 {
            return 100;
        }
        let c = self.cache.borrow();
        let reached = c.reach(0);
        let target = c.total.map_or(self.open_threshold, |t| t.min(self.open_threshold)).max(1);
        ((reached.saturating_mul(100)) / target).min(100) as u8
    }

    /// Currently cached ahead bytes from the active read head.
    pub fn buffered_ahead(&self) -> u64 {
        self.cache.borrow().buffered_bytes()
    }

    /// True when the decoder recently hit missing bytes (matches Stream Tube's stall detection).
    pub fn starved(&self) -> bool {
        let c = self.cache.borrow();
        !c.eof_reached
            && c.short
            && c.total.is_none_or(|total| c.reach(c.hint) < total)
            && c.buffered_bytes() < AHEAD_BYTES
    }

    /// True once enough bytes have arrived ahead of the decoder to resume smoothly after a stall.
    pub fn rebuffer_ready(&self) -> bool {
        let c = self.cache.borrow();
        c.eof_reached
            || c.total.is_some_and(|total| c.reach(c.hint) >= total)
            || c.buffered_bytes() >= RESUME_BYTES
    }

    /// Once enough initial bytes are buffered, open `sex_media::Decoder` and return `Player`.
    pub fn try_open_player(&mut self) -> Result<Option<Player>, String> {
        let ready = {
            let c = self.cache.borrow();
            let reached = c.reach(0);
            reached >= self.open_threshold
                || c.eof_reached
                || c.total.is_some_and(|t| reached >= t)
        };
        if !ready {
            return Ok(None);
        }
        let src = Box::new(BufferedSource(Rc::clone(&self.cache)));
        let dec = Decoder::open(src)
            .map_err(|e| format!("Stream decode failed ({})", e.0))?;
        let (w, h) = sex_media::fit(
            dec.info.width as usize,
            dec.info.height as usize,
            self.max_w,
            self.max_h,
        );
        let mut player = Player::new(dec, w, h, true, false);
        // Share Stream Tube's anti-stutter policy: drop stale queued frames (>1.5 periods
        // behind a newer due frame) cleanly rather than stutter-bursting.
        player.set_drop_late(true);
        Ok(Some(player))
    }
}
