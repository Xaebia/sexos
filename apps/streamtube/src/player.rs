// SPDX-License-Identifier: GPL-3.0-only
//! Inline playback. The decoder only reads cached bytes; the window's event loop owns HTTP.
use alloc::{
    boxed::Box,
    collections::VecDeque,
    format,
    rc::Rc,
    string::{String, ToString},
    vec,
    vec::Vec,
};
use crate::pipeline::{
    ChunkCache as Cache, FramePacer, PlaybackTelemetry, STREAM_CACHE_BYTES, STREAM_PIECE,
    STREAM_PREFETCH_BYTES,
};
use core::cell::RefCell;
use sex_app::{Window, files, net};
use sex_media::{Decoder, Player, Source, Step};

const PIECE: u64 = STREAM_PIECE;
const CACHE: usize = STREAM_CACHE_BYTES;
const VIDEO_START: u64 = PIECE;
const LIVE_START: u64 = 128 * 1024;
const AHEAD: u64 = 256 * 1024;
const LIVE_AHEAD: u64 = 192 * 1024;
/// How far ahead of the decoder downloads run: 24 MiB (~4-6 s of 4K60 video), so a
/// slow stretch of network is absorbed instead of stalling mid-GOP.
const PREFETCH: u64 = STREAM_PREFETCH_BYTES;
/// Decoder waiting on missing bytes this long: pause the clock and rebuffer.
const STALL_MS: u64 = 300;
/// Rebuffering ends once every track holds this much ahead (or its end).
const RESUME_VIDEO: u64 = 4 * PIECE;
const RESUME_AUDIO: u64 = PIECE;
/// Telemetry log interval during active playback.
const PERF_LOG_MS: u64 = 5_000;
/// Failures in a row (no piece arriving between them) before playback gives up.
const RETRY_LIMIT: u8 = 5;
/// Failures in one playback before it gives up, even with pieces arriving between:
/// a connection that keeps half-working must not hold the network forever.
const FAILURE_BUDGET: u32 = 30;
/// A media request that receives nothing new for this long is dropped and retried,
/// instead of holding the network for the transport's 60 s deadline.
const NET_STALL_MS: u64 = 12_000;

/// The wait before retry `n` (1 = the first): 250 ms doubling to 8 s.
fn backoff_ms(n: u32) -> u64 {
    (250u64 << n.saturating_sub(1).min(5)).min(8_000)
}

pub enum Update {
    Buffering,
    Frame,
    Waiting,
    Paused,
    Ended,
    Failed(String),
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
        if cache.total.is_some_and(|total| at >= total) {
            return Some(0);
        }
        cache.want(at);
        None
    }

    fn available(&self, at: u64) -> u64 {
        let mut cache = self.0.borrow_mut();
        cache.hint = at;
        let edge = cache.reach(at);
        if cache.total.is_some_and(|total| edge >= total) {
            return u64::MAX;
        }
        if edge == at {
            cache.want(at);
        }
        edge - at
    }

    fn have(&self, at: u64, len: u64) -> bool {
        let here = self.available(at) >= len;
        self.0.borrow_mut().short = !here;
        here
    }

    fn ahead(&self) -> u64 {
        if self.0.borrow().live {
            LIVE_AHEAD
        } else {
            AHEAD
        }
    }

    fn growing(&self) -> bool {
        self.0.borrow().live
    }
}

struct Request {
    at: u64,
    url: String,
    redirects: u8,
    exchange: net::Exchange,
    /// Bytes received when they last grew, and when.
    received: usize,
    progress_at: u64,
}

struct Remote {
    url: String,
    kind: &'static str,
    requests: [Option<Request>; 2],
    max_concurrent: usize,
    retry_at: u64,
    /// Failures since the last piece arrived; only a piece resets it.
    retries: u8,
    /// Failures in this playback.
    failures: u32,
    /// The window is hidden: after a failure, no more tries until it is shown.
    hidden: bool,
}

impl Remote {
    fn start(window: &mut Window, at: u64, url: &str, redirects: u8) -> Result<Request, net::Error> {
        let range = format!("bytes={at}-{}", at + PIECE - 1);
        let headers = [("Range", range.as_str())];
        let request = sex_fetch::Request {
            method: "GET",
            url,
            headers: &headers,
            body: &[],
            trusted_origin: false,
            referrer: None,
        };
        let exchange = net::Exchange::start(window, &request, None, PIECE as usize)?;
        Ok(Request {
            at,
            url: url.into(),
            redirects,
            exchange,
            received: 0,
            progress_at: sex_pdx::get_ticks(),
        })
    }

    fn cancel(&mut self, window: &mut Window) {
        for slot in &mut self.requests {
            if let Some(mut request) = slot.take() {
                request.exchange.cancel(window);
            }
        }
    }

    fn cancel_slot(&mut self, window: &mut Window, idx: usize) {
        if let Some(mut request) = self.requests[idx].take() {
            request.exchange.cancel(window);
        }
    }

    fn retry(&mut self, cache: &mut Cache, at: u64, message: &str) -> Result<(), String> {
        self.retries = self.retries.saturating_add(1);
        self.failures += 1;
        if self.retries > RETRY_LIMIT || self.failures > FAILURE_BUDGET {
            sex_pdx::serial_record!(
                "[streamtube.media.failed] track={} offset={} retries={} failures={} error={}",
                self.kind,
                at,
                self.retries,
                self.failures,
                message
            );
            return Err(message.into());
        }
        let wait = backoff_ms(self.retries as u32);
        sex_pdx::serial_record!(
            "[streamtube.media.retry] track={} offset={} retry={} failures={} wait_ms={} error={}",
            self.kind,
            at,
            self.retries,
            self.failures,
            wait,
            message
        );
        self.retry_at = sex_pdx::get_ticks().saturating_add(wait);
        cache.want(at);
        Ok(())
    }

    fn pump(&mut self, window: &mut Window, cache: &Rc<RefCell<Cache>>) -> Result<(), String> {
        // Cancel any in-flight request that was invalidated by a seek.
        if let Some(wanted) = cache.borrow().wanted {
            let covered = self.requests.iter().flatten().any(|r| wanted >= r.at && wanted < r.at + PIECE);
            if !covered {
                for idx in 0..self.max_concurrent {
                    if self.requests[idx].as_ref().is_some_and(|r| wanted < r.at || wanted >= r.at + PIECE) {
                        self.cancel_slot(window, idx);
                    }
                }
            }
        }

        // Fill up to `max_concurrent` pipelined Range slots (2 for video, 1 for audio).
        // Hidden after a failure: hold the retry until the window is shown (playback
        // that is going well goes on, so sound keeps playing).
        if sex_pdx::get_ticks() >= self.retry_at && !(self.hidden && self.retries > 0) {
            for idx in 0..self.max_concurrent {
                if self.requests[idx].is_some() {
                    continue;
                }
                let mut in_flight = [0u64; 2];
                let mut n_flight = 0usize;
                for r in self.requests.iter().flatten() {
                    in_flight[n_flight] = r.at;
                    n_flight += 1;
                }
                let Some(at) = cache.borrow_mut().next_needed(&in_flight[..n_flight]) else {
                    break;
                };
                match Self::start(window, at, &self.url, 0) {
                    Ok(request) => self.requests[idx] = Some(request),
                    Err(error) => {
                        let message = core::str::from_utf8(logged(error))
                            .unwrap_or("Media connection failed.");
                        return self.retry(&mut cache.borrow_mut(), at, message);
                    }
                }
            }
        }

        // Poll all active slots with a bounded 2 ms budget per slot so playback never stalls.
        for idx in 0..self.max_concurrent {
            if self.requests[idx].is_none() {
                continue;
            }
            let begun = sex_pdx::get_ticks();
            let result = {
                let request = self.requests[idx].as_mut().unwrap();
                loop {
                    match request.exchange.poll(window) {
                        Ok(false) if request.exchange.idle() == 0 && sex_pdx::get_ticks() - begun < 2 => {}
                        Ok(false) => {
                            let now = sex_pdx::get_ticks();
                            let received = request.exchange.received();
                            if received != request.received {
                                request.received = received;
                                request.progress_at = now;
                            } else if now.saturating_sub(request.progress_at) >= NET_STALL_MS {
                                let at = request.at;
                                sex_pdx::serial_record!(
                                    "[streamtube.media.stalled] track={} offset={} received={}",
                                    self.kind,
                                    at,
                                    received
                                );
                                self.cancel_slot(window, idx);
                                return self.retry(
                                    &mut cache.borrow_mut(),
                                    at,
                                    "The media server stopped sending.",
                                );
                            }
                            break None;
                        }
                        result => break Some(result),
                    }
                }
            };
            let Some(result) = result else {
                continue;
            };
            let request = self.requests[idx].take().unwrap();
            let response = result.and_then(|_| request.exchange.finish());
            let mut cache_ref = cache.borrow_mut();
            let response = match response {
                Ok(response) => response,
                Err(error) => {
                    let message =
                        core::str::from_utf8(logged(error)).unwrap_or("Media download failed.");
                    return self.retry(&mut cache_ref, request.at, message);
                }
            };
            if let Some(url) = crate::redirect::target(&request.url, &response.head, request.redirects)?
            {
                if request.at == 0 {
                    sex_pdx::serial_record!(
                        "[streamtube.media.redirect] track={} status={} hop={}",
                        self.kind,
                        response.head.status,
                        request.redirects + 1
                    );
                }
                match Self::start(window, request.at, &url, request.redirects + 1) {
                    Ok(next) => self.requests[idx] = Some(next),
                    Err(error) => {
                        let message = core::str::from_utf8(logged(error))
                            .unwrap_or("Media connection failed.");
                        return self.retry(&mut cache_ref, request.at, message);
                    }
                }
                continue;
            }
            if response.head.status == 416 && cache_ref.live {
                if let Some(size) = response
                    .head
                    .get("content-range")
                    .and_then(|range| range.strip_prefix("bytes */"))
                    .and_then(|size| size.parse().ok())
                {
                    cache_ref.total = Some(size);
                    continue;
                }
            }
            if response.head.status == 503 || response.head.status == 408 {
                return self.retry(
                    &mut cache_ref,
                    request.at,
                    "The media server stopped sending bytes.",
                );
            }
            if response.head.status != 206 {
                sex_pdx::serial_record!(
                    "[streamtube.media.http] track={} status={} offset={} retries={}",
                    self.kind,
                    response.head.status,
                    request.at,
                    self.retries
                );
                return Err(format!(
                    "Media server returned HTTP {}.",
                    response.head.status
                ));
            }
            let (start, end, total) = response
                .head
                .get("content-range")
                .and_then(sex_fetch::pieces::content_range)
                .ok_or_else(|| "The media server returned an invalid range.".to_string())?;
            if start != request.at || end - start + 1 != response.body.len() as u64 {
                return Err("The media server returned the wrong bytes.".into());
            }
            if start == PIECE * 2 {
                sex_pdx::serial_record!(
                    "[streamtube.media.range] track={} status=206 offset={} bytes={} total={}",
                    self.kind,
                    start,
                    response.body.len(),
                    total.unwrap_or(0)
                );
            }
            if let Some(total) = total {
                if cache_ref.total.is_some_and(|old| old != total) {
                    return Err("The media changed during playback.".into());
                }
                cache_ref.total = Some(total);
            }
            cache_ref.insert(start, response.body);
            self.retries = 0;
        }
        Ok(())
    }
}

/// A live HLS stream: the playlist's MPEG-TS segments joined into one growing byte
/// stream, which the decoder reads like any other live source.
struct Hls {
    playlist: String,
    next_seq: Option<u64>,
    queue: VecDeque<(u64, String)>,
    ended: bool,
    offset: u64,
    refresh_at: u64,
    target_ms: u64,
    request: Option<(HlsFetch, net::Exchange)>,
    failures: u8,
    /// The window is hidden: after a failure, no more tries until it is shown.
    hidden: bool,
}

#[derive(Clone, Copy, PartialEq)]
enum HlsFetch {
    Playlist,
    Segment(u64),
}

/// How far the stream may run ahead of the decoder. The cache keeps 4 MiB.
const HLS_AHEAD: u64 = 2 * 1024 * 1024;
const HLS_SEGMENT_MAX: usize = 3 * 1024 * 1024;

impl Hls {
    fn get(window: &mut Window, url: &str, max: usize) -> Result<net::Exchange, String> {
        net::Exchange::start(window, &sex_fetch::Request::get(url), None, max).map_err(|e| {
            core::str::from_utf8(logged(e))
                .unwrap_or("Live connection failed.")
                .to_string()
        })
    }

    fn pump(&mut self, window: &mut Window, cache: &Rc<RefCell<Cache>>) -> Result<(), String> {
        let now = sex_pdx::get_ticks();
        if self.request.is_none() && self.hidden && self.failures > 0 {
            return Ok(());
        }
        if self.request.is_none() {
            let hint = cache.borrow().hint;
            if let Some(&(seq, ref url)) = self.queue.front()
                && self.offset < hint + HLS_AHEAD
            {
                let exchange = Self::get(window, url, HLS_SEGMENT_MAX)?;
                self.request = Some((HlsFetch::Segment(seq), exchange));
            } else if !self.ended && now >= self.refresh_at {
                let exchange = Self::get(window, &self.playlist, 512 * 1024)?;
                self.request = Some((HlsFetch::Playlist, exchange));
            } else if self.ended && self.queue.is_empty() {
                cache.borrow_mut().total.get_or_insert(self.offset);
                return Ok(());
            } else {
                return Ok(());
            }
        }
        let (kind, exchange) = self.request.as_mut().unwrap();
        match exchange.poll(window) {
            Ok(false) => return Ok(()),
            Ok(true) => {}
            Err(e) => {
                self.request = None;
                return self.fail(core::str::from_utf8(logged(e)).unwrap_or("Live download failed."));
            }
        }
        let kind = *kind;
        let (_, exchange) = self.request.take().unwrap();
        let reply = match exchange.finish() {
            Ok(reply) if reply.head.status == 200 => reply,
            Ok(reply) => return self.fail(&format!("Live server returned HTTP {}.", reply.head.status)),
            Err(e) => return self.fail(core::str::from_utf8(logged(e)).unwrap_or("Live download failed.")),
        };
        self.failures = 0;
        match kind {
            HlsFetch::Playlist => {
                let text = String::from_utf8_lossy(&reply.body);
                let list = crate::native::hls_media(&text, &self.playlist);
                self.target_ms = list.target_ms;
                self.refresh_at = now + list.target_ms / 2;
                self.ended = list.ended;
                let first = self.next_seq.unwrap_or_else(|| {
                    // Join a live stream three segments from its edge.
                    let count = list.segments.len() as u64;
                    if list.ended { list.sequence } else { list.sequence + count.saturating_sub(3) }
                });
                for (i, url) in list.segments.into_iter().enumerate() {
                    let seq = list.sequence + i as u64;
                    let queued = self.queue.back().map_or(self.next_seq.unwrap_or(first), |(last, _)| last + 1);
                    if seq >= queued {
                        self.queue.push_back((seq, url));
                    }
                }
                if self.next_seq.is_none() {
                    self.next_seq = Some(first);
                    sex_pdx::serial_record!(
                        "[streamtube.live.playlist] first={} queued={} target_ms={} ended={}",
                        first,
                        self.queue.len(),
                        self.target_ms,
                        self.ended
                    );
                }
            }
            HlsFetch::Segment(seq) => {
                self.queue.pop_front();
                self.next_seq = Some(seq + 1);
                let len = reply.body.len() as u64;
                cache.borrow_mut().insert(self.offset, reply.body);
                self.offset += len;
            }
        }
        Ok(())
    }

    fn fail(&mut self, message: &str) -> Result<(), String> {
        self.failures += 1;
        if self.failures > RETRY_LIMIT {
            sex_pdx::serial_record!("[streamtube.live.failed] error={}", message);
            return Err(message.into());
        }
        self.refresh_at = sex_pdx::get_ticks() + backoff_ms(self.failures as u32).max(500);
        Ok(())
    }

    fn cancel(&mut self, window: &mut Window) {
        if let Some((_, mut exchange)) = self.request.take() {
            exchange.cancel(window);
        }
    }
}

enum Input {
    Remote(Remote),
    File(Vec<u8>),
    Hls(Hls),
}

struct Track {
    input: Input,
    cache: Rc<RefCell<Cache>>,
    open_at: u64,
    open_wait: Option<u64>,
    decoder: Option<Decoder>,
}

impl Track {
    fn new(input: Input, live: bool, total: Option<u64>) -> Self {
        Self {
            input,
            cache: Rc::new(RefCell::new(Cache::new(live, total))),
            open_at: if live { LIVE_START } else { VIDEO_START },
            open_wait: None,
            decoder: None,
        }
    }
    fn remote(window: &mut Window, url: &str, live: bool, kind: &'static str) -> Result<Self, String> {
        let first = Remote::start(window, 0, url, 0).map_err(|error| {
            core::str::from_utf8(logged(error))
                .unwrap_or("Media connection failed.")
                .to_string()
        })?;
        // Video streams pipeline 2 concurrent 512 KiB Range requests so 4K60 never starves on RTT.
        let max_concurrent = if kind == "video" && !live { 2 } else { 1 };
        let remote = Remote {
            url: url.into(),
            kind,
            requests: [Some(first), None],
            max_concurrent,
            retry_at: 0,
            retries: 0,
            failures: 0,
            hidden: false,
        };
        let playback = Self::new(Input::Remote(remote), live, None);
        playback.cache.borrow_mut().wanted = None;
        Ok(playback)
    }

    /// Bytes held ahead of where the decoder reads, `u64::MAX` once that reaches the end.
    fn ahead(&self) -> u64 {
        let cache = self.cache.borrow();
        let edge = cache.reach(cache.hint);
        if cache.total.is_some_and(|total| edge >= total) { u64::MAX } else { edge - cache.hint }
    }

    fn set_hidden(&mut self, hidden: bool) {
        match &mut self.input {
            Input::Remote(net) => {
                net.hidden = hidden;
                if !hidden {
                    // Shown again: a held retry goes now, its count kept.
                    net.retry_at = 0;
                }
            }
            Input::Hls(hls) => {
                hls.hidden = hidden;
                if !hidden {
                    hls.refresh_at = 0;
                }
            }
            Input::File(_) => {}
        }
    }

    /// The decoder is waiting on bytes that have not arrived (not for live streams,
    /// whose edge is the broadcast itself).
    fn starved(&self) -> bool {
        !self.cache.borrow().live && (self.cache.borrow().short || self.ahead() == 0)
    }

    fn pump(&mut self, window: &mut Window) -> Result<(), String> {
        match &mut self.input {
            Input::Remote(net) => net.pump(window, &self.cache),
            Input::Hls(hls) => hls.pump(window, &self.cache),
            Input::File(path) => {
                let mut cache = self.cache.borrow_mut();
                let Some(at) = cache.needed() else {
                    return Ok(());
                };
                let count = cache.total.unwrap().saturating_sub(at).min(PIECE) as usize;
                let mut bytes = vec![0; count];
                let got = files::read_at(window, path, at, &mut bytes)
                    .map_err(|_| "Could not read saved media.".to_string())?;
                if got != count {
                    return Err("Saved media changed during playback.".into());
                }
                cache.insert(at, bytes);
                Ok(())
            }
        }
    }

    fn start_decoder(&mut self) -> Result<bool, String> {
        let (header, ready) = {
            let cache = self.cache.borrow();
            let n = cache.reach(0);
            let waiting = self.open_wait.is_some_and(|at| cache.find(at).is_none());
            (
                n,
                !waiting && (n >= self.open_at || cache.total.is_some_and(|size| n >= size)),
            )
        };
        if !ready {
            return Ok(false);
        }
        match Decoder::open(Box::new(BufferedSource(self.cache.clone()))) {
            Ok(decoder) => {
                self.decoder = Some(decoder);
                Ok(true)
            }
            Err(error) => {
                let mut message = [0; 128];
                let message = error.text(&mut message).to_string();
                let mut cache = self.cache.borrow_mut();
                if let Some(at) = cache.wanted.filter(|_| header < CACHE as u64) {
                    // An index can point beyond the bytes that made the container recognizable.
                    // Wait for the requested piece, then retry from the preserved header.
                    self.open_at = header;
                    self.open_wait = Some(at);
                    return Ok(false);
                }
                if header < PREFETCH && cache.total.is_none_or(|size| header < size) {
                    cache.hint = header;
                    cache.want(header);
                    self.open_at = header.saturating_add(PIECE);
                    self.open_wait = Some(header);
                    return Ok(false);
                }
                Err(format!("Could not decode media ({message})."))
            }
        }
    }
}
pub struct Playback {
    primary: Track,
    audio: Option<Track>,
    player: Option<Player>,
    position: u64,
    shown: bool,
    pause: bool,
    volume: u8,
    muted: bool,
    speed: u32,

    source_quality: Option<(u32, u32)>,
    queued_seek: Option<u64>,
    high_resolution: bool,
    /// When the decoder first found its bytes missing, and whether playback is paused
    /// to rebuffer (the person's own pause is `pause`).
    stall_since: Option<u64>,
    rebuffering: Option<u64>,
    pacer: FramePacer,
    last_perf_log: u64,
}

impl Playback {
    fn new(primary: Track, audio: Option<Track>) -> Self {
        Self {
            primary,
            audio,
            player: None,
            position: 0,
            shown: false,
            pause: false,
            volume: 100,
            muted: false,
            speed: 100,

            source_quality: None,
            queued_seek: None,
            high_resolution: false,
            stall_since: None,
            rebuffering: None,
            pacer: FramePacer::new(60, 1),
            last_perf_log: sex_pdx::get_ticks(),
        }
    }

    pub fn open(
        window: &mut Window,
        url: &str,
        audio_url: Option<&str>,
        live: bool,
    ) -> Result<Self, String> {
        let mut primary = Track::remote(window, url, live, "video")?;
        let audio = match audio_url
            .map(|url| Track::remote(window, url, false, "audio"))
            .transpose()
        {
            Ok(audio) => audio,
            Err(error) => {
                if let Input::Remote(remote) = &mut primary.input {
                    remote.cancel(window);
                }
                return Err(error);
            }
        };
        Ok(Self::new(primary, audio))
    }

    /// A live (or just-ended live) HLS stream of MPEG-TS segments.
    pub fn open_hls(playlist: &str) -> Self {
        let hls = Hls {
            playlist: playlist.into(),
            next_seq: None,
            queue: VecDeque::new(),
            ended: false,
            offset: 0,
            refresh_at: 0,
            target_ms: 5000,
            request: None,
            failures: 0,
            hidden: false,
        };
        let track = Track::new(Input::Hls(hls), true, None);
        track.cache.borrow_mut().wanted = None;
        Self::new(track, None)
    }

    /// A saved video with its separately saved sound track.
    pub fn open_files(window: &mut Window, video: &[u8], audio: &[u8]) -> Result<Self, String> {
        let mut playback = Self::open_file(window, video)?;
        let size = files::size(window, audio).map_err(|_| "Could not open saved sound.".to_string())?;
        playback.audio = Some(Track::new(Input::File(audio.to_vec()), false, Some(size)));
        Ok(playback)
    }

    pub fn open_file(window: &mut Window, path: &[u8]) -> Result<Self, String> {
        let size = files::size(window, path).map_err(|error| {
            core::str::from_utf8(files::message(error))
                .unwrap_or("Could not open saved media.")
                .to_string()
        })?;
        if size == 0 {
            return Err("Saved media is empty.".into());
        }
        Ok(Self::new(
            Track::new(Input::File(path.to_vec()), false, Some(size)),
            None,
        ))
    }

    pub fn cancel(&mut self, window: &mut Window) {
        if self.pacer.telemetry.frames_presented > 0 {
            self.log_perf("total");
        }
        for track in core::iter::once(&mut self.primary).chain(self.audio.iter_mut()) {
            match &mut track.input {
                Input::Remote(remote) => remote.cancel(window),
                Input::Hls(hls) => hls.cancel(window),
                Input::File(_) => {}
            }
        }
        self.player = None;
    }

    /// Optimal milliseconds to sleep before the next `step()` call (sub-ms aware).
    /// Returns 0 when a frame is due immediately, 1 when due within 2 ms, up to 8 ms when idle.
    pub fn next_wake_ms(&mut self) -> u64 {
        let Some(player) = self.player.as_mut() else {
            return 2;
        };
        if self.rebuffering.is_some() || player.paused() || player.ended() {
            return 10;
        }
        match player.next_due_in_us() {
            Some(0) => 0,
            Some(us) if us <= 2_000 => 1,
            Some(us) => ((us - 1_000) / 1_000).clamp(1, 8),
            None => 1,
        }
    }

    pub fn record_present_busy(&mut self) {
        self.pacer.record_drop_busy();
    }

    #[allow(dead_code)]
    pub fn telemetry(&self) -> PlaybackTelemetry {
        self.player.as_ref().map_or(self.pacer.telemetry, |p| {
            let mut t = p.telemetry();
            t.frames_dropped_busy = self.pacer.telemetry.frames_dropped_busy;
            t.rebuffer_count = self.pacer.telemetry.rebuffer_count;
            t
        })
    }

    fn log_perf(&self, tag: &str) {
        let t = self.telemetry();
        sex_pdx::serial_record!(
            "[streamtube.perf.{}] fps_x100={} shown={} drop_late={} drop_busy={} dec_avg_us={} dec_max_us={} jitter_avg_us={} jitter_max_us={} ring={}/{} rebuffers={}",
            tag,
            t.measured_fps_x100,
            t.frames_presented,
            t.frames_dropped_late,
            t.frames_dropped_busy,
            t.decode_avg_us(),
            t.decode_us_max,
            t.jitter_avg_us(),
            t.present_jitter_us_max,
            t.ring_depth,
            t.ring_cap,
            t.rebuffer_count
        );
        if let Some(player) = self.player.as_ref() {
            let (w, h) = player.size();
            sex_pdx::serial_record!("{}", t.format_media_4k60_line("streamtube", w, h));
        }
    }

    pub fn step(&mut self, window: &mut Window) -> Update {
        let mut ready = true;
        for track in core::iter::once(&mut self.primary).chain(self.audio.iter_mut()) {
            if let Err(error) = track.pump(window) {
                return Update::Failed(error);
            }
            if self.player.is_none() && track.decoder.is_none() {
                match track.start_decoder() {
                    Ok(opened) => ready &= opened,
                    Err(error) => return Update::Failed(error),
                }
            }
        }
        if !ready {
            return Update::Buffering;
        }
        if self.player.is_none() {
            let decoder = self.primary.decoder.take().unwrap();
            let viewport = window.size();
            let info = &decoder.info;
            let (width, height) = if info.width > 0 && info.height > 0 {
                let (numerator, denominator) = info.fps;
                self.pacer = FramePacer::new(numerator, denominator);
                let fps = numerator
                    .saturating_add(denominator / 2)
                    .checked_div(denominator)
                    .unwrap_or(0);
                self.source_quality = Some((info.height, fps));
                // Match viewport directly up to 1080p (or 4K when high_resolution on 4K display)
                // so blit_contained_fast hits the 1:1 row-memcpy path with zero double-scaling.
                let (max_w, max_h) = if self.high_resolution {
                    (viewport.0.clamp(1280, 3840), viewport.1.clamp(720, 2160))
                } else {
                    (viewport.0.clamp(960, 1920), viewport.1.clamp(540, 1080))
                };
                sex_media::fit(info.width as usize, info.height as usize, max_w, max_h)
            } else {
                (0, 0)
            };
            sex_pdx::serial_record!(
                "[streamtube.player.opened] format={} video={} src={}x{} out={}x{} audio={} hz={} live={}",
                info.format,
                info.video_codec,
                info.width,
                info.height,
                width,
                height,
                info.audio_codec,
                info.sample_rate,
                self.primary.cache.borrow().live as u8
            );
            let mut player = if let Some(audio) = &mut self.audio {
                let audio = audio.decoder.take().unwrap();
                sex_pdx::serial_record!(
                    "[streamtube.native.pair] audio={} hz={}",
                    audio.info.audio_codec,
                    audio.info.sample_rate
                );
                Player::pair(decoder, audio, width, height, true, self.pause)
            } else {
                Player::new(decoder, width, height, true, self.pause)
            };
            player.set_drop_late(true);
            player.set_volume(self.volume);
            player.set_muted(self.muted);
            player.set_speed(self.speed);
            if let Some(ms) = self.queued_seek.take().filter(|ms| *ms != 0) {
                player.seek(ms);
            }
            self.last_perf_log = sex_pdx::get_ticks();
            self.player = Some(player);
        }
        // The download fell behind: hold the clock until a few seconds are here again,
        // rather than letting the picture drift ever later behind the sound.
        let now = sex_pdx::get_ticks();
        let tracks = || core::iter::once(&self.primary).chain(self.audio.iter());
        let starved = tracks().any(Track::starved);
        let player = self.player.as_mut().unwrap();
        if let Some(since) = self.rebuffering {
            let ready = self.primary.ahead() >= RESUME_VIDEO
                && self.audio.as_ref().is_none_or(|a| a.ahead() >= RESUME_AUDIO);
            if !ready {
                return Update::Buffering;
            }
            sex_pdx::serial_record!("[streamtube.rebuffer.done] ms={}", now.saturating_sub(since));
            self.rebuffering = None;
            self.stall_since = None;
            if !self.pause {
                player.play();
            }
        } else if starved && !player.paused() {
            let since = *self.stall_since.get_or_insert(now);
            if now.saturating_sub(since) >= STALL_MS {
                sex_pdx::serial_record!(
                    "[streamtube.rebuffer.start] at_ms={} video_ahead={} audio_ahead={}",
                    player.time_ms().max(0),
                    self.primary.ahead().min(u32::MAX as u64),
                    self.audio.as_ref().map_or(0, |a| a.ahead().min(u32::MAX as u64))
                );
                player.pause();
                self.pacer.telemetry.rebuffer_count += 1;
                self.rebuffering = Some(now);
                return Update::Buffering;
            }
        } else {
            self.stall_since = None;
        }
        let prev_dropped = player.dropped_late();
        let step = player.step();
        let new_dropped = player.dropped_late();
        for _ in prev_dropped..new_dropped {
            self.pacer.record_drop_late();
        }
        self.pacer.telemetry.ring_depth = player.queue_len().min(u16::MAX as usize) as u16;
        self.pacer.telemetry.ring_cap = player.queue_cap().min(u16::MAX as usize) as u16;
        let dec_us = player.last_decode_us();
        if dec_us > 0 {
            self.pacer.record_decode_us(dec_us);
        }
        self.position = player.time_ms().max(0) as u64;
        if let Some(error) = player.error() {
            let mut text = [0; 128];
            return Update::Failed(format!("Playback failed ({})", error.text(&mut text)));
        }
        match step {
            Step::Picture { n, at_ms } => {
                self.shown = true;
                let wall_us = sex_media::monotonic_us() as i64;
                self.pacer.record_present(wall_us, player.last_late_us());
                let _ = player.evaluate_present(true);
                if n < 3 || n % 150 == 0 {
                    sex_pdx::serial_record!(
                        "[streamtube.player.frame] n={} ms={} pcm_played={} worst_late_ms={}",
                        n,
                        at_ms,
                        player.played(),
                        player.late_ms
                    );
                }
                if now.saturating_sub(self.last_perf_log) >= PERF_LOG_MS {
                    self.last_perf_log = now;
                    self.log_perf("live");
                }
                Update::Frame
            }
            Step::Wait { .. } => Update::Waiting,
            Step::Paused => Update::Paused,
            Step::Ended => {
                self.log_perf("total");
                Update::Ended
            }
        }
    }

    pub fn picture(&self) -> Option<(&[u32], usize, usize)> {
        let player = self.player.as_ref()?;
        let (width, height) = player.size();
        let picture = player.picture();
        (self.shown && width > 0 && height > 0 && picture.len() == width * height)
            .then_some((picture, width, height))
    }

    pub fn position_ms(&self) -> u64 {
        self.position
    }

    pub fn duration_ms(&self) -> u64 {
        self.player.as_ref().map_or(0, Player::duration_ms)
    }

    pub fn paused(&self) -> bool {
        if self.rebuffering.is_some() {
            return self.pause;
        }
        self.player.as_ref().map_or(self.pause, Player::paused)
    }

    pub fn toggle_pause(&mut self) {
        // While rebuffering the clock is held: only the person's wish changes, and
        // playing resumes (or not) when the bytes are here.
        if self.rebuffering.is_some() {
            self.pause = !self.pause;
            return;
        }
        self.pause = !self.paused();
        if let Some(player) = self.player.as_mut() {
            if self.pause {
                player.pause();
            } else {
                player.play();
            }
        }
    }

    pub fn seek(&mut self, ms: u64) {
        if !self.primary.cache.borrow().live {
            if let Some(player) = self.player.as_mut() {
                player.seek(ms);
            } else {
                self.queued_seek = Some(ms);
            }
        }
    }

    pub fn set_high_resolution(&mut self, enabled: bool) {
        self.high_resolution = enabled;
    }

    pub fn source_quality(&self) -> Option<(u32, u32)> {
        self.source_quality
    }

    /// The window was hidden or shown: while hidden, a failing download holds its
    /// retries (playback that is going well goes on, so sound keeps playing).
    pub fn set_hidden(&mut self, hidden: bool) {
        self.primary.set_hidden(hidden);
        if let Some(audio) = self.audio.as_mut() {
            audio.set_hidden(hidden);
        }
        sex_pdx::serial_record!("[streamtube.hidden] hidden={}", hidden as u8);
    }

    pub fn set_volume(&mut self, volume: u8) {
        self.volume = volume.min(100);
        if let Some(player) = self.player.as_mut() {
            player.set_volume(self.volume);
        }
    }

    pub fn set_muted(&mut self, muted: bool) {
        self.muted = muted;
        if let Some(player) = self.player.as_mut() {
            player.set_muted(muted);
        }
    }

    pub fn set_speed(&mut self, speed: u32) {
        self.speed = speed.clamp(25, 400);
        if let Some(player) = self.player.as_mut() {
            player.set_speed(self.speed);
        }
    }
}

/// A network failure's text, also written to the serial log.
fn logged(error: net::Error) -> &'static [u8] {
    sex_pdx::serial_record!("[streamtube.player.net.failed] error={:?}", error);
    net::message(error)
}
