// SPDX-License-Identifier: GPL-3.0-only
//! Video and sound for SexOS programs. FFmpeg (libavformat, libavcodec, libswscale,
//! libswresample) runs inside the calling program's own confinement, linked against
//! sex-libc: the C code reads the file only through a [`Source`], so it holds exactly
//! what the program holds. A hostile file can only crash that program.
//!
//! - [`Decoder`] opens a stream and gives its pictures (scaled to any size, as
//!   0x00RRGGBB) and its sound (48 kHz stereo i16) in order.
//! - [`Player`] plays one: sound goes to the program's sound ring, and the sound
//!   card's clock paces the pictures (ticks pace them when there is no sound). It never
//!   waits: call [`Player::step`] often, from a program's own loop or a browser's.
//!
//! Formats: MP4/MOV, Matroska/WebM, Ogg, MP3, AAC, FLAC and WAV, with H.264, HEVC,
//! VP8, VP9, MPEG-4 and AV1 (dav1d) video and AAC, MP3, Opus, Vorbis, FLAC and PCM sound. A build
//! without FFmpeg (see build.rs) refuses every file as unsupported.
#![no_std]

extern crate alloc;
extern crate sex_libc;

use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::vec::Vec;
#[allow(unused_imports)]
use core::ffi::{c_char, c_int, c_void};
use sex_app::sound::{Sound, RATE};

mod source;
pub mod subtitles;
pub use source::{Source, Growing, AHEAD, NEAR};
pub mod recording;
pub mod export;
pub mod live;
pub use sex_episodes::{episodes, segments};
pub mod audio_dsp;
pub mod bench;
pub mod frames;
pub mod hw_decode;
pub use sex_scanout_pacing as scanout_pacing;
pub use sex_scanout_pacing::{
    FramePacer, FrameRing, HwDecodeBackend, HwDecodeProbe, PaceDecision, PlaybackTelemetry,
    PresentAction, SharedPresentGate,
};

/// FFmpeg's error number, with its text through [`Error::text`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Error(pub i32);

impl Error {
    /// No FFmpeg in this build.
    pub const UNSUPPORTED: Error = Error(-0x5355_5050);
    pub const NO_MEMORY: Error = Error(-12);
    /// FFmpeg's words for it, such as "Invalid data found when processing input".
    pub fn text(self, buf: &mut [u8]) -> &str {
        if self == Error::UNSUPPORTED {
            let t = b"this build has no video or sound decoder";
            let n = t.len().min(buf.len());
            buf[..n].copy_from_slice(&t[..n]);
            return core::str::from_utf8(&buf[..n]).unwrap_or("");
        }
        if buf.is_empty() { return ""; }
        ffi::error(self.0, buf);
        let n = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
        core::str::from_utf8(&buf[..n]).unwrap_or("?")
    }
}

/// What a stream holds.
#[derive(Clone, Debug, Default)]
pub struct Info {
    /// 0 when there are no pictures.
    pub width: u32,
    pub height: u32,
    /// Pictures per second, as a fraction; 0/0 when unknown.
    pub fps: (u32, u32),
    /// 0 when unknown.
    pub duration_ms: u64,
    pub video_codec: Name,
    /// 0 when there is no sound.
    pub sample_rate: u32,
    pub channels: u32,
    pub audio_codec: Name,
    pub format: Name,
}

/// A short name from FFmpeg, such as "h264" or "matroska,webm" (at most 15 bytes).
#[derive(Clone, Copy, Default)]
pub struct Name([u8; 16]);

impl Name {
    pub fn as_str(&self) -> &str {
        let n = self.0.iter().position(|&c| c == 0).unwrap_or(16);
        core::str::from_utf8(&self.0[..n]).unwrap_or("?")
    }
}

impl core::fmt::Debug for Name {
    fn fmt(&self, f: &mut core::fmt::Formatter) -> core::fmt::Result { f.write_str(self.as_str()) }
}
impl core::fmt::Display for Name {
    fn fmt(&self, f: &mut core::fmt::Formatter) -> core::fmt::Result { f.write_str(self.as_str()) }
}

/// Microsecond-precision result of [`Decoder::next_us`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NextUs {
    Picture { at_us: i64 },
    Sound { frames: usize, at_us: i64 },
    Later,
    End,
}

/// What [`Decoder::next`] gave.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Next {
    /// A picture is in `out`; its time from the stream's start, or -1.
    Picture { at_ms: i64 },
    /// `frames` frames of sound are in `pcm`.
    Sound { frames: usize, at_ms: i64 },
    /// Nothing until more of a growing stream arrives (it ran out at a segment's end).
    Later,
    End,
}

#[cfg(ffmpeg)]
mod ffi {
    use core::ffi::{c_char, c_int, c_void};
    #[repr(C)]
    pub struct RawInfo {
        pub width: c_int,
        pub height: c_int,
        pub fps_num: c_int,
        pub fps_den: c_int,
        pub duration_ms: i64,
        pub codec: [c_char; 16],
        pub sample_rate: c_int,
        pub channels: c_int,
        pub audio_codec: [c_char; 16],
        pub format: [c_char; 16],
    }
    pub type ReadFn = unsafe extern "C" fn(*mut c_void, *mut u8, c_int) -> c_int;
    pub type SeekFn = unsafe extern "C" fn(*mut c_void, i64, c_int) -> i64;
    pub type HaveFn = unsafe extern "C" fn(*mut c_void, i64, i64) -> c_int;
    extern "C" {
        pub fn sx_open(opaque: *mut c_void, read: ReadFn, seek: SeekFn, info: *mut RawInfo, err: *mut c_int, growing: c_int) -> *mut c_void;
        pub fn sx_next(s: *mut c_void, out: *mut u32, w: c_int, h: c_int, pcm: *mut i16, cap: c_int,
                       frames: *mut c_int, at_ms: *mut i64) -> c_int;
        pub fn sx_next_us(s: *mut c_void, out: *mut u32, w: c_int, h: c_int, pcm: *mut i16, cap: c_int,
                          frames: *mut c_int, at_us: *mut i64) -> c_int;
        pub fn sx_seek(s: *mut c_void, ms: i64) -> c_int;
        pub fn sx_set_have(s: *mut c_void, have: HaveFn);
        pub fn sx_lost(s: *mut c_void) -> c_int;
        pub fn sx_sample_here(s: *mut c_void) -> c_int;
        pub fn sx_tag(s: *mut c_void, key: *const c_char, out: *mut c_char, cap: c_int) -> c_int;
        pub fn sx_audio_tracks(s: *mut c_void, current: *mut c_int) -> c_int;
        pub fn sx_set_audio_track(s: *mut c_void, n: c_int) -> c_int;
        pub fn sx_chapter(s: *mut c_void, n: c_int, out: *mut c_char, cap: c_int, start_ms: *mut i64) -> c_int;
        pub fn sx_close(s: *mut c_void);
        fn sx_error(err: c_int, buf: *mut c_char, len: c_int);
    }
    pub fn error(err: i32, buf: &mut [u8]) {
        unsafe { sx_error(err, buf.as_mut_ptr().cast(), buf.len() as c_int) };
    }
}

#[cfg(not(ffmpeg))]
mod ffi {
    pub fn error(_: i32, buf: &mut [u8]) { buf[0] = 0; }
}

/// The source with FFmpeg's read position, at a fixed address for the C callbacks.
#[cfg_attr(not(ffmpeg), allow(dead_code))]
struct Io {
    src: Box<dyn Source>,
    at: u64,
}

#[cfg(ffmpeg)]
const AVERROR_EOF: c_int = -0x2046_4f45; // FFERRTAG('E','O','F',' ')
#[cfg(ffmpeg)]
const AVERROR_EIO: c_int = -5;
#[cfg(ffmpeg)]
const AVSEEK_SIZE: c_int = 0x10000;

#[cfg(ffmpeg)]
unsafe extern "C" fn io_read(opaque: *mut c_void, buf: *mut u8, size: c_int) -> c_int {
    let io = unsafe { &mut *opaque.cast::<Io>() };
    if io.src.len().is_some_and(|len| io.at >= len) || size <= 0 {
        return AVERROR_EOF;
    }
    let out = unsafe { core::slice::from_raw_parts_mut(buf, size as usize) };
    match io.src.read_at(io.at, out) {
        Some(0) => AVERROR_EOF,
        Some(n) => { io.at += n as u64; n as c_int }
        None => AVERROR_EIO,
    }
}

/// Whether `len` bytes from `pos` are here (asking for them if not), so the demuxer
/// never starts a sample it cannot finish.
#[cfg(ffmpeg)]
unsafe extern "C" fn io_have(opaque: *mut c_void, pos: i64, len: i64) -> c_int {
    let io = unsafe { &mut *opaque.cast::<Io>() };
    if pos < 0 || len <= 0 { return 1; }
    let (pos, len) = (pos as u64, len as u64);
    if io.src.len().is_some_and(|total| pos >= total) { return 1; }
    let want = io.src.len().map_or(len, |total| len.min(total - pos));
    io.src.have(pos, want) as c_int
}

#[cfg(ffmpeg)]
unsafe extern "C" fn io_seek(opaque: *mut c_void, offset: i64, whence: c_int) -> i64 {
    let io = unsafe { &mut *opaque.cast::<Io>() };
    let len = io.src.len().map(|l| l as i64);
    if whence & AVSEEK_SIZE != 0 {
        return len.unwrap_or(-1);
    }
    let base = match (whence & 3, len) { (0, _) => 0, (1, _) => io.at as i64, (2, Some(l)) => l, _ => return -1 };
    let to = base + offset;
    if to < 0 || len.is_some_and(|l| to > l) {
        return -1;
    }
    io.at = to as u64;
    to
}

/// An open stream.
pub struct Decoder {
    #[allow(dead_code)]
    s: *mut c_void,
    io: Box<Io>,
    pub info: Info,
    /// The stream ended where another will follow (`Source::next_stream`).
    parked: bool,
    /// A read found its bytes not here yet; go on once they are.
    #[allow(dead_code)]
    stalled: bool,
    /// The last seek, until a frame comes from it: a stalled read after it lost its
    /// place in the demuxer, so it is done again.
    #[allow(dead_code)]
    sought: Option<u64>,
    /// Packets FFmpeg lost to bytes that had not arrived, as last logged.
    #[allow(dead_code)]
    lost: c_int,
    /// The last read waited for a sample still arriving (`sx_next` 4).
    #[allow(dead_code)]
    waiting: bool,
}

#[cfg_attr(not(ffmpeg), allow(dead_code))]
fn name(raw: &[c_char; 16]) -> Name {
    let mut n = [0u8; 16];
    for (d, s) in n.iter_mut().zip(raw.iter()).take(15) { *d = *s as u8; }
    Name(n)
}

impl Decoder {
    /// Open a stream: its container and codecs must be among those built in.
    /// A growing source should have [`AHEAD`] bytes (or all of them) first.
    pub fn open(src: Box<dyn Source>) -> Result<Decoder, Error> {
        Self::open_io(Box::new(Io { src, at: 0 }))
    }

    /// Whether decoding can go on without reading past what has arrived.
    pub fn ready(&self) -> bool {
        #[cfg(ffmpeg)]
        if self.waiting && !self.s.is_null() && unsafe { ffi::sx_sample_here(self.s) } == 0 {
            return false;
        }
        source::ready_to_decode(self.io.src.as_ref(), self.io.at, self.parked,
                                self.stalled, self.sought.is_some())
    }

    #[cfg(not(ffmpeg))]
    fn open_io(_: Box<Io>) -> Result<Decoder, Error> { Err(Error::UNSUPPORTED) }

    #[cfg(ffmpeg)]
    fn open_io(mut io: Box<Io>) -> Result<Decoder, Error> {
        let (s, info) = Self::open_raw(&mut io)?;
        Ok(Decoder { s, io, info, parked: false, stalled: false, sought: None, lost: 0, waiting: false })
    }

    /// Opens FFmpeg on `io`, which must stay where it is while the stream is open.
    #[cfg(ffmpeg)]
    fn open_raw(io: &mut Io) -> Result<(*mut c_void, Info), Error> {
        init_libc();
        let mut raw: ffi::RawInfo = unsafe { core::mem::zeroed() };
        let mut err = 0;
        let opaque: *mut Io = io;
        let growing = io.src.growing() as c_int;
        let s = unsafe { ffi::sx_open(opaque.cast(), io_read, io_seek, &mut raw, &mut err, growing) };
        if s.is_null() {
            return Err(Error(err));
        }
        unsafe { ffi::sx_set_have(s, io_have) };
        let pos = |v: c_int| v.max(0) as u32;
        let info = Info {
            width: pos(raw.width),
            height: pos(raw.height),
            fps: if raw.fps_num > 0 && raw.fps_den > 0 { (raw.fps_num as u32, raw.fps_den as u32) } else { (0, 0) },
            duration_ms: raw.duration_ms.max(0) as u64,
            video_codec: name(&raw.codec),
            sample_rate: pos(raw.sample_rate),
            channels: pos(raw.channels),
            audio_codec: name(&raw.audio_codec),
            format: name(&raw.format),
        };
        Ok((s, info))
    }

    /// The next picture or piece of sound with microsecond PTS precision.
    #[cfg(ffmpeg)]
    pub fn next_us(&mut self, out: &mut [u32], w: usize, h: usize, pcm: &mut [[i16; 2]]) -> Result<NextUs, Error> {
        assert!(out.len() >= w * h);
        if self.parked { return self.go_on_us(out, w, h, pcm); }
        if self.s.is_null() { return Err(Error::UNSUPPORTED); }
        if core::mem::take(&mut self.stalled) {
            if let Some(ms) = self.sought {
                let r = unsafe { ffi::sx_seek(self.s, ms as i64) };
                if r < 0 { return Err(Error(r)); }
            }
        }
        let (mut frames, mut at_us): (c_int, i64) = (0, -1);
        self.waiting = false;
        let r = unsafe {
            ffi::sx_next_us(self.s, out.as_mut_ptr(), w as c_int, h as c_int, pcm.as_mut_ptr().cast(),
                            pcm.len() as c_int, &mut frames, &mut at_us)
        };
        match r {
            0 => self.go_on_us(out, w, h, pcm),
            1 => { self.sought = None; self.log_lost(); Ok(NextUs::Picture { at_us }) }
            2 => { self.sought = None; self.log_lost(); Ok(NextUs::Sound { frames: frames.max(0) as usize, at_us }) }
            3 if self.io.src.available(self.io.at) == 0 => { self.stalled = true; self.log_lost(); Ok(NextUs::Later) }
            3 => Ok(NextUs::End),
            4 => { self.waiting = true; Ok(NextUs::Later) }
            e => Err(Error(e)),
        }
    }
    #[cfg(not(ffmpeg))]
    pub fn next_us(&mut self, _: &mut [u32], _: usize, _: usize, _: &mut [[i16; 2]]) -> Result<NextUs, Error> {
        Err(Error::UNSUPPORTED)
    }

    /// The next picture or piece of sound. A picture is scaled to `w` x `h` into `out`
    /// (at least `w * h` long); sound goes into `pcm`.
    pub fn next(&mut self, out: &mut [u32], w: usize, h: usize, pcm: &mut [[i16; 2]]) -> Result<Next, Error> {
        match self.next_us(out, w, h, pcm)? {
            NextUs::Picture { at_us } => Ok(Next::Picture { at_ms: if at_us >= 0 { at_us / 1000 } else { -1 } }),
            NextUs::Sound { frames, at_us } => Ok(Next::Sound { frames, at_ms: if at_us >= 0 { at_us / 1000 } else { -1 } }),
            NextUs::Later => Ok(Next::Later),
            NextUs::End => Ok(Next::End),
        }
    }

    /// Go to `ms` from the start: decoding restarts at the key frame at or before it.
    #[cfg(ffmpeg)]
    pub fn seek(&mut self, ms: u64) -> Result<(), Error> {
        if self.io.src.restart(ms) { return self.reopen(); }
        if self.s.is_null() { return Err(Error::UNSUPPORTED); }
        let r = unsafe { ffi::sx_seek(self.s, ms as i64) };
        if r < 0 { return Err(Error(r)); }
        (self.sought, self.stalled) = (Some(ms), false);
        Ok(())
    }

    /// The stream ended: carry on with the one that follows, if any.
    #[cfg(ffmpeg)]
    fn go_on_us(&mut self, out: &mut [u32], w: usize, h: usize, pcm: &mut [[i16; 2]]) -> Result<NextUs, Error> {
        match self.io.src.next_stream() {
            None => { self.parked = false; Ok(NextUs::End) }
            Some(false) => { self.parked = true; Ok(NextUs::Later) }
            Some(true) => {
                self.reopen()?;
                self.next_us(out, w, h, pcm)
            }
        }
    }

    /// Logs packets lost to a download that fell behind (should stay at none).
    #[cfg(ffmpeg)]
    fn log_lost(&mut self) {
        let lost = unsafe { ffi::sx_lost(self.s) };
        if lost > self.lost {
            sex_pdx::serial_record!("[media.lost] n={} at={}", lost, self.io.at);
            self.lost = lost;
        }
    }

    /// Opens FFmpeg again on the source, which starts over (`restart`, `next_stream`).
    #[cfg(ffmpeg)]
    fn reopen(&mut self) -> Result<(), Error> {
        self.lost = 0;
        unsafe { ffi::sx_close(self.s) };
        self.s = core::ptr::null_mut();
        self.io.at = 0;
        self.parked = false;
        let (s, info) = Self::open_raw(&mut self.io)?;
        self.s = s;
        self.info = info;
        Ok(())
    }
    #[cfg(not(ffmpeg))]
    pub fn seek(&mut self, _: u64) -> Result<(), Error> { Err(Error::UNSUPPORTED) }

    /// The file's tag `key` ("title", "artist", "album", "track"...), if it has one.
    pub fn tag(&self, key: &str) -> Option<alloc::string::String> {
        #[cfg(ffmpeg)]
        if !self.s.is_null() {
            let mut k = [0u8; 32];
            let n = key.len().min(31);
            k[..n].copy_from_slice(&key.as_bytes()[..n]);
            let mut out = [0u8; 128];
            let got = unsafe { ffi::sx_tag(self.s, k.as_ptr().cast(), out.as_mut_ptr().cast(), out.len() as c_int) };
            if got < 0 { return None; }
            return Some(alloc::string::String::from_utf8_lossy(&out[..got as usize]).into_owned());
        }
        let _ = key;
        None
    }

    /// How many sound tracks the stream has, and which plays (None for none).
    pub fn audio_tracks(&self) -> (usize, Option<usize>) {
        #[cfg(ffmpeg)]
        if !self.s.is_null() {
            let mut current: c_int = -1;
            let n = unsafe { ffi::sx_audio_tracks(self.s, &mut current) };
            return (n.max(0) as usize, (current >= 0).then_some(current as usize));
        }
        (0, None)
    }

    /// The file's chapters in its own order: (title, start in ms). Untitled chapters
    /// have an empty title.
    pub fn chapters(&self) -> Vec<(alloc::string::String, u64)> {
        #[cfg_attr(not(ffmpeg), allow(unused_mut))]
        let mut out = Vec::new();
        #[cfg(ffmpeg)]
        if !self.s.is_null() {
            let count = unsafe { ffi::sx_chapter(self.s, -1, core::ptr::null_mut(), 0, core::ptr::null_mut()) };
            for n in 0..count.clamp(0, 256) {
                let mut title = [0u8; 128];
                let mut start: i64 = 0;
                unsafe { ffi::sx_chapter(self.s, n, title.as_mut_ptr().cast(), title.len() as c_int, &mut start) };
                let len = title.iter().position(|b| *b == 0).unwrap_or(0);
                out.push((alloc::string::String::from_utf8_lossy(&title[..len]).into_owned(), start.max(0) as u64));
            }
        }
        out
    }

    /// Decode sound track `n` instead; seek next so it starts in step.
    pub fn set_audio_track(&mut self, n: usize) -> Result<(), Error> {
        #[cfg(ffmpeg)]
        if !self.s.is_null() {
            let r = unsafe { ffi::sx_set_audio_track(self.s, n as c_int) };
            return if r < 0 { Err(Error(r)) } else { Ok(()) };
        }
        let _ = n;
        Err(Error::UNSUPPORTED)
    }
}

impl Drop for Decoder {
    fn drop(&mut self) {
        #[cfg(ffmpeg)]
        unsafe { ffi::sx_close(self.s) };
    }
}

/// sex-libc's log, exit and clock, unless the program set its own.
#[cfg(ffmpeg)]
fn init_libc() {
    static mut DONE: bool = false;
    unsafe {
        if DONE { return; }
        DONE = true;
    }
    fn log(bytes: &[u8]) {
        sex_pdx::serial_record!("[media.ffmpeg] {}", core::str::from_utf8(bytes).unwrap_or("?").trim_end());
    }
    fn exit(code: c_int) -> ! { sex_pdx::task_finish(code as u64) }
    fn clock() -> (i64, u64) { (0, sex_pdx::get_ticks() * 1_000_000) }
    sex_libc::set_log_default(log);
    sex_libc::set_exit_default(exit);
    sex_libc::time::set_clock_default(clock);
}

/// The most pixels [`decode_picture`] takes in a source picture.
pub const MAX_PICTURE_PIXELS: usize = 16 << 20;

/// Decodes one still picture, such as an AVIF image, or the first picture of any video
/// FFmpeg reads: `(width, height, pixels)` fitted within `max_w` x `max_h`, as opaque
/// 0xFFRRGGBB. An AVIF's alpha plane (a separate item) is not read.
pub fn decode_picture(bytes: &[u8], max_w: usize, max_h: usize) -> Result<(usize, usize, Vec<u32>), Error> {
    let mut owned = Vec::new();
    owned.try_reserve_exact(bytes.len()).map_err(|_| Error::NO_MEMORY)?;
    owned.extend_from_slice(bytes);
    let mut d = Decoder::open(Box::new(owned))?;
    let (sw, sh) = (d.info.width as usize, d.info.height as usize);
    if sw == 0 || sh == 0 || sw.saturating_mul(sh) > MAX_PICTURE_PIXELS {
        return Err(Error::UNSUPPORTED);
    }
    let (w, h) = fit(sw, sh, max_w.max(1), max_h.max(1));
    let mut out = Vec::new();
    out.try_reserve_exact(w * h).map_err(|_| Error::NO_MEMORY)?;
    out.resize(w * h, 0);
    let mut pcm = [[0i16; 2]; 1024];
    loop {
        match d.next(&mut out, w, h, &mut pcm)? {
            Next::Picture { .. } => break,
            Next::Sound { .. } => continue,
            Next::End | Next::Later => return Err(Error::UNSUPPORTED),
        }
    }
    for p in out.iter_mut() { *p |= 0xFF00_0000; }
    Ok((w, h, out))
}

/// The largest size with the stream's aspect ratio that fits in `max_w` x `max_h`.
pub fn fit(w: usize, h: usize, max_w: usize, max_h: usize) -> (usize, usize) {
    if w == 0 || h == 0 {
        return (0, 0);
    }
    if w <= max_w && h <= max_h {
        return (w, h);
    }
    if w * max_h >= h * max_w { (max_w, (h * max_w / w).max(1)) } else { ((w * max_h / h).max(1), max_h) }
}

/// Self-calibrating sub-millisecond monotonic clock (microseconds).
///
/// Combines the 1 ms kernel tick (`sex_pdx::get_ticks`) with `rdtsc` interpolation on
/// x86_64 so 60 fps pacing (16,667 us/frame) has true sub-ms resolution without jitter.
pub fn monotonic_us() -> u64 {
    let ticks = sex_pdx::get_ticks();
    #[cfg(target_arch = "x86_64")]
    {
        use core::sync::atomic::{AtomicU64, Ordering};
        static BASE_TICK: AtomicU64 = AtomicU64::new(0);
        static BASE_TSC: AtomicU64 = AtomicU64::new(0);
        static TSC_PER_MS: AtomicU64 = AtomicU64::new(2_500_000);
        static LAST_US: AtomicU64 = AtomicU64::new(0);

        let tsc = unsafe { core::arch::x86_64::_rdtsc() };
        let bt = BASE_TICK.load(Ordering::Relaxed);
        let b_tsc = BASE_TSC.load(Ordering::Relaxed);
        if bt == 0 {
            BASE_TICK.store(ticks, Ordering::Relaxed);
            BASE_TSC.store(tsc, Ordering::Relaxed);
            let us = ticks.saturating_mul(1000);
            LAST_US.store(us, Ordering::Relaxed);
            return us;
        }
        let dt = ticks.saturating_sub(bt);
        if dt >= 20 {
            let d_tsc = tsc.saturating_sub(b_tsc);
            let measured = (d_tsc / dt).clamp(500_000, 10_000_000);
            let prev = TSC_PER_MS.load(Ordering::Relaxed);
            // Smooth EMA calibration to ignore transient CPU frequency spikes.
            let smoothed = (prev * 3 + measured) / 4;
            TSC_PER_MS.store(smoothed, Ordering::Relaxed);
            BASE_TICK.store(ticks, Ordering::Relaxed);
            BASE_TSC.store(tsc, Ordering::Relaxed);
        }
        let rate = TSC_PER_MS.load(Ordering::Relaxed).max(1);
        let base_t = BASE_TICK.load(Ordering::Relaxed);
        let base_c = BASE_TSC.load(Ordering::Relaxed);
        let frac_us = if ticks >= base_t {
            let elapsed_tsc = tsc.saturating_sub(base_c);
            let expected_tsc = (ticks - base_t).saturating_mul(rate);
            let rem = elapsed_tsc.saturating_sub(expected_tsc);
            ((rem.saturating_mul(1000)) / rate).min(999)
        } else {
            0
        };
        let raw_us = ticks.saturating_mul(1000).saturating_add(frac_us);
        let prev = LAST_US.load(Ordering::Relaxed);
        let mono = raw_us.max(prev);
        LAST_US.store(mono, Ordering::Relaxed);
        mono
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        ticks.saturating_mul(1000)
    }
}

/// What sets the pace: the sound card's clock while sound plays, monotonic_us otherwise.
/// The card reports in whole periods (about 43 ms), so between reports the clock runs
/// smoothly on sub-ms monotonic microseconds from the last report.
struct Clock {
    /// Monotonic microseconds when PLAYED last moved, and what it read then.
    moved_us: u64,
    last_played: u64,
    /// The sound clock reads `base_us` when the ring's PLAYED reaches `played_base`.
    started: bool,
    base_us: i64,
    played_base: u64,
    /// The last media time this clock gave (us), and the monotonic_us it gave it at.
    last_us: i64,
    last_wall_us: u64,
    paused: bool,
    /// Playback speed in percent: time on wall clock runs this much faster. Sound sets its
    /// own pace (the ring's rate is raised by as much), so its clock needs no change.
    speed: u32,
}

/// Why sound stopped, when it did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Silence {
    /// Sound was queued and nothing played for 750 ms: no card, or a stuck one.
    Stalled { played: u64, pending: u64 },
}

impl Clock {
    fn new() -> Clock {
        let t = monotonic_us();
        Clock { moved_us: t, last_played: 0, started: false, base_us: 0, played_base: 0, last_us: 0, last_wall_us: t, paused: false, speed: 100 }
    }

    /// Media time now, in microseconds. It never goes backwards, except by `set`.
    fn now_us(&mut self, sound: &mut Option<Sound>) -> (i64, Option<Silence>) {
        let wall_us = monotonic_us();
        if self.paused {
            self.last_wall_us = wall_us;
            self.moved_us = wall_us;
            return (self.last_us, None);
        }
        let mut at_us = self.last_us + ((wall_us.saturating_sub(self.last_wall_us)) * self.speed as u64 / 100) as i64;
        let mut silence = None;
        if let (Some(s), true) = (sound.as_ref(), self.started) {
            let played = s.played_total();
            if played != self.last_played {
                self.last_played = played;
                self.moved_us = wall_us;
            }
            let pending = s.written_total().saturating_sub(played);
            if pending > 0 && wall_us.saturating_sub(self.moved_us) > 750_000 {
                silence = Some(Silence::Stalled { played, pending });
            } else if pending > 0 {
                let heard_us = self.base_us + (played.saturating_sub(self.played_base) * 1_000_000 / RATE as u64) as i64;
                let interp_us = ((wall_us.saturating_sub(self.moved_us) * self.speed as u64 / 100) as i64)
                    .min(45_000 * self.speed as i64 / 100);
                at_us = heard_us + interp_us;
            }
            // With nothing queued (before the first sound, or a gap), wall clock carries on.
        }
        if silence.is_some() {
            *sound = None;
        }
        let at_us = at_us.max(self.last_us);
        self.last_us = at_us;
        self.last_wall_us = wall_us;
        (at_us, silence)
    }

    /// Media time now, in ms.
    fn now(&mut self, sound: &mut Option<Sound>) -> (i64, Option<Silence>) {
        let (us, silence) = self.now_us(sound);
        (us / 1000, silence)
    }

    /// Jump to `ms` (a seek); the sound clock starts again with the next sound.
    fn set(&mut self, ms: i64) {
        self.last_us = ms.saturating_mul(1000);
        self.last_wall_us = monotonic_us();
        self.moved_us = self.last_wall_us;
        self.started = false;
    }
}

/// A decoded picture waiting for its time.
struct Pic {
    due_us: i64,
    px: Vec<u32>,
}

/// What [`Player::step`] did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    /// A new picture is due: [`Player::picture`] has it. `n` counts pictures shown.
    Picture { n: u32, at_ms: i64 },
    /// Nothing to show yet; there is no point in calling again for about `ms`.
    Wait { ms: u64 },
    /// Paused: nothing happens until [`Player::play`].
    Paused,
    /// The stream has played to its end.
    Ended,
}

const PCM_CAP: usize = 16384;
/// Pictures decoded ahead: 64 MiB ring budget (7-8 frames at 1080p, 2+ at 4K) so decode
/// stays well ahead of presentation without per-frame allocations.
const QUEUE_BYTES: usize = 64 * 1024 * 1024;
const QUEUE_MAX: usize = 48;
/// Guard window (us) before the next due frame during which we skip speculative
/// decode-ahead so presentation never misses its deadline.
const DECODE_GUARD_US: i64 = 3_000;
/// Never skip drawing for longer than 100 ms during a catch-up burst.
const MAX_SKIP_GAP_US: u64 = 100_000;
/// Silence that goes before sound starting later than the pictures; at most this long.
const PAD_MAX_MS: i64 = 30_000;
static SILENCE: [[i16; 2]; 1024] = [[0; 2]; 1024];
/// How long one step may decode before it gives the caller its loop back.
const STEP_BUDGET_MS: u64 = 12;
/// At the end, a sound device that has played nothing more for this long is done.
const TAIL_STALL_MS: u64 = 1000;
/// With less than this much sound queued (a quarter second), a step may decode for
/// up to LOW_BUDGET_MS.
const LOW_FRAMES: u64 = RATE as u64 / 4;
const LOW_BUDGET_MS: u64 = 40;

/// Plays one stream. Sound goes to this program's sound ring; pictures are decoded
/// ahead into a pre-allocated ring and each becomes current at its microsecond PTS.
pub struct Player {
    dec: Decoder,
    /// Sound from a stream of its own (Media Source: separate video and audio
    /// SourceBuffers). Decoding pulls from whichever ready stream is behind.
    audio: Option<Decoder>,
    /// Which streams reached their end, and the last time each gave (us).
    ended_parts: (bool, bool),
    last_at: (i64, i64),
    w: usize,
    h: usize,
    sound: Option<Sound>,
    clock: Clock,
    queue: VecDeque<Pic>,
    free: Vec<Vec<u32>>,
    cap: usize,
    current: Vec<u32>,
    pcm: Vec<[i16; 2]>,
    /// Decoded sound not yet in the ring: pcm[left.0..left.1].
    left: (usize, usize),
    pad: u64,
    decoded: u64,
    eof: bool,
    ended: bool,
    /// At the end, waiting for the last sound: what the device had played and when
    /// (ticks) that last moved. A device that stops short of its last part (it plays
    /// whole periods only) never catches up, so a second without progress ends it.
    tail: (u64, u64),
    /// After a seek: drop what comes before this (us).
    skip_until: i64,
    error: Option<Error>,
    silence: Option<Silence>,
    // What was shown and heard, for logs and tests.
    pub shown: u32,
    pub heard: u64,
    pub late_ms: i64,
    /// Frames dropped because they were >1.5 frame periods behind a newer due frame.
    dropped_late: u64,
    /// Microseconds spent in the most recent video decode call.
    last_decode_us: u64,
    /// Lateness in microseconds of the most recently presented frame.
    last_late_us: i64,
    /// Wall-clock monotonic_us of the last presented frame (for 100ms skip-gap cap).
    last_present_wall_us: u64,
    /// Nominal frame period in microseconds (e.g. 16_667 for 60 fps).
    frame_period_us: i64,
    /// When true, `step()` discards stale queued frames (>1.5 frame periods behind a
    /// newer due frame) instead of handing every due frame to the caller. Off by default
    /// so callers that loop `step()` to drain due frames (e.g. Web `<video>`) see every
    /// decoded picture.
    drop_late: bool,
    volume: u8,
    muted: bool,
    /// Sound boost, equalizer and dialogue lift, applied to every frame decoded (None:
    /// sound as the file has it).
    effects: Option<audio_dsp::AudioDsp>,
    /// Sound is held back, and the clock with it, until this much is queued, so a
    /// slow start (FFmpeg warming up, a busy page) doesn't open with a gap.
    priming: bool,
    /// The ring's WRITTEN count when priming began: sound before it was skipped.
    prime_from: u64,
    /// Whether this player plays sound: it takes the ring when it first plays, and
    /// can give it up (`release_sound`) for another player in the same program.
    wants_sound: bool,
    /// When true, decoded 48 kHz stereo PCM is buffered into `mix_pcm` instead of
    /// holding the single hardware `Sound` ring directly.
    mix_out: bool,
    mix_pcm: VecDeque<[i16; 2]>,
    /// Unified 4K60 scanout pacing gate & `[media.4k60]` telemetry shared across players.
    gate: SharedPresentGate,
    /// Honest hardware decode capability probe & automatic software-fallback gate.
    hw_gate: hw_decode::HwDecodeGate,
}

/// Sound queued before it starts: half a second.
const PRIME_FRAMES: u64 = RATE as u64 / 2;
/// Bounded software-mix PCM queue (1 second at 48 kHz stereo).
const MIX_PCM_CAP: usize = RATE as usize;

impl Player {
    /// Play `dec` with pictures scaled to `w` x `h` (see [`fit`]). With `sound` false
    /// the stream plays silent, paced by ticks. It starts paused if `paused`.
    pub fn new(dec: Decoder, w: usize, h: usize, sound: bool, paused: bool) -> Player {
        let pictures = dec.info.width > 0 && dec.info.height > 0 && w > 0 && h > 0;
        let (w, h) = if pictures { (w, h) } else { (0, 0) };
        let cap = (QUEUE_BYTES / (w * h * 4).max(1)).clamp(2, QUEUE_MAX);
        let (fps_num, fps_den) = match dec.info.fps {
            (num, den) if num > 0 && den > 0 => (num, den),
            _ => (0, 0),
        };
        let frame_period_us = match dec.info.fps {
            (num, den) if num > 0 && den > 0 => {
                ((1_000_000i64 * i64::from(den)) / i64::from(num))
                    .clamp(sex_scanout_pacing::MIN_FRAME_PERIOD_US, 100_000)
            }
            _ => sex_scanout_pacing::DEFAULT_FRAME_PERIOD_US,
        };
        let hw_gate = hw_decode::HwDecodeGate::default_software();
        let gate = SharedPresentGate::new(fps_num, fps_den, hw_gate.active.backend);
        // Pre-allocate ring buffers up front (up to 8 slots) so the hot decode loop
        // performs zero per-frame heap allocations or zero-fills.
        let prealloc = if pictures { (cap + 1).min(8) } else { 0 };
        let mut free = Vec::with_capacity(prealloc);
        let frame_len = w * h;
        for _ in 0..prealloc {
            let mut buf = Vec::new();
            if buf.try_reserve_exact(frame_len).is_err() {
                break;
            }
            buf.resize(frame_len, 0u32);
            free.push(buf);
        }
        let wants_sound = sound && dec.info.sample_rate > 0;
        let mut p = Player {
            dec, audio: None, ended_parts: (false, false), last_at: (i64::MIN, i64::MIN), w, h, sound: None, clock: Clock::new(), queue: VecDeque::with_capacity(cap), free, cap,
            current: Vec::new(), pcm: alloc::vec![[0; 2]; PCM_CAP], left: (0, 0), pad: 0, decoded: 0, eof: false, ended: false, tail: (0, 0),
            skip_until: i64::MIN, error: None, silence: None, shown: 0, heard: 0, late_ms: 0,
            dropped_late: 0, last_decode_us: 0, last_late_us: 0, last_present_wall_us: 0, frame_period_us, drop_late: false,
            volume: 100, muted: false, effects: None, priming: false, prime_from: 0, wants_sound,
            mix_out: false, mix_pcm: VecDeque::new(),
            gate, hw_gate,
        };
        if paused {
            p.clock.paused = true;
        } else {
            p.claim_sound();
        }
        p
    }

    /// Play pictures from `video` and sound from `audio`, two streams of one
    /// presentation on the same clock (Media Source's separate SourceBuffers).
    pub fn pair(mut video: Decoder, audio: Decoder, w: usize, h: usize, sound: bool, paused: bool) -> Player {
        video.info.sample_rate = audio.info.sample_rate;
        video.info.channels = audio.info.channels;
        video.info.audio_codec = audio.info.audio_codec;
        video.info.duration_ms = video.info.duration_ms.max(audio.info.duration_ms);
        let mut p = Player::new(video, w, h, sound, true);
        p.audio = Some(audio);
        p.wants_sound = sound && p.dec.info.sample_rate > 0;
        if !paused { p.play(); }
        p
    }

    pub fn info(&self) -> &Info { &self.dec.info }
    /// The picture size, (0, 0) for sound only.
    pub fn size(&self) -> (usize, usize) { (self.w, self.h) }
    /// The picture shown now, `w * h` pixels, empty before the first.
    pub fn picture(&self) -> &[u32] { &self.current }
    /// Whether this player holds the program's sound ring: false before it first
    /// plays, after `release_sound`, with no ring, or after the sound stalled.
    pub fn has_sound(&self) -> bool { self.sound.is_some() }
    pub fn silence(&self) -> Option<Silence> { self.silence }
    /// FFmpeg's error, if decoding stopped on one.
    pub fn error(&self) -> Option<Error> { self.error }
    pub fn paused(&self) -> bool { self.clock.paused }

    /// True when a newer decoded picture is already due: the current one is late, and
    /// a caller that has fallen behind can skip drawing it and take the next.
    pub fn behind(&mut self) -> bool {
        if self.clock.paused { return false; }
        let now_us = self.time_us();
        self.queue.front().is_some_and(|p| p.due_us <= now_us)
    }
    /// Microseconds until the next queued picture is due (`Some(0)` if due now, `None` if queue empty).
    pub fn next_due_in_us(&mut self) -> Option<u64> {
        if self.clock.paused { return None; }
        let now_us = self.time_us();
        let p = self.queue.front()?;
        Some((p.due_us - now_us).max(0) as u64)
    }
    pub fn queue_len(&self) -> usize { self.queue.len() }
    pub fn queue_cap(&self) -> usize { self.cap }
    pub fn dropped_late(&self) -> u64 { self.dropped_late }
    /// Enables or disables automatic late-frame dropping inside [`Player::step`].
    pub fn set_drop_late(&mut self, drop_late: bool) { self.drop_late = drop_late; }
    pub fn last_decode_us(&self) -> u64 { self.last_decode_us }
    pub fn last_late_us(&self) -> i64 { self.last_late_us }
    pub fn hw_probe(&self) -> &HwDecodeProbe { &self.hw_gate.active }
    pub fn hw_gate(&self) -> hw_decode::HwDecodeGate { self.hw_gate }
    /// Select hardware decode ONLY when both `probe.hw_available` and `x17_validated` hold;
    /// otherwise remains on software decoding.
    pub fn select_hw_decode(&mut self, probe: HwDecodeProbe, x17_validated: bool) {
        self.hw_gate = hw_decode::HwDecodeGate::select(probe, x17_validated);
        self.gate.pacer.set_backend(self.hw_gate.active.backend);
    }
    pub fn set_hw_probe(&mut self, probe: HwDecodeProbe) {
        self.select_hw_decode(probe, false);
    }
    /// Configure pacing with the active panel's real mode refresh rate in Hz (e.g. `360` on x17).
    pub fn set_panel_refresh_hz(&mut self, hz: u32) {
        self.gate.set_panel_refresh_hz(hz);
        if self.dec.info.fps.0 == 0 || self.dec.info.fps.1 == 0 {
            self.frame_period_us = self.gate.panel_period_us();
        }
    }
    /// Seamlessly fall back to software decoding on hardware decode error or hang.
    pub fn fallback_to_software(&mut self, reason: &'static str) -> bool {
        if self.hw_gate.on_decode_error(reason) {
            self.gate.pacer.set_backend(self.hw_gate.active.backend);
            true
        } else {
            false
        }
    }
    /// Unified `[media.4k60]` playback telemetry snapshot.
    pub fn telemetry(&self) -> PlaybackTelemetry {
        let mut t = self.gate.pacer.telemetry;
        t.ring_depth = self.queue.len().min(u16::MAX as usize) as u16;
        t.ring_cap = self.cap.min(u16::MAX as usize) as u16;
        t
    }
    /// Shared decode -> queue -> scanout present gate used by Qupid, `qupid-player`,
    /// Stream Tube, and Kaleidoscope.
    pub fn evaluate_present(&mut self, surface_ready: bool) -> PresentAction {
        let wall_us = monotonic_us() as i64;
        let behind = self.behind();
        let late_us = self.last_late_us;
        self.gate.evaluate_present(wall_us, late_us, behind, surface_ready)
    }
    pub fn record_rebuffer(&mut self) {
        self.gate.pacer.telemetry.rebuffer_count += 1;
    }
    /// Emit canonical `[media.4k60]` serial telemetry for this player.
    pub fn emit_4k60_telemetry(&self, player_name: &str) {
        let t = self.telemetry();
        sex_pdx::serial_record!("{}", t.format_media_4k60_line(player_name, self.w, self.h));
    }
    pub fn ended(&self) -> bool { self.ended }
    /// Frames of sound the card has played since this player opened its ring.
    pub fn played(&self) -> u64 { self.sound.as_ref().map_or(0, |s| s.played()) }
    pub fn duration_ms(&self) -> u64 { self.dec.info.duration_ms }

    /// Media time now, in microseconds.
    pub fn time_us(&mut self) -> i64 {
        // The ring is deliberately paused while priming. A clock query from
        // script or paint must not treat that pause as a failed sound device.
        if self.priming { return self.clock.last_us; }
        let (at_us, silence) = self.clock.now_us(&mut self.sound);
        if silence.is_some() { self.silence = silence; }
        at_us
    }

    /// Media time now, in ms.
    pub fn time_ms(&mut self) -> i64 {
        if self.priming { return self.clock.last_us / 1000; }
        let (at, silence) = self.clock.now(&mut self.sound);
        if silence.is_some() { self.silence = silence; }
        at
    }

    pub fn pause(&mut self) {
        if self.clock.paused { return; }
        let _ = self.time_us();
        self.clock.paused = true;
        if let Some(s) = self.sound.as_mut() { s.pause(true); }
    }

    pub fn play(&mut self) {
        let claimed = self.claim_sound();
        if self.ended {
            // Playing an ended stream starts it again, as a browser does.
            self.seek(0);
        } else if claimed && self.decoded > 0 {
            // Sound decoded while the ring was elsewhere was dropped: decode again
            // from here so sound and pictures line up.
            let at = (self.clock.last_us / 1000).max(0) as u64;
            self.seek(at);
        }
        if !self.clock.paused { return; }
        self.clock.paused = false;
        let t = monotonic_us();
        self.clock.last_wall_us = t;
        self.clock.moved_us = t;
        if self.priming { return; }
        if let Some(s) = self.sound.as_mut() { s.pause(false); }
    }

    /// Takes this program's sound ring if this player wants sound and has none.
    /// True when it did. A program has one ring: before this, every other player
    /// in the program must have called `release_sound`.
    fn claim_sound(&mut self) -> bool {
        if !self.wants_sound || self.mix_out || self.sound.is_some() { return false; }
        self.sound = Sound::open();
        if self.sound.is_none() { self.wants_sound = false; return false; }
        self.apply_volume();
        if self.clock.speed != 100 { let r = RATE * self.clock.speed / 100; if let Some(s) = self.sound.as_mut() { s.set_rate(r); } }
        self.clock.started = false;
        self.prime();
        true
    }

    /// Switches audio output between the hardware `Sound` ring (`enabled = false`) and
    /// the pull-based `mix_pcm` queue (`enabled = true`) without pausing playback.
    pub fn set_mix_output(&mut self, enabled: bool) {
        if self.mix_out == enabled { return; }
        self.mix_out = enabled;
        if enabled {
            self.release_sound();
            self.wants_sound = true;
            if !self.clock.started {
                let (now_us, _) = self.clock.now_us(&mut self.sound);
                self.clock.started = true;
                self.clock.base_us = now_us;
                self.clock.moved_us = monotonic_us();
            }
        } else {
            self.mix_pcm.clear();
            if !self.clock.paused {
                let _ = self.claim_sound();
            }
        }
    }

    pub fn mix_output(&self) -> bool { self.mix_out }

    /// Drains up to `max_frames` of decoded 48 kHz stereo PCM queued by `set_mix_output(true)`.
    pub fn take_pcm(&mut self, out: &mut Vec<[i16; 2]>, max_frames: usize) -> usize {
        let n = max_frames.min(self.mix_pcm.len());
        out.extend(self.mix_pcm.drain(..n));
        self.heard += n as u64;
        n
    }

    /// Gives up the sound ring without touching it, so another player in this
    /// program can take it. Sound decoded meanwhile is dropped; `play` takes the
    /// ring back. Pause the player too, or it plays on silent, paced by ticks.
    pub fn release_sound(&mut self) {
        if let Some(s) = self.sound.take() {
            // The ring is the next owner's now: closing or pausing it would be theirs.
            core::mem::forget(s);
        }
        self.priming = false;
        self.left = (0, 0);
        self.pad = 0;
    }

    /// Hold the sound ring until PRIME_FRAMES are queued (see `step`).
    fn prime(&mut self) {
        if let Some(s) = self.sound.as_mut() {
            s.pause(true);
            self.prime_from = s.written_total();
            self.priming = true;
        }
    }

    /// Whether priming is still under way; ends it once enough sound is queued.
    fn priming(&mut self) -> bool {
        if !self.priming { return false; }
        let lead = self.sound.as_ref().map_or(u64::MAX, |s| s.written_total().saturating_sub(s.played_total().max(self.prime_from)));
        // A ring with no room ends it too: Bell applies a seek's skip only while
        // the ring plays, so a held ring can stay full of the skipped sound.
        let blocked = self.left.0 < self.left.1 || self.pad > 0;
        let full = self.queue.len() >= self.cap;
        if lead < PRIME_FRAMES && !self.eof && !full && !blocked && self.error.is_none() {
            // Time stands still meanwhile, as when paused.
            let t = monotonic_us();
            self.clock.last_wall_us = t;
            self.clock.moved_us = t;
            return true;
        }
        self.priming = false;
        let t = monotonic_us();
        self.clock.last_wall_us = t;
        self.clock.moved_us = t;
        if !self.clock.paused {
            if let Some(s) = self.sound.as_mut() { s.pause(false); }
        }
        false
    }

    /// Playback speed in percent, 25..=400 (sound at 48 kHz stays within Bell's rates).
    /// Sound is played faster or slower as it is, so its pitch moves with it.
    pub fn set_speed(&mut self, percent: u32) {
        let percent = percent.clamp(25, 400);
        let _ = self.time_ms();
        self.clock.speed = percent;
        if let Some(s) = self.sound.as_mut() { s.set_rate(RATE * percent / 100); }
    }
    pub fn speed(&self) -> u32 { self.clock.speed }

    /// Sound tracks: how many, and which plays.
    pub fn audio_tracks(&self) -> (usize, Option<usize>) {
        match self.audio.as_ref() { Some(a) => a.audio_tracks(), None => self.dec.audio_tracks() }
    }
    /// The video's chapters: (title, start in ms).
    pub fn chapters(&self) -> Vec<(alloc::string::String, u64)> { self.dec.chapters() }
    /// Play sound track `n` from where playback is now.
    pub fn set_audio_track(&mut self, n: usize) -> Result<(), Error> {
        let at = self.time_ms().max(0) as u64;
        match self.audio.as_mut() { Some(a) => a.set_audio_track(n)?, None => self.dec.set_audio_track(n)? }
        self.seek(at);
        Ok(())
    }

    /// Sound boost (50-300%), equalizer preset or bands, and dialogue lift, from the
    /// next sound decoded on. The identity settings turn the effects off.
    pub fn set_sound_effects(&mut self, config: audio_dsp::AudioDspConfig) {
        let config = config.normalized();
        if config.is_identity() { self.effects = None; return; }
        match self.effects.as_mut() {
            Some(fx) => fx.set_config(config),
            None => self.effects = Some(audio_dsp::AudioDsp::new(RATE, config)),
        }
    }
    pub fn sound_effects(&self) -> audio_dsp::AudioDspConfig {
        self.effects.as_ref().map(|fx| fx.config()).unwrap_or_default()
    }

    /// 0..=100.
    pub fn set_volume(&mut self, percent: u8) {
        self.volume = percent.min(100);
        self.apply_volume();
    }
    pub fn set_muted(&mut self, muted: bool) {
        self.muted = muted;
        self.apply_volume();
    }
    fn apply_volume(&mut self) {
        let v = if self.muted { 0 } else { self.volume };
        if let Some(s) = self.sound.as_mut() { s.set_volume(v); }
    }

    /// Go to `ms` from the start. The picture at that time shows once it is decoded.
    pub fn seek(&mut self, ms: u64) {
        let ms = if self.dec.info.duration_ms > 0 { ms.min(self.dec.info.duration_ms) } else { ms };
        if let Err(e) = self.dec.seek(ms) {
            sex_pdx::serial_record!("[media.seek.failed] ms={} err={}", ms, e.0);
            return;
        }
        if let Some(a) = self.audio.as_mut() {
            if let Err(e) = a.seek(ms) { sex_pdx::serial_record!("[media.seek.failed] ms={} err={} part=audio", ms, e.0); }
        }
        self.ended_parts = (false, false);
        self.last_at = (i64::MIN, i64::MIN);
        while let Some(p) = self.queue.pop_front() { self.free.push(p.px); }
        self.left = (0, 0);
        self.pad = 0;
        self.eof = false;
        self.ended = false;
        self.tail = (0, 0);
        self.skip_until = (ms as i64).saturating_mul(1000);
        self.mix_pcm.clear();
        // A stream that reached its end closed its ring: open it again first, or Bell
        // drops the stream the moment the skip empties it.
        if let Some(s) = self.sound.as_mut() { s.reopen(); s.skip(); }
        self.clock.set(ms as i64);
        self.prime();
    }

    /// Do the work there is now without waiting: decode ahead, keep the sound ring
    /// fed, and make the next picture current when its microsecond PTS has arrived.
    pub fn step(&mut self) -> Step {
        if self.ended {
            return Step::Ended;
        }
        if self.clock.paused {
            return Step::Paused;
        }
        let begun_us = monotonic_us();
        let drop_threshold_us = self.frame_period_us + self.frame_period_us / 2;
        loop {
            self.feed();
            self.priming();
            let now_us = self.time_us();
            // Smooth late-frame handling (opt-in via `set_drop_late(true)`): drop only truly
            // stale frames (>1.5 frame periods behind AND a newer decoded frame is already due),
            // never going >100 ms without presenting so playback catches up cleanly without
            // stutter-bursts.
            while self.drop_late && self.queue.len() >= 2 {
                let first_due = self.queue[0].due_us;
                let second_due = self.queue[1].due_us;
                let wall_now = monotonic_us();
                let since_present = wall_now.saturating_sub(self.last_present_wall_us);
                if now_us - first_due > drop_threshold_us
                    && second_due <= now_us
                    && (self.last_present_wall_us == 0 || since_present < MAX_SKIP_GAP_US)
                {
                    let stale = self.queue.pop_front().unwrap();
                    self.free.push(stale.px);
                    self.dropped_late += 1;
                    self.gate.pacer.record_drop_late();
                } else {
                    break;
                }
            }
            if self.queue.front().is_some_and(|p| p.due_us <= now_us) {
                let p = self.queue.pop_front().unwrap();
                let late_us = (now_us - p.due_us).max(0);
                self.last_late_us = late_us;
                self.late_ms = self.late_ms.max(late_us / 1000);
                self.last_present_wall_us = monotonic_us();
                let old = core::mem::replace(&mut self.current, p.px);
                if !old.is_empty() { self.free.push(old); }
                self.shown += 1;
                return Step::Picture { n: self.shown - 1, at_ms: p.due_us / 1000 };
            }
            let sound_waits = self.left.0 < self.left.1 || self.pad > 0;
            if self.eof && self.queue.is_empty() && !sound_waits {
                // Let the last sound play out before calling it ended.
                let (pending, played) = self.sound.as_ref().map_or((0, 0), |s| (s.written_total().saturating_sub(s.played_total()), s.played_total()));
                let t = sex_pdx::get_ticks();
                if self.tail.1 == 0 || played != self.tail.0 { self.tail = (played, t); }
                // Or the clock is well past the last thing either stream gave.
                let past = self.last_at.0.max(self.last_at.1);
                if pending == 0 || t - self.tail.1 >= TAIL_STALL_MS || (past > i64::MIN && now_us > past + (TAIL_STALL_MS as i64 * 2000)) {
                    self.ended = true;
                    return Step::Ended;
                }
                return Step::Wait { ms: 10 };
            }
            // Sound running low gets a longer turn: a gap is worse than a late picture.
            let lead = if self.mix_out { self.mix_pcm.len() as u64 } else { self.sound.as_ref().map_or(u64::MAX, Sound::pending) };
            let low = lead < LOW_FRAMES;
            let full = self.queue.len() >= self.cap;
            let part = self.next_part(full, lead < PRIME_FRAMES);
            let budget_us = if low && !self.priming { LOW_BUDGET_MS * 1000 } else { STEP_BUDGET_MS * 1000 };
            // Deadline guard: if the front queued frame is due within 3 ms and sound is
            // healthy, stop speculative decode-ahead so presentation hits its exact PTS.
            let imminent = !low
                && !self.priming
                && self.queue.front().is_some_and(|p| p.due_us - now_us <= DECODE_GUARD_US);
            if self.eof || sound_waits || part.is_none() || imminent || monotonic_us().saturating_sub(begun_us) >= budget_us {
                let until_ms = self.queue.front().map_or(8, |p| {
                    let rem_us = (p.due_us - now_us).max(0) as u64;
                    ((rem_us + 500) / 1000).clamp(1, 16)
                });
                return Step::Wait { ms: if sound_waits || (!full && part.is_none()) { until_ms.min(4) } else { until_ms } };
            }
            if let Some(second) = part { self.decode(second); }
        }
    }

    /// Put waiting sound into the ring (or `mix_pcm` when `mix_out`); false if some still waits for room.
    fn feed(&mut self) -> bool {
        if self.mix_out {
            while self.pad > 0 {
                let room = MIX_PCM_CAP.saturating_sub(self.mix_pcm.len());
                if room == 0 { return false; }
                let n = room.min(self.pad.min(SILENCE.len() as u64) as usize);
                self.mix_pcm.extend(SILENCE[..n].iter().copied());
                self.pad -= n as u64;
            }
            if self.left.0 < self.left.1 {
                let room = MIX_PCM_CAP.saturating_sub(self.mix_pcm.len());
                if room == 0 { return false; }
                let avail = self.left.1 - self.left.0;
                let n = avail.min(room);
                self.mix_pcm.extend(self.pcm[self.left.0..self.left.0 + n].iter().copied());
                self.left.0 += n;
                if self.left.0 < self.left.1 { return false; }
            }
            return true;
        }
        while self.pad > 0 {
            let Some(s) = self.sound.as_mut() else { self.pad = 0; break };
            let n = s.write(&SILENCE[..self.pad.min(SILENCE.len() as u64) as usize]);
            self.pad -= n as u64;
            if n == 0 { return false; }
        }
        if self.left.0 < self.left.1 {
            let Some(s) = self.sound.as_mut() else { self.left = (0, 0); return true };
            let n = s.write(&self.pcm[self.left.0..self.left.1]);
            self.left.0 += n;
            self.heard += n as u64;
            if self.left.0 < self.left.1 { return false; }
        }
        true
    }

    /// Decode one thing. False when it gave nothing to queue (sound, or a dropped
    /// picture), so the caller may go on.
    fn decode(&mut self, second: bool) -> bool {
        let (w, h) = (self.w, self.h);
        let mut px = match self.free.pop() {
            Some(px) => px,
            None => {
                let mut px = Vec::new();
                if px.try_reserve_exact(w * h).is_err() {
                    self.fail(Error::NO_MEMORY);
                    return true;
                }
                px.resize(w * h, 0u32);
                px
            }
        };
        if self.pcm.is_empty() {
            self.pcm = alloc::vec![[0; 2]; PCM_CAP];
        }
        let dec = if second { self.audio.as_mut().unwrap() } else { &mut self.dec };
        let t0 = monotonic_us();
        let got = dec.next_us(&mut px, w, h, &mut self.pcm);
        let dec_us = monotonic_us().saturating_sub(t0);
        match &got {
            Ok(NextUs::Picture { at_us }) | Ok(NextUs::Sound { at_us, .. }) if *at_us >= 0 => {
                if second { self.last_at.1 = *at_us } else { self.last_at.0 = *at_us }
            }
            Ok(NextUs::End) => {
                if second { self.ended_parts.1 = true } else { self.ended_parts.0 = true }
                if self.audio.is_some() && !(self.ended_parts.0 && self.ended_parts.1) {
                    self.free.push(px);
                    return true;
                }
            }
            _ => {}
        }
        match got {
            Err(e) => {
                if self.hw_gate.on_decode_error("hw_decode_error_fallback") {
                    self.gate.pacer.set_backend(self.hw_gate.active.backend);
                }
                self.free.push(px);
                self.fail(e);
                true
            }
            Ok(NextUs::Later) => {
                self.free.push(px);
                false
            }
            Ok(NextUs::End) => {
                self.free.push(px);
                self.eof = true;
                if let Some(s) = self.sound.as_mut() { s.close(); }
                true
            }
            Ok(NextUs::Picture { at_us }) => {
                if self
                    .hw_gate
                    .check_decode_hang(dec_us, hw_decode::HW_DECODE_HANG_BUDGET_US)
                {
                    self.gate.pacer.set_backend(self.hw_gate.active.backend);
                }
                self.last_decode_us = dec_us;
                self.gate.pacer.record_decoded(dec_us);
                let (num, den) = match self.dec.info.fps { (0, _) | (_, 0) => (25, 1), f => f };
                let due_us = if at_us >= 0 { at_us } else { (self.decoded * 1_000_000 * den as u64 / num as u64) as i64 };
                self.decoded += 1;
                if due_us < self.skip_until {
                    self.free.push(px);
                    return false;
                }
                self.queue.push_back(Pic { due_us, px });
                true
            }
            Ok(NextUs::Sound { frames, at_us }) => {
                self.free.push(px);
                if (!self.mix_out && self.sound.is_none()) || (at_us >= 0 && at_us < self.skip_until) {
                    return false;
                }
                if !self.clock.started {
                    // The sound clock reads this stream time once its first frame plays.
                    // Sound that starts later than now waits behind silence, keeping its
                    // place.
                    let (now_us, _) = self.clock.now_us(&mut self.sound);
                    let at = at_us.max(0);
                    let played_base = self.sound.as_ref().map_or(0, |s| s.written_total());
                    self.clock.started = true;
                    self.clock.base_us = at.min(now_us);
                    self.clock.played_base = played_base;
                    self.clock.moved_us = monotonic_us();
                    self.pad = ((at - at.min(now_us)).min(PAD_MAX_MS * 1000) as u64) * RATE as u64 / 1_000_000;
                }
                self.left = (0, frames.min(self.pcm.len()));
                if let Some(fx) = self.effects.as_mut() { fx.process_stereo_frames(&mut self.pcm[..self.left.1]); }
                false
            }
        }
    }

    /// Which stream to decode from next: Some(false) the main one, Some(true) the
    /// separate sound, None when neither has enough here to go on.
    fn next_part(&self, full: bool, refill_audio: bool) -> Option<bool> {
        let main = !full && !self.ended_parts.0 && self.dec.ready();
        let Some(a) = self.audio.as_ref() else { return main.then_some(false) };
        // An audio-only stream needs no picture slot. A multiplexed stream does.
        let second = (!full || (refill_audio && a.info.width == 0)) && !self.ended_parts.1 && a.ready();
        match (main, second) {
            (true, true) => {
                // MSE audio has its own decoder. Give the audio clock enough lead
                // before spending this turn on potentially expensive video frames.
                Some(refill_audio || self.last_at.1 < self.last_at.0)
            }
            (true, false) => Some(false),
            (false, true) => Some(true),
            (false, false) => None,
        }
    }

    fn fail(&mut self, e: Error) {
        sex_pdx::serial_record!("[media.decode.failed] err={}", e.0);
        self.error = Some(e);
        self.eof = true;
        if let Some(s) = self.sound.as_mut() { s.close(); }
    }
}

impl Drop for Player {
    fn drop(&mut self) {
        if let Some(s) = self.sound.as_mut() {
            s.skip();
            s.close();
        }
    }
}

#[cfg(test)]
mod mix_tests {
    use super::*;

    #[test]
    fn mix_output_buffers_and_drains_pcm_for_all_players() {
        let mut p = Player::new(
            Decoder::open(Box::new(Vec::<u8>::new())).unwrap_or_else(|_| Decoder {
                s: core::ptr::null_mut(),
                io: Box::new(Io { src: Box::new(Vec::<u8>::new()), at: 0 }),
                info: Info {
                    width: 0,
                    height: 0,
                    fps: (0, 0),
                    duration_ms: 0,
                    video_codec: Name::default(),
                    sample_rate: 48_000,
                    channels: 2,
                    audio_codec: Name::default(),
                    format: Name::default(),
                },
                parked: false,
                stalled: false,
                sought: None,
                lost: 0,
                waiting: false,
            }),
            0,
            0,
            false,
            true,
        );
        p.set_mix_output(true);
        assert!(p.mix_output());
        assert!(!p.has_sound());
        // Simulate decoded PCM frames fed into the player's mix queue (covers Blob, Growing, MSE, and Relay players).
        p.pcm = alloc::vec![[1234, -1234], [5678, -5678], [42, -42]];
        p.left = (0, 3);
        p.pad = 2;
        assert!(p.feed());
        let mut drained = Vec::new();
        let n = p.take_pcm(&mut drained, 8);
        assert_eq!(n, 5);
        assert_eq!(drained, alloc::vec![[0, 0], [0, 0], [1234, -1234], [5678, -5678], [42, -42]]);
        assert_eq!(p.heard, 5);
        // Switching back clears buffered mix frames cleanly.
        p.mix_pcm.push_back([1, 1]);
        p.set_mix_output(false);
        assert!(!p.mix_output());
        assert!(p.mix_pcm.is_empty());
    }
}
/// How a decoded video frame is mapped into a target viewport rectangle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScaleMode {
    /// Preserve aspect ratio, fitting entirely inside the viewport (letterbox/pillarbox).
    Fit,
    /// Preserve aspect ratio, filling the entire viewport (center-cropped).
    Fill,
}

/// Target rectangle inside a destination pixel buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ViewportRect {
    pub x: usize,
    pub y: usize,
    pub w: usize,
    pub h: usize,
}

/// Zero-allocation strided blit from a decoded XRGB/BGRA frame (`src_w`×`src_h`) directly
/// into `dst` (`dst_stride`×`dst_h`) within `rect`. Uses fast `copy_from_slice` on 1:1
/// matches and 16.16 fixed-point scaling otherwise, filling letterbox margins with `bg`.
pub fn blit_frame(
    src: &[u32],
    src_w: usize,
    src_h: usize,
    dst: &mut [u32],
    dst_stride: usize,
    dst_h: usize,
    rect: ViewportRect,
    mode: ScaleMode,
    bg: u32,
) {
    let rx0 = rect.x.min(dst_stride);
    let ry0 = rect.y.min(dst_h);
    let rx1 = rect.x.saturating_add(rect.w).min(dst_stride);
    let ry1 = rect.y.saturating_add(rect.h).min(dst_h);
    let rw = rx1.saturating_sub(rx0);
    let rh = ry1.saturating_sub(ry0);
    if rw == 0 || rh == 0 {
        return;
    }
    if src.is_empty() || src_w == 0 || src_h == 0 || src.len() < src_w.saturating_mul(src_h) {
        for y in ry0..ry1 {
            let row = y * dst_stride;
            if row + rx1 <= dst.len() {
                dst[row + rx0..row + rx1].fill(bg);
            }
        }
        return;
    }

    // Compute destination draw box and source crop box in fixed-point-safe integer math.
    let (draw_x, draw_y, draw_w, draw_h, crop_x, crop_y, crop_w, crop_h) = match mode {
        ScaleMode::Fit => {
            // Compare src_w / src_h vs rw / rh via cross-multiplication.
            let (dw, dh) = if (src_w as u64) * (rh as u64) >= (rw as u64) * (src_h as u64) {
                let dw = rw;
                let dh = (((rw as u64) * (src_h as u64)) / (src_w as u64)).max(1) as usize;
                (dw, dh.min(rh))
            } else {
                let dh = rh;
                let dw = (((rh as u64) * (src_w as u64)) / (src_h as u64)).max(1) as usize;
                (dw.min(rw), dh)
            };
            let dx = rx0 + (rw - dw) / 2;
            let dy = ry0 + (rh - dh) / 2;
            (dx, dy, dw, dh, 0usize, 0usize, src_w, src_h)
        }
        ScaleMode::Fill => {
            let (cw, ch) = if (src_w as u64) * (rh as u64) >= (rw as u64) * (src_h as u64) {
                // Source is wider than viewport: crop left/right.
                let cw = (((src_h as u64) * (rw as u64)) / (rh as u64)).clamp(1, src_w as u64) as usize;
                (cw, src_h)
            } else {
                // Source is taller than viewport: crop top/bottom.
                let ch = (((src_w as u64) * (rh as u64)) / (rw as u64)).clamp(1, src_h as u64) as usize;
                (src_w, ch)
            };
            let cx = (src_w - cw) / 2;
            let cy = (src_h - ch) / 2;
            (rx0, ry0, rw, rh, cx, cy, cw, ch)
        }
    };

    // Fill letterbox top/bottom bands.
    for y in ry0..draw_y {
        let row = y * dst_stride;
        if row + rx1 <= dst.len() {
            dst[row + rx0..row + rx1].fill(bg);
        }
    }
    for y in (draw_y + draw_h)..ry1 {
        let row = y * dst_stride;
        if row + rx1 <= dst.len() {
            dst[row + rx0..row + rx1].fill(bg);
        }
    }

    let exact_1to1 = crop_w == draw_w && crop_h == draw_h;
    let step_x: u64 = if exact_1to1 {
        1 << 16
    } else {
        ((crop_w as u64) << 16) / (draw_w.max(1) as u64)
    };
    let step_y: u64 = if exact_1to1 {
        1 << 16
    } else {
        ((crop_h as u64) << 16) / (draw_h.max(1) as u64)
    };

    let mut sy_fp: u64 = 0;
    for dy_rel in 0..draw_h {
        let y = draw_y + dy_rel;
        let dst_row_start = y * dst_stride;
        if dst_row_start + rx1 > dst.len() {
            break;
        }
        // Left & right pillarbox bars.
        if draw_x > rx0 {
            dst[dst_row_start + rx0..dst_row_start + draw_x].fill(bg);
        }
        if draw_x + draw_w < rx1 {
            dst[dst_row_start + draw_x + draw_w..dst_row_start + rx1].fill(bg);
        }

        let sy = (crop_y + (sy_fp >> 16) as usize).min(src_h - 1);
        let src_row = &src[sy * src_w..(sy + 1) * src_w];
        let dst_slice = &mut dst[dst_row_start + draw_x..dst_row_start + draw_x + draw_w];

        if exact_1to1 {
            dst_slice.copy_from_slice(&src_row[crop_x..crop_x + draw_w]);
        } else {
            let mut sx_fp: u64 = 0;
            for out_px in dst_slice.iter_mut() {
                let sx = (crop_x + (sx_fp >> 16) as usize).min(src_w - 1);
                *out_px = src_row[sx];
                sx_fp += step_x;
            }
        }
        sy_fp += step_y;
    }
}

impl Player {
    /// Blit the current decoded frame directly into `dst` within `rect` without allocating.
    pub fn blit_into(
        &self,
        dst: &mut [u32],
        dst_stride: usize,
        dst_h: usize,
        rect: ViewportRect,
        mode: ScaleMode,
        bg: u32,
    ) {
        blit_frame(
            &self.current,
            self.w,
            self.h,
            dst,
            dst_stride,
            dst_h,
            rect,
            mode,
            bg,
        );
    }
}
