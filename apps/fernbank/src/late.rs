// SPDX-License-Identifier: GPL-3.0-only
//! Late look on SexOS: the driver copies Shell's newest pointer sample for this
//! program into memory the GPU reads as the last step of a frame, and we compare how
//! old the mouse is in the picture with and without it.
//!
//! Ages run from Shell's time stamp of the sample to our hand-over of the picture to
//! Display, so mouse, USB and the panel are not in them.
use foreplay_showcase::late_look::Taken;
use foreplay_showcase::play::host::HostSession;
use std::cell::UnsafeCell;
use std::time::{Duration, Instant};

/// `struct sexos_nvk_late_sample` (ports/mesa/winsys/sexos_nvk_late.h).
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Sample {
    seq: u32,
    buttons: u32,
    dx: i32,
    dy: i32,
    wheel: i32,
    at: u32,
    tsc: u64,
}

unsafe extern "C" {
    fn sexos_nvk_late_newest(page: *const u8, out: *mut Sample) -> bool;
    fn sexos_nvk_late_put(page: *mut u8, sample: *const Sample);
    fn sexos_nvk_late_attach(mirror: *mut u8) -> bool;
    fn sexos_nvk_late_attach_from(source: *const u8, mirror: *mut u8);
    fn sexos_nvk_late_pump();
}

/// The `--late-test` samples: written by one thread, read by the driver's copy,
/// which skips a sample it catches half written (sexos_nvk_late.c).
#[repr(C, align(4096))]
struct Page(UnsafeCell<[u8; 4096]>);
// SAFETY: only the C calls above touch it, and they use atomics for `head` and `seq`.
unsafe impl Sync for Page {}
static SWING: Page = Page(UnsafeCell::new([0; 4096]));

fn tsc() -> u64 {
    // SAFETY: reading the time stamp counter has no effects.
    unsafe { core::arch::x86_64::_rdtsc() }
}

/// What a frame started with.
#[derive(Clone, Copy, Default)]
struct Began {
    frame: u32,
    seq: u32,
    tsc: u64,
}

pub struct Late {
    /// The page the GPU reads, null while late look is off.
    page: *mut u8,
    /// `--late-test`: samples come from `SWING`, not from Shell.
    test: bool,
    began: [Began; 8],
    frame: u32,
    last: (i16, i16),
    early: Vec<u64>,
    late: Vec<u64>,
    newer: u32,
    /// Age of the newest sample the CPU could see when the picture was shown.
    feed: Vec<u64>,
    /// Pictures whose sample was taken before we waited for them, and pictures shown
    /// when the GPU was already through the next frame too.
    early_taken: u32,
    picture_early: u32,
    next_done: u32,
    since: Instant,
    since_tsc: u64,
}

impl Late {
    pub fn start(session: &mut HostSession, test: bool) -> Self {
        let page = session.late_look().unwrap_or(std::ptr::null_mut());
        let mut attached = false;
        if test {
            let started = Instant::now();
            let _ = std::thread::Builder::new().name("fpkit-swing".into()).spawn(move || {
                let mut s = Sample::default();
                loop {
                    let t = started.elapsed().as_secs_f64();
                    // 200 px each way every 2 s: up to about 80 degrees a second
                    let x = (400.0 + 200.0 * (t * std::f64::consts::PI).sin()) as i16;
                    s.seq = s.seq.wrapping_add(1).max(1);
                    s.at = u32::from(x as u16) | 300 << 16;
                    s.tsc = tsc();
                    // SAFETY: the page is a static and this thread is its only writer.
                    unsafe { sexos_nvk_late_put(SWING.0.get().cast(), &s) };
                    std::thread::sleep(Duration::from_millis(1));
                }
            });
        }
        if !page.is_null() {
            // SAFETY: the engine keeps the page mapped until the process ends.
            attached = unsafe {
                if test {
                    sexos_nvk_late_attach_from(SWING.0.get().cast(), page);
                    true
                } else {
                    sexos_nvk_late_attach(page)
                }
            };
            // The driver copies while it waits for the GPU; this covers the time the
            // program builds the next frame instead.
            let _ = std::thread::Builder::new().name("fpkit-late".into()).spawn(|| loop {
                // SAFETY: may be called from any thread.
                unsafe { sexos_nvk_late_pump() };
                std::thread::sleep(Duration::from_millis(1));
            });
        }
        super::log(&format!("[fpkit.late] on={} page={} test={}", !page.is_null() as u8, attached as u8, test as u8));
        Self {
            page,
            test,
            began: Default::default(),
            frame: 0,
            last: (0, 0),
            early: Vec::new(),
            late: Vec::new(),
            newer: 0,
            feed: Vec::new(),
            early_taken: 0,
            picture_early: 0,
            next_done: 0,
            since: Instant::now(),
            since_tsc: tsc(),
        }
    }

    fn newest(&self) -> Option<Sample> {
        let page: *const u8 = if self.test { SWING.0.get().cast() } else { self.page };
        let mut s = Sample::default();
        // SAFETY: `page` is one of the two pages above.
        (!page.is_null() && unsafe { sexos_nvk_late_newest(page, &mut s) }).then_some(s)
    }

    /// Before a frame: `pointer` is the last position whose motion the game was given.
    pub fn begin(&mut self, session: &mut HostSession, pointer: Option<(i16, i16)>) {
        // the copy must not be older than the messages just read
        // SAFETY: may be called from any thread.
        unsafe { sexos_nvk_late_pump() };
        let s = self.newest();
        let mut pointer = pointer;
        if let (true, Some(s)) = (self.test, s) {
            let at = (s.at as u16 as i16, (s.at >> 16) as u16 as i16);
            if self.last != (0, 0) {
                session.input().mouse_motion((at.0 - self.last.0) as f64, (at.1 - self.last.1) as f64);
            }
            self.last = at;
            pointer = Some(at);
        }
        session.late_pointer(pointer);
        self.frame += 1;
        let s = s.unwrap_or_default();
        self.began[self.frame as usize % 8] = Began { frame: self.frame, seq: s.seq, tsc: s.tsc };
    }

    /// After a picture went to Display; Every 5 s of
    /// moving pictures gives a line. `behind`: how many frames the picture lags the last begun.
    pub fn shown(&mut self, session: &HostSession) -> Option<String> {
        let (behind, taken) = (session.frames_behind(), session.late_taken());
        let now = tsc();
        let shown = self.frame.saturating_sub(behind);
        let b = self.began[shown as usize % 8];
        if b.frame == shown && b.seq != 0 && self.began[(shown as usize + 7) % 8].seq != b.seq {
            self.early.push(now.saturating_sub(b.tsc));
            // without late look the picture keeps the sample it began with
            let t = taken.filter(|t| t.seq != 0).map_or(b.tsc, |t| t.tsc);
            self.newer += (t > b.tsc) as u32;
            self.late.push(now.saturating_sub(t));
            self.feed.push(self.newest().map_or(0, |s| now.saturating_sub(s.tsc)));
            self.early_taken += session.late_early() as u32;
            self.picture_early += session.picture_early() as u32;
            self.next_done += (behind > 0 && session.late_record(0).is_some()) as u32;
        }
        if self.since.elapsed() < Duration::from_secs(5) || self.early.len() < 30 {
            return None;
        }
        let per_ms = now.wrapping_sub(self.since_tsc) as f64 / (self.since.elapsed().as_secs_f64() * 1000.0);
        let stat = |v: &mut Vec<u64>| {
            v.sort_unstable();
            let at = |q: usize| v[(v.len() - 1) * q / 100] as f64 / per_ms;
            let line = format!("p50={:.1} p95={:.1}", at(50), at(95));
            v.clear();
            line
        };
        let n = self.early.len();
        let (early, late, feed) = (stat(&mut self.early), stat(&mut self.late), stat(&mut self.feed));
        let line = format!(
            "[fpkit.late] source={} pictures={n} newer={} begin_age_ms {early} shown_age_ms {late} feed_age_ms {feed} early={} picture_early={} next_done={}",
            if self.test { "swing" } else { "shell" }, self.newer, self.early_taken, self.picture_early, self.next_done,
        );
        (self.newer, self.early_taken, self.picture_early, self.next_done) = (0, 0, 0, 0);
        self.since = Instant::now();
        self.since_tsc = tsc();
        Some(line)
    }
}
