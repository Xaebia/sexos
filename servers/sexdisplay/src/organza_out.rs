// SPDX-License-Identifier: GPL-3.0-only
//! Window content through Organza, the GPU compositor (feature `organza-desktop`).
//!
//! While a frame's body is rastered, each visible run of a program's pixels
//! is recorded ([`record_program_row`]) instead of copied by the CPU. Decor
//! hands back ([`take`]) any part it is about to blend over, and copies that
//! part itself first. After the body ([`finish`]) the runs left become
//! rectangles the GPU copies into the frame span in one submission, and
//! Display waits for it before glass, overlays and the cursor are drawn on
//! top. When the GPU can't (no link yet, too many rectangles, an error), the
//! CPU copies every run instead and the frame is the same as before.
//!
//! The GPU link needs three kernel pieces (frame spans lent to the GPU
//! service, app pixel pages offered to it, a shared scene page). Until they
//! land [`link::submit`] answers false and this module is the CPU path with
//! the copies moved to the end of the body: what an x17 run checks first.
//!
//! Without the feature, [`ON`] is false and every function returns at once.

use organza::defer::{Deferred, Piece, Run};

pub const ON: bool = cfg!(feature = "organza-desktop");

/// Runs one frame can defer: a 1080-row screen with a few windows a row.
const RUNS: usize = 4096;

#[derive(Clone, Copy)]
struct Source { k: u16, page: u8, base: u64, width: usize, height: usize }
impl Source { const EMPTY: Source = Source { k: 0, page: 0, base: 0, width: 0, height: 0 }; }

struct Frame {
    fb: *mut u32,
    w: usize,
    h: usize,
    runs: Deferred<RUNS>,
    sources: [Source; organza::wire::MAX_SOURCES],
    nsrc: usize,
}

static mut FRAME: Frame = Frame { fb: core::ptr::null_mut(), w: 0, h: 0, runs: Deferred::new(),
    sources: [Source::EMPTY; organza::wire::MAX_SOURCES], nsrc: 0 };

/// Counters for `[display.organza]`: frames done by the GPU and by the CPU,
/// runs recorded, runs refused (copied at once), runs handed back to decor.
static mut STATS: [u64; 5] = [0; 5];
const S_GPU: usize = 0;
const S_CPU: usize = 1;
const S_RUNS: usize = 2;
const S_REFUSED: usize = 3;
const S_TAKEN: usize = 4;
static mut LOGGED_AT: u64 = 0;

fn frame() -> &'static mut Frame { unsafe { &mut *core::ptr::addr_of_mut!(FRAME) } }
fn stat(i: usize, n: u64) { unsafe { (*core::ptr::addr_of_mut!(STATS))[i] += n; } }

/// Starts recording for a body pass over the packed private frame `fb`.
pub fn begin(fb: *mut u32, w: usize, h: usize) {
    if !ON { return; }
    let f = frame();
    f.fb = if w <= u16::MAX as usize && h <= u16::MAX as usize { fb } else { core::ptr::null_mut() };
    f.w = w;
    f.h = h;
    f.runs.clear();
    f.nsrc = 0;
}

/// Whether runs are being recorded now.
pub fn active() -> bool { ON && !frame().fb.is_null() }

/// text_run's program span (`src` in row `k`'s shown page, `from..to` of frame
/// row `y`, written at `row`): true when it was deferred, false to copy it now.
pub fn record_program_row(row: *mut u32, y: usize, from: usize, to: usize, src: *const u32, owner_pd: u32) -> bool {
    if !active() { return false; }
    let f = frame();
    // Only straight into the frame: scratch rows (decor's selected row) copy at once.
    if row != unsafe { f.fb.add(y * f.w) } || to > f.w || from >= to { return false; }
    let Some(k) = sex_pdx::pixel_region::index_of(owner_pd) else { return false };
    let base = crate::pixel_page_base(k);
    let (pw, ph) = unsafe { (*core::ptr::addr_of!(crate::PIXEL_SIZE))[k] };
    let page = unsafe { (*core::ptr::addr_of!(crate::PIXEL_PAGE))[k] } as u8;
    if base == 0 || pw == 0 || ph == 0 || pw > u16::MAX as usize || (src as u64) < base { return false; }
    let off = ((src as u64 - base) / 4) as usize;
    let (sx, sy) = (off % pw, off / pw);
    if sy >= ph || sx + (to - from) > pw { return false; }
    let Some(source) = source_slot(f, k, page, base, pw, ph) else { stat(S_REFUSED, 1); return false };
    let run = Run { y: y as u16, x0: from as u16, x1: to as u16, source, sx: sx as u16, sy: sy as u16 };
    if f.runs.push(run) { stat(S_RUNS, 1); true } else { stat(S_REFUSED, 1); false }
}

fn source_slot(f: &mut Frame, k: usize, page: u8, base: u64, width: usize, height: usize) -> Option<u8> {
    if let Some(i) = f.sources[..f.nsrc].iter().position(|s| s.k as usize == k && s.page == page && s.base == base) {
        return Some(i as u8);
    }
    if f.nsrc == f.sources.len() { return None; }
    f.sources[f.nsrc] = Source { k: k as u16, page, base, width, height };
    f.nsrc += 1;
    Some((f.nsrc - 1) as u8)
}

/// Decor is about to blend over columns `a..b` of row `y`: copy whatever of
/// it is still deferred now.
pub fn take(y: usize, a: usize, b: usize) {
    if !active() || y > u16::MAX as usize { return; }
    let f = frame();
    let (fb, w, sources) = (f.fb, f.w, f.sources);
    let n = f.runs.take(y as u16, a.min(u16::MAX as usize) as u16, b.min(u16::MAX as usize) as u16,
        |r| cpu_copy(fb, w, &sources, r));
    stat(S_TAKEN, n as u64);
}

/// The body pass is done: the GPU copies what is still deferred, or the CPU
/// does. `span` is the frame span (0 or 1) `fb` is, when known.
pub fn finish(span: Option<u8>) {
    if !active() { return; }
    let f = frame();
    if !f.runs.is_empty() {
        let mut pieces = [Piece::EMPTY; organza::wire::MAX_ITEMS];
        let gpu = match (span, f.runs.pieces(&mut pieces)) {
            (Some(span), Some(n)) => link::submit(span, f.w, f.h, &f.sources[..f.nsrc], &pieces[..n]),
            _ => false,
        };
        if gpu {
            stat(S_GPU, 1);
        } else {
            for r in f.runs.runs() { cpu_copy(f.fb, f.w, &f.sources, r); }
            stat(S_CPU, 1);
        }
    }
    f.runs.clear();
    f.fb = core::ptr::null_mut();
    let s = unsafe { *core::ptr::addr_of!(STATS) };
    let frames = s[S_GPU] + s[S_CPU];
    if frames % 600 == 1 && frames != unsafe { LOGGED_AT } {
        unsafe { LOGGED_AT = frames; }
        log();
    }
}

/// `[display.organza]` once in a while: how frames got their content.
pub fn log() {
    if !ON { return; }
    let s = unsafe { *core::ptr::addr_of!(STATS) };
    sex_pdx::serial_record!("[display.organza] gpu={} cpu={} runs={} refused={} taken={} link={}",
        s[S_GPU], s[S_CPU], s[S_RUNS], s[S_REFUSED], s[S_TAKEN], link::ready() as u8);
}

/// The copy text_run would have made, for one run.
fn cpu_copy(fb: *mut u32, w: usize, sources: &[Source], r: &Run) {
    let s = sources[r.source as usize];
    if s.base == 0 { return; }
    let src = (s.base as *const u32).wrapping_add(r.sy as usize * s.width + r.sx as usize);
    let out = unsafe { fb.add(r.y as usize * w + r.x0 as usize) };
    for i in 0..r.width() {
        unsafe { core::ptr::write(out.add(i), core::ptr::read_volatile(src.add(i)) & 0x00FF_FFFF); }
    }
}

/// The link to Organza in the GPU service (PD53).
mod link {
    use organza::defer::Piece;
    use organza::wire::{Header, Page, Source as WireSource, SourceKind, WireItem};
    use organza::{Op, Rect};

    /// The scene page Display writes and PD53 reads (kernel piece 3). Zero
    /// until the kernel thread names them: the link stays off.
    pub const SCENE_SLOT: u64 = 0;
    pub const SCENE_REGION_ID: u64 = 0;

    static mut SEQUENCE: u64 = 0;

    pub fn ready() -> bool { SCENE_SLOT != 0 && SCENE_REGION_ID != 0 }

    /// Hands one frame's copies to PD53 and waits until the GPU has done
    /// them. False leaves them to the CPU.
    pub fn submit(span: u8, w: usize, h: usize, sources: &[super::Source], pieces: &[Piece]) -> bool {
        if !ready() || span > 1 { return false; }
        let mut wire = [WireSource { kind: SourceKind::AppPage, row: 0, page: 0, opaque: true, width: 0, height: 0, pitch: 0, va: 0 };
            organza::wire::MAX_SOURCES];
        for (o, s) in wire.iter_mut().zip(sources) {
            if !offered(s) { return false; }
            *o = WireSource { kind: SourceKind::AppPage, row: s.k, page: s.page, opaque: true,
                width: s.width as u16, height: s.height as u16, pitch: (s.width * 4) as u32, va: s.base };
        }
        let mut items = [WireItem { source: 0, op: Op::Copy, alpha: 255, dst: Rect::new(0, 0, 0, 0), sx: 0, sy: 0, color: 0 };
            organza::wire::MAX_ITEMS];
        for (o, p) in items.iter_mut().zip(pieces) {
            *o = WireItem { source: p.source + 1, op: Op::Copy, alpha: 255, dst: p.dst, sx: p.sx, sy: p.sy, color: 0 };
        }
        let Some(page) = scene_page() else { return false };
        let sequence = unsafe { SEQUENCE = SEQUENCE.wrapping_add(1); SEQUENCE };
        let header = Header { sequence, target: span, clip: Rect::new(0, 0, w as i32, h as i32),
            sources: sources.len() as u8, items: pieces.len() as u16 };
        if !Page::encode(page, &header, &wire[..sources.len()], &items[..pieces.len()]) { return false; }
        frame_call(sequence)
    }

    /// Kernel piece 2: the app page offered to PD53 (READ, fully backed,
    /// per window page). Not there yet.
    fn offered(_s: &super::Source) -> bool { false }
    /// Kernel piece 3: Display's writable view of the scene page.
    fn scene_page() -> Option<&'static mut [u8]> { None }
    /// OP_FRAME to PD53 and its answer (the sequence, or an error word).
    fn frame_call(_sequence: u64) -> bool { false }
}
