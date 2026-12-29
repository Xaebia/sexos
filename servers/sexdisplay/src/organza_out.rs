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
struct Source { k: u16, page: u8, base: u64, width: usize, height: usize, image: Option<Image> }
impl Source { const EMPTY: Source = Source { k: 0, page: 0, base: 0, width: 0, height: 0, image: None }; }

/// A program's own GPU image shown in its window instead of its pixel page
/// (a Vulkan swapchain image): Organza reads it straight from GPU memory.
#[derive(Clone, Copy)]
struct Image { program: u32, object: u32, offset: u64, stride: u32, width: u16, height: u16 }

struct Frame {
    fb: *mut u32,
    w: usize,
    h: usize,
    runs: Deferred<RUNS>,
    sources: [Source; organza::wire::MAX_SOURCES],
    nsrc: usize,
    /// A program whose page the GPU can't read (row pitch): its rows are refused
    /// at once for the rest of this frame, without looking it up again.
    unusable: u32,
}

static mut FRAME: Frame = Frame { fb: core::ptr::null_mut(), w: 0, h: 0, runs: Deferred::new(),
    sources: [Source::EMPTY; organza::wire::MAX_SOURCES], nsrc: 0, unusable: 0 };

/// Counters for `[display.organza]`: frames done by the GPU and by the CPU,
/// runs recorded, runs refused (copied at once), runs handed back to decor.
static mut STATS: [u64; 9] = [0; 9];
const S_GPU: usize = 0;
const S_CPU: usize = 1;
const S_RUNS: usize = 2;
const S_REFUSED: usize = 3;
const S_TAKEN: usize = 4;
/// Frames whose span was unknown, frames with more pieces than a scene holds,
/// and raster frames with no program content at all.
const S_NOSPAN: usize = 5;
const S_MANY: usize = 6;
const S_EMPTY: usize = 7;
/// Full-screen frames drawn by one GPU copy.
const S_FULL: usize = 8;
static mut LOGGED_TICK: u64 = 0;
/// How often the summary line is written while Display draws.
const LOG_EVERY_MS: u64 = 60_000;
static mut LOGGED_AT: u64 = 0;

fn frame() -> &'static mut Frame { unsafe { &mut *core::ptr::addr_of_mut!(FRAME) } }
fn stat(i: usize, n: u64) { unsafe { (*core::ptr::addr_of_mut!(STATS))[i] += n; } }

/// Starts recording for a body pass over the packed private frame `fb`.
pub fn begin(fb: *mut u32, w: usize, h: usize) {
    if !ON { return; }
    let f = frame();
    // Nothing to hand over while PD53 is away or the link waits: text_run copies at
    // once, as without Organza (x17 v668: recording for a link that never answered
    // cost Doom 7-9 %).
    if !link::enabled() || !link::ready() {
        f.fb = core::ptr::null_mut();
        return;
    }
    f.fb = if w <= u16::MAX as usize && h <= u16::MAX as usize { fb } else { core::ptr::null_mut() };
    f.w = w;
    f.h = h;
    f.runs.clear();
    f.nsrc = 0;
    f.unusable = 0;
}

/// Whether runs are being recorded now.
pub fn active() -> bool { ON && !frame().fb.is_null() }

/// Whether any run is deferred now (decor's take-back has nothing to do otherwise).
pub fn pending() -> bool { active() && !frame().runs.is_empty() }

/// text_run's program span (`src` in row `k`'s shown page, `from..to` of frame
/// row `y`, written at `row`): true when it was deferred, false to copy it now.
pub fn record_program_row(row: *mut u32, y: usize, from: usize, to: usize, src: *const u32, owner_pd: u32) -> bool {
    if !active() { return false; }
    let f = frame();
    // Only straight into the frame: scratch rows (decor's selected row) copy at once.
    if owner_pd == f.unusable || row != unsafe { f.fb.add(y * f.w) } || to > f.w || from >= to { return false; }
    let Some(k) = sex_pdx::pixel_region::index_of(owner_pd) else { return false };
    let base = crate::pixel_page_base(k);
    let (pw, ph) = unsafe { (*core::ptr::addr_of!(crate::PIXEL_SIZE))[k] };
    let page = unsafe { (*core::ptr::addr_of!(crate::PIXEL_PAGE))[k] } as u8;
    // The 2D engine reads pitch-linear rows at a multiple of 64 bytes.
    if base == 0 || pw == 0 || ph == 0 || pw > u16::MAX as usize || (pw * 4) % 64 != 0 { f.unusable = owner_pd; return false; }
    if (src as u64) < base { return false; }
    let off = ((src as u64 - base) / 4) as usize;
    let (sx, sy) = (off % pw, off / pw);
    if sy >= ph || sx + (to - from) > pw { return false; }
    let image = shown_image(owner_pd, pw, ph);
    let Some(source) = source_slot(f, k, page, base, pw, ph, image) else { stat(S_REFUSED, 1); return false };
    let run = Run { y: y as u16, x0: from as u16, x1: to as u16, source, sx: sx as u16, sy: sy as u16 };
    if f.runs.push(run) { stat(S_RUNS, 1); true } else { stat(S_REFUSED, 1); false }
}

/// The swapchain image `owner_pd` presented last, when the GPU link is up
/// (else the page, which the program then fills). An image of another size
/// than the window page is stretched to the page's size by the same GPU copy
/// (a game rendering below its window size gets upscaled for free).
fn shown_image(owner_pd: u32, width: usize, height: usize) -> Option<Image> {
    if !link::enabled() || !link::ready() || width == 0 || height == 0 || no_image(owner_pd) { return None; }
    let i = unsafe { (*core::ptr::addr_of!(crate::VK_SWAPCHAINS)).shown_image(owner_pd) }?;
    let fits = i.width != 0 && i.height != 0 && (i.stride_bytes as u64) >= i.width as u64 * 4;
    // The engine steps the source in 32.32: keep the ratio well inside it.
    let sane = (i.width as usize) <= width * 16 && (i.height as usize) <= height * 16;
    (fits && sane && i.stride_bytes % 64 == 0 && i.offset <= u32::MAX as u64)
        .then_some(Image { program: owner_pd, object: i.object, offset: i.offset, stride: i.stride_bytes,
            width: i.width, height: i.height })
}

/// Programs whose images PD53 refused (x17 v645: a program that ended while its window
/// stayed): their windows go back to the page path, and their presents to the copy
/// path, until the program's exit is acked (`forget`).
static mut NO_IMAGE: [u32; 8] = [0; 8];
fn no_image(pd: u32) -> bool { pd != 0 && unsafe { (*core::ptr::addr_of!(NO_IMAGE)).contains(&pd) } }
fn refuse_images(sources: &[Source]) {
    for s in sources {
        let Some(i) = s.image else { continue };
        if no_image(i.program) { continue; }
        let list = unsafe { &mut *core::ptr::addr_of_mut!(NO_IMAGE) };
        // Full: the oldest entry goes (its program is long gone or retries once).
        list.rotate_right(1);
        list[0] = i.program;
        sex_pdx::serial_record!("[display.organza] images off program={}", i.program);
    }
}

/// Whether Organza draws `owner_pd`'s presented image now: the present reply tells
/// the program it need not copy the image into its window page.
pub fn composes_image(owner_pd: u32) -> bool {
    if !ON { return false; }
    let (w, h) = sex_pdx::pixel_region::index_of(owner_pd)
        .map_or((0, 0), |k| unsafe { (*core::ptr::addr_of!(crate::PIXEL_SIZE))[k] });
    (unsafe { CHECKED }) >= CHECK_FRAMES && shown_image(owner_pd, w, h).is_some()
}

fn source_slot(f: &mut Frame, k: usize, page: u8, base: u64, width: usize, height: usize, image: Option<Image>) -> Option<u8> {
    if let Some(i) = f.sources[..f.nsrc].iter().position(|s| s.k as usize == k && s.page == page && s.base == base) {
        return Some(i as u8);
    }
    if f.nsrc == f.sources.len() { return None; }
    f.sources[f.nsrc] = Source { k: k as u16, page, base, width, height, image };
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
            (Some(span), Some(n)) => link::submit(span, f.w, f.h, &f.sources[..f.nsrc], &pieces[..n], None),
            (None, _) => { stat(S_NOSPAN, 1); false }
            (_, None) => { stat(S_MANY, 1); false }
        };
        if gpu && !check(f) { link::disable("check"); }
        if gpu && link::enabled() {
            stat(S_GPU, 1);
        } else {
            for r in f.runs.runs() { cpu_copy(f.fb, f.w, &f.sources, r); }
            stat(S_CPU, 1);
        }
    } else {
        stat(S_EMPTY, 1);
    }
    f.runs.clear();
    f.fb = core::ptr::null_mut();
    maybe_log();
}

/// The stats line every LOG_EVERY_MS of frames (windowed or full screen).
fn maybe_log() {
    let s = unsafe { *core::ptr::addr_of!(STATS) };
    let frames = s[S_GPU] + s[S_CPU] + s[S_FULL];
    let now = sex_pdx::get_ticks();
    if (frames == 1 && unsafe { LOGGED_AT } == 0) || now.saturating_sub(unsafe { LOGGED_TICK }) >= LOG_EVERY_MS {
        unsafe { LOGGED_AT = frames.max(1); LOGGED_TICK = now; }
        log();
    }
}

/// `[display.organza]` once in a while: how frames got their content.
pub fn log() {
    if !ON { return; }
    let s = unsafe { *core::ptr::addr_of!(STATS) };
    sex_pdx::serial_record!("[display.organza] gpu={} full={} cpu={} runs={} refused={} taken={} empty={} nospan={} many={} link={} enabled={}",
        s[S_GPU], s[S_FULL], s[S_CPU], s[S_RUNS], s[S_REFUSED], s[S_TAKEN], s[S_EMPTY], s[S_NOSPAN], s[S_MANY], link::ready() as u8, link::enabled() as u8);
}

/// A full-screen program: one GPU copy of its page (or its own Vulkan
/// image) onto the whole frame, stretched when the sizes differ, in place of
/// Display's CPU copy of every pixel. Only once windowed frames proved the
/// link. False: nothing drawn, the caller paints on the CPU.
pub fn fullscreen(fb: *mut u32, w: usize, h: usize, span: Option<u8>, owner_pd: u32) -> bool {
    if !ON || fb.is_null() || !link::enabled() || !link::ready() || unsafe { CHECKED } < CHECK_FRAMES { return false; }
    let Some(span) = span else { return false };
    let Some(k) = sex_pdx::pixel_region::index_of(owner_pd) else { return false };
    let base = crate::pixel_page_base(k);
    let (pw, ph) = unsafe { (*core::ptr::addr_of!(crate::PIXEL_SIZE))[k] };
    let page = unsafe { (*core::ptr::addr_of!(crate::PIXEL_PAGE))[k] } as u8;
    if base == 0 || pw == 0 || ph == 0 || pw > u16::MAX as usize || (pw * 4) % 64 != 0 { return false; }
    if w == 0 || h == 0 || w > u16::MAX as usize || h > u16::MAX as usize { return false; }
    let image = shown_image(owner_pd, pw, ph);
    let sources = [Source { k: k as u16, page, base, width: pw, height: ph, image }];
    let pieces = [Piece { source: 0, dst: organza::Rect::new(0, 0, w as i32, h as i32), sx: 0, sy: 0 }];
    let gpu = link::submit(span, w, h, &sources, &pieces, Some((w as u16, h as u16)));
    stat(if gpu { S_FULL } else { S_CPU }, 1);
    maybe_log();
    gpu
}

/// GPU frames compared word by word with the CPU copy before the link is trusted.
const CHECK_FRAMES: u64 = 3;
static mut CHECKED: u64 = 0;

/// The first GPU frames: every deferred pixel against its source. False
/// when any colour differs (the frame is then redone on the CPU).
fn check(f: &Frame) -> bool {
    if unsafe { CHECKED } >= CHECK_FRAMES { return true; }
    let (mut words, mut same_rgb, mut same_all) = (0u64, 0u64, 0u64);
    for r in f.runs.runs() {
        let s = f.sources[r.source as usize];
        // A program image is not in Display's reach: the window page check covers the link.
        if s.image.is_some() { continue; }
        let src = (s.base as *const u32).wrapping_add(r.sy as usize * s.width + r.sx as usize);
        let out = unsafe { f.fb.add(r.y as usize * f.w + r.x0 as usize) };
        for i in 0..r.width() {
            let (g, c) = unsafe { (core::ptr::read_volatile(out.add(i)), core::ptr::read_volatile(src.add(i))) };
            words += 1;
            if g & 0x00FF_FFFF == c & 0x00FF_FFFF { same_rgb += 1; }
            if g == c & 0x00FF_FFFF { same_all += 1; }
        }
    }
    unsafe { CHECKED += 1; }
    sex_pdx::serial_record!("[display.organza.check] frame={} words={} same_rgb={} same_all={} ok={}",
        unsafe { CHECKED }, words, same_rgb, same_all, (same_rgb == words) as u8);
    same_rgb == words
}

/// A message set aside while a frame waited for the GPU service.
pub fn stashed() -> Option<sex_pdx::PdxMessage> { if ON { link::stashed() } else { None } }

/// `program`'s window is gone: the GPU service returns its page loans (before Display acks the exit).
pub fn forget(program: u32) {
    if !ON { return; }
    unsafe { (*core::ptr::addr_of_mut!(NO_IMAGE)).iter_mut().filter(|p| **p == program).for_each(|p| *p = 0); }
    link::forget(program);
}

/// The copy text_run would have made, for one run.
fn cpu_copy(fb: *mut u32, w: usize, sources: &[Source], r: &Run) {
    let s = sources[r.source as usize];
    if s.base == 0 { return; }
    let src = (s.base as *const u32).wrapping_add(r.sy as usize * s.width + r.sx as usize);
    let out = unsafe { fb.add(r.y as usize * w + r.x0 as usize) };
    for i in 0..r.width() {
        unsafe { *out.add(i) = *src.add(i) & 0x00FF_FFFF; }
    }
}

/// The link to Organza in the GPU service (PD53).
mod link {
    use organza::defer::Piece;
    use organza::wire::{Header, Page, Source as WireSource, SourceKind, WireItem};
    use organza::{Op, Rect};

    use sex_pdx::display_frames::{SCENE_BYTES, SCENE_REGION_ID, SCENE_SLOT};

    /// Display's route to the GPU service (kernel PR 1535): absent on a boot
    /// without it, and then the call fails and Display keeps the CPU path.
    use sex_pdx::display_frames::GPU_ROUTE_SLOT;

    static mut SEQUENCE: u64 = 0;
    /// Display's view of the scene page: 0 not looked up, 1 absent, else its address.
    static mut SCENE: u64 = 0;

    /// The scene page exists (kernel PR 1532, a boot with the GPU service).
    pub fn ready() -> bool { GPU_ROUTE_SLOT != 0 && scene_page().is_some() }

    /// Hands one frame's copies to PD53 and waits until the GPU has done
    /// them. False leaves them to the CPU.
    /// `shown`: every piece is in an image stretched to this size (the full
    /// screen); None: pieces are in window-page pixels.
    pub fn submit(span: u8, w: usize, h: usize, sources: &[super::Source], pieces: &[Piece], shown: Option<(u16, u16)>) -> bool {
        if span > 1 || !enabled() || !ready() { return false; }
        let mut wire = [WireSource { kind: SourceKind::AppPage, row: 0, page: 0, opaque: true, width: 0, height: 0, pitch: 0, va: 0, program: 0, offset: 0 };
            organza::wire::MAX_SOURCES];
        for (o, s) in wire.iter_mut().zip(sources) {
            if let Some(i) = s.image {
                *o = WireSource { kind: SourceKind::ClientImage, row: s.k, page: 0, opaque: true,
                    width: i.width, height: i.height, pitch: i.stride, va: i.object as u64,
                    program: i.program, offset: i.offset as u32 };
                continue;
            }
            let Some((program, va)) = offer(s) else { return false };
            *o = WireSource { kind: SourceKind::AppPage, row: s.k, page: s.page, opaque: true,
                width: s.width as u16, height: s.height as u16, pitch: (s.width * 4) as u32, va, program, offset: 0 };
        }
        let mut items = [WireItem { source: 0, op: Op::Copy, alpha: 255, dst: Rect::new(0, 0, 0, 0), sx: 0, sy: 0, color: 0, sw: 0, sh: 0 };
            organza::wire::MAX_ITEMS];
        for (o, p) in items.iter_mut().zip(pieces) {
            // Pieces are in window-page pixels; an image of another size is
            // stretched to the page (sw/sh), else drawn 1:1.
            let s = &sources[p.source as usize];
            let (iw, ih) = s.image.map_or((s.width, s.height), |i| (i.width as usize, i.height as usize));
            let (sw, sh) = match shown {
                Some((sw, sh)) if (sw as usize, sh as usize) != (iw, ih) => (sw, sh),
                Some(_) => (0, 0),
                None if (iw, ih) != (s.width, s.height) => (s.width as u16, s.height as u16),
                None => (0, 0),
            };
            *o = WireItem { source: p.source + 1, op: Op::Copy, alpha: 255, dst: p.dst, sx: p.sx, sy: p.sy, color: 0, sw, sh };
        }
        let Some(page) = scene_page() else { return false };
        let sequence = unsafe { SEQUENCE = SEQUENCE.wrapping_add(1); SEQUENCE };
        let header = Header { sequence, target: span, clip: Rect::new(0, 0, w as i32, h as i32),
            sources: sources.len() as u8, items: pieces.len() as u16 };
        if !Page::encode(page, &header, &wire[..sources.len()], &items[..pieces.len()]) { return false; }
        match call(organza::wire::OP_FRAME, sequence) {
            Ok(answer) if answer == sequence => {
                let fails = unsafe { core::mem::replace(&mut FAILS, 0) };
                if fails != 0 { sex_pdx::serial_record!("[display.organza] link back after={} tick={}", fails, sex_pdx::get_ticks()); }
                true
            }
            result => {
                // An error word or no answer: this frame goes to the CPU. The
                // page is spoiled first so a late PD53 never draws it (it
                // refuses a page without MAGIC). No answer or GPU_LOST: PD53
                // may still be starting (x17 v514: the first frame came before
                // it served), so ask again later instead of stopping for good.
                page[..4].fill(0);
                match result {
                    Ok(answer) => {
                        sex_pdx::serial_record!("[display.organza] frame refused sequence={} answer={:#x}", sequence, answer);
                        if answer == organza::wire::GPU_LOST { pause("gpu_lost", answer); }
                        // u64::MAX: the GPU service has no Organza (built without it): stop asking every frame.
                        if answer == u64::MAX { pause("no_organza", answer); }
                        if answer == organza::wire::UNKNOWN_SOURCE { super::refuse_images(sources); }
                    }
                    Err((why, detail)) => pause(why, detail),
                }
                false
            }
        }
    }

    static mut DISABLED: bool = false;
    /// Failed calls in a row and the tick before which Display does not ask again.
    static mut FAILS: u32 = 0;
    static mut PAUSED_UNTIL: u64 = 0;
    /// Longest wait between asks. PD53 goes away on every RTX release and comes
    /// back as a fresh process on wake (live switching), so Display never stops
    /// asking for good; only a pixel mismatch turns the link off.
    const MAX_WAIT_MS: u64 = 8000;
    pub fn enabled() -> bool { unsafe { !DISABLED && sex_pdx::get_ticks() >= PAUSED_UNTIL } }
    /// A call PD53 did not take or answer: wait 1, 2, 4, 8, 8 ... s.
    fn pause(why: &str, detail: u64) {
        let fails = unsafe { FAILS = FAILS.saturating_add(1); FAILS };
        let wait_ms = (1000u64 << (fails - 1).min(3)).min(MAX_WAIT_MS);
        unsafe { PAUSED_UNTIL = sex_pdx::get_ticks().saturating_add(wait_ms); }
        // A PD53 that comes back is a new process: offer every page again
        // (a new offer for a row replaces the standing one).
        unsafe { (*core::ptr::addr_of_mut!(OFFERS)).iter_mut().for_each(|o| *o = (0, 0, 0, 0, 0)); }
        // Log the first misses of a run of misses, then every 64th.
        if fails <= 4 || fails % 64 == 0 {
            sex_pdx::serial_record!("[display.organza] link paused reason={} detail={:#x} fails={} wait_ms={} tick={}", why, detail, fails, wait_ms, sex_pdx::get_ticks());
        }
    }
    pub fn disable(why: &str) {
        if unsafe { DISABLED } { return; }
        unsafe { DISABLED = true; }
        sex_pdx::serial_record!("[display.organza] link off reason={}", why);
    }

    /// Per program row: the offer PD53 may take (page, offset, bytes, program, va).
    static mut OFFERS: [(u8, u64, u64, u32, u64); crate::PROGRAM_ROWS] = [(0, 0, 0, 0, 0); crate::PROGRAM_ROWS];

    /// Kernel PR 1535: row `k`'s shown page offered to PD53 (READ), the
    /// bytes the picture covers. One offer stands per program; a page flip or
    /// resize replaces it.
    fn offer(s: &super::Source) -> Option<(u32, u64)> {
        let k = s.k as usize;
        let region = unsafe { (*core::ptr::addr_of!(crate::PIXEL_REGIONS))[k] };
        if region == 0 || s.base < region { return None; }
        let offset = s.base - region;
        let bytes = ((s.width * s.height * 4) as u64).div_ceil(4096) * 4096;
        let o = unsafe { &mut (*core::ptr::addr_of_mut!(OFFERS))[k] };
        if o.4 != 0 && o.0 == s.page && o.1 == offset && o.2 == bytes { return Some((o.3, o.4)); }
        // A step is refused unless each page has a frame: touch each from here.
        let mut at = 0;
        while at < bytes { unsafe { core::ptr::read_volatile((s.base + at) as *const u8); } at += 4096; }
        match sex_pdx::dma_lend::offer_shown(sex_pdx::pixel_region::display_slot(k), offset, bytes, sex_pdx::nvidia_gpu::GPU_PD) {
            Ok((program, va)) => {
                *o = (s.page, offset, bytes, program, va);
                Some((program, va))
            }
            Err(status) => {
                sex_pdx::serial_record!("[display.organza] offer refused row={} offset={:#x} bytes={} status={:#x}", k, offset, bytes, status);
                None
            }
        }
    }

    /// Display is about to ack `program`'s exit: PD53 returns its loans first.
    pub fn forget(program: u32) {
        let had = unsafe { (*core::ptr::addr_of_mut!(OFFERS)).iter_mut().filter(|o| o.4 != 0 && o.3 == program)
            .map(|o| *o = (0, 0, 0, 0, 0)).count() };
        if had == 0 || !enabled() { return; }
        if let Err((why, detail)) = call(organza::wire::OP_FORGET, program as u64) { pause(why, detail); }
    }

    /// Kernel piece 3 (PR 1532): Display's writable view of the scene page,
    /// looked up once.
    fn scene_page() -> Option<&'static mut [u8]> {
        use sex_pdx::memory_region as mr;
        unsafe {
            if SCENE == 0 {
                SCENE = match sex_pdx::memory_region_view(SCENE_SLOT, 0, SCENE_BYTES, mr::QUERY_VIEW | mr::READ | mr::WRITE) {
                    Ok(v) if v.region_id == SCENE_REGION_ID && v.length >= SCENE_BYTES && v.virtual_address > 1 => v.virtual_address,
                    _ => 1,
                };
                sex_pdx::serial_record!("[display.organza] scene={}", (SCENE > 1) as u8);
            }
            (SCENE > 1).then(|| core::slice::from_raw_parts_mut(SCENE as *mut u8, SCENE_BYTES as usize))
        }
    }

    /// Messages that arrived while Display waited for PD53: the main loop takes them first.
    static mut STASH: [Option<sex_pdx::PdxMessage>; 64] = [None; 64];

    pub fn stashed() -> Option<sex_pdx::PdxMessage> {
        unsafe { (*core::ptr::addr_of_mut!(STASH)).iter_mut().find_map(|m| m.take()) }
    }

    /// One call to PD53 and its answer, within ANSWER_MS. Other messages are
    /// set aside for the main loop (a full stash keeps the rest in the inbox
    /// by giving up on the answer).
    fn call(op: u64, arg0: u64) -> Result<u64, (&'static str, u64)> {
        const ANSWER_MS: u64 = 250;
        let (status, _) = sex_pdx::pdx_call(GPU_ROUTE_SLOT, op, arg0, 0, 0);
        if status != 0 { return Err(("send", status)); }
        let started = sex_pdx::get_ticks();
        let deadline = started.saturating_add(ANSWER_MS);
        loop {
            if let Some(m) = sex_pdx::pdx_try_listen_raw(0) {
                if m.type_id == 1 && m.caller_pd == sex_pdx::nvidia_gpu::GPU_PD {
                    // A late answer to an earlier frame: not this call's.
                    if op == organza::wire::OP_FRAME && m.arg0 < arg0 { continue; }
                    return Ok(m.arg0);
                }
                let stash = unsafe { &mut *core::ptr::addr_of_mut!(STASH) };
                let Some(free) = stash.iter_mut().find(|s| s.is_none()) else { return Err(("stash_full", 0)) };
                *free = Some(m);
            }
            let now = sex_pdx::get_ticks();
            if now > deadline { return Err(("no_answer", now - started)); }
        }
    }
}
