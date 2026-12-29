// SPDX-License-Identifier: GPL-3.0-only
//! Organza inside the GPU service: the desktop compositor for Display.
//!
//! Display is a service, not a program row, so it cannot be an NVK v3 client
//! itself. PD53 keeps a lane for Organza that no program gets and drives it through the
//! lane's own session ([`Service::open_internal`]): ring and status pages stay
//! in PD53, memory comes from device addresses PD53 already reaches (its DMA
//! pool now; Display's frame spans and offered app pages once the kernel
//! pairs them), VRAM from the lane's pool.
//!
//! This first stage proves the internal session on the hardware with a
//! self-test at start: a fill and two blended layers composed in VRAM, copied
//! to system memory, every pixel compared with Organza's CPU reference.
//! `OP_FRAME` from Display answers BUSY until the frame pairing lands.
//!
//! Receipt lines: `[organza.pd53] ...`.

use super::{nvk_v3_fixture::{InternalCtx, Service}, vtd_guard::GuardClock, Bar0};

use organza::{cpu, push::Push, scene::{encode, Item, Layer, Scaled}, twod::{Format, Op, Rect, Surface, TwoD}, wire};
use sex_gpu_nv::{rm::Session, Dma};
use sex_pdx::{nvidia_gpu::{ring_v3 as ring, v3}, serial_record as log, PdxMessage};

const LABEL: &str = "[organza.pd53]";
const PAGE: u64 = 4096;
const SYS_VA: u64 = 0x1_2000_0000;
const VRAM_VA: u64 = 0x1_4000_0000;
const PUSH_BYTES: usize = 64 * 1024;
const TW: u32 = 256;
const TH: u32 = 128;
const SURF_BYTES: usize = (TW * TH * 4) as usize;
/// DMA bytes Organza takes from the pool: pushbuffer, a source, a readback.
pub(super) const DMA_BYTES: usize = PUSH_BYTES + 2 * SURF_BYTES;
const WAIT_MS: u64 = 200;
/// Where Display's two frame spans sit in the lane's address space.
const FRAME_VA: u64 = 0x1_8000_0000;
/// The read check: one linear block from the start of span 0, as a
/// 2048 x 16 surface (128 KiB, the readback's size).
const CHECK_W: u32 = 2048;
const CHECK_H: u32 = (SURF_BYTES as u32) / (CHECK_W * 4);

/// Where app pages are bound: one LOAN_VA_STEP window per loan slot.
const LOAN_VA: u64 = 0x2_0000_0000;
const LOAN_VA_STEP: u64 = 64 << 20;
const LOANS: usize = 24;
/// Steps of one app page loan (SELF_STEP each): pages up to 48 MiB.
const LOAN_STEPS: usize = 3;

/// Where programs' own GPU images (Vulkan swapchain images) are mapped through the
/// service's share call: one IMAGE_VA_STEP window per slot, clear of the loans above.
const IMAGE_VA: u64 = 0x3_0000_0000;
const IMAGE_VA_STEP: u64 = 64 << 20;
const IMAGES: usize = 8;

/// A program's image shared into the lane (`SourceKind::ClientImage`).
#[derive(Clone, Copy)]
struct Image {
    program: u32,
    object: u64,
    offset: u64,
    bytes: u64,
    /// The service's share id (`LiveNvkV3::is_shared`).
    id: u64,
    /// Frame count when last drawn, for making room.
    used: u64,
}

/// An app page Display offered, lent to the device and bound at `va`.
#[derive(Clone, Copy)]
struct Loan {
    program: u32,
    offer_va: u64,
    bytes: u64,
    /// Device address and pin object of each SELF_STEP part.
    parts: [(u64, u64); LOAN_STEPS],
    used: u64,
}

/// The scene page as PD53 copies it: decoded from this copy only.
static mut SCENE_COPY: [u8; wire::PAGE_BYTES] = [0; wire::PAGE_BYTES];

/// Display's frame spans as the GPU sees them (kernel PR 1532: GPU_SLOT).
#[derive(Clone, Copy)]
pub(super) struct Frames {
    pub bytes: u64, pub device: u64, pub cpu: u64,
    /// Pinned objects and byte lengths of the binds at FRAME_VA, in order.
    pins: [(u64, u64); 16], n: usize,
}

pub(super) struct Organza {
    /// The internal lane's service: owned by LiveNvkV3 for the whole serve
    /// loop (its lanes never move once opened); app calls never reach this lane,
    /// and the loop runs Organza and the lanes one at a time.
    lane: *mut Service<'static>,
    draw: InternalCtx,
    bind: InternalCtx,
    dma: Dma<'static>,
    e: TwoD,
    frames: Option<Frames>,
    scene: u64,
    loans: [Option<Loan>; LOANS],
    images: [Option<Image>; IMAGES],
    frame_count: u64,
    frame_cycles: u64,
    /// The lane was rebuilt under Organza (Xid 13 recovery): its contexts are gone.
    dead: bool,
}

/// TSC cycles (frame cost in [organza.pd53] frame lines).
fn tsc() -> u64 { unsafe { core::arch::x86_64::_rdtsc() } }

fn exec(va: u64, bytes: usize) -> ring::Record {
    ring::Record { op: ring::OP_EXEC, flags: 0, w: [va, bytes as u64, 0, 0, 0, 0, 0] }
}

fn bind(va: u64, object: u64, bytes: u64) -> ring::Record {
    ring::Record { op: ring::OP_BIND, flags: 0, w: [va, object, 0, bytes, 0, 0, 0] }
}

fn src_px(x: i32, y: i32) -> u32 {
    let a = ((x + 2 * y) & 0xff) as u32;
    a << 24 | cpu::mul255(0xff, a) << 16 | cpu::mul255(0x80, a) << 8 | cpu::mul255(0x20, a)
}

macro_rules! lane { ($s:expr) => { unsafe { &mut *$s.lane } } }

impl Organza {
    /// Opens the internal session on `lane`, binds the DMA block, runs the
    /// self-test. None (logged) when any step is refused: the app lanes are
    /// unaffected either way.
    pub(super) fn start(rt: &mut super::program_channel::LiveNvkV3<'static>, session: &mut Session<'_, '_>, bar0: &mut Bar0) -> Option<Self> {
        let Some(dma) = rt.take_dma(DMA_BYTES) else { log!("{} stopped step=dma want={}", LABEL, DMA_BYTES); return None };
        let Some(lane) = rt.desktop().map(|lane| lane as *mut Service<'static>) else {
            log!("{} stopped step=lane", LABEL);
            return None;
        };
        let clock = &mut rt.clock;
        if dma.len() < DMA_BYTES || dma.bus % PAGE != 0 {
            log!("{} stopped step=dma bytes={} bus={:#x}", LABEL, dma.len(), dma.bus);
            return None;
        }
        let Some((draw, bind_ctx)) = unsafe { &mut *lane }.open_internal(v3::ENGINE_2D | v3::ENGINE_COPY) else {
            log!("{} stopped step=open", LABEL);
            return None;
        };
        let pages = DMA_BYTES as u64 / PAGE;
        let Some(sys) = unsafe { &mut *lane }.pin_device(dma.bus, pages) else {
            log!("{} stopped step=pin_device", LABEL);
            return None;
        };
        let Some(vram) = unsafe { &mut *lane }.vram_internal(bar0, (SURF_BYTES as u64).div_ceil(PAGE)) else {
            log!("{} stopped step=vram", LABEL);
            return None;
        };
        let records = [bind(SYS_VA, sys, pages * PAGE), bind(VRAM_VA, vram, (SURF_BYTES as u64 + 0xffff) & !0xffff)];
        let ok = unsafe { &mut *lane }.submit_internal(session, bar0, clock, bind_ctx, &records)
            .is_some_and(|p| unsafe { &mut *lane }.wait_internal(session, bar0, clock, bind_ctx, p, WAIT_MS));
        if !ok {
            log!("{} stopped step=bind", LABEL);
            return None;
        }
        let mut o = Organza { lane, draw, bind: bind_ctx, dma, e: TwoD::new(), frames: None, scene: 0,
            loans: [None; LOANS], images: [None; IMAGES], frame_count: 0, frame_cycles: 0, dead: false };
        o.selftest(session, bar0, clock);
        o.frames = o.attach_frames(session, bar0, clock);
        if o.frames.is_some() { o.read_check(session, bar0, clock); }
        // Display's calls are answered from here on (it asks again if it came too early).
        log!("{} serving=1 frames={} tick={}", LABEL, o.frames.is_some() as u8, sex_pdx::get_ticks());
        Some(o)
    }

    fn words(&mut self, off: usize, bytes: usize) -> &mut [u32] {
        let b = &mut self.dma.cpu[off..off + bytes];
        // SAFETY: DMA memory is page aligned; u32 view of whole words.
        unsafe { core::slice::from_raw_parts_mut(b.as_mut_ptr() as *mut u32, bytes / 4) }
    }

    /// Encodes with `fill`, runs it on the draw context, waits.
    fn run(&mut self, session: &mut Session<'_, '_>, bar0: &mut Bar0, clock: &mut GuardClock,
        fill: impl FnOnce(&mut TwoD, &mut Push)) -> Result<(), &'static str> {
        let mut e = self.e;
        let bytes = {
            let words = self.words(0, PUSH_BYTES);
            let mut p = Push::new(words);
            e.init(&mut p);
            fill(&mut e, &mut p);
            e.barrier(&mut p);
            if p.overflowed() { return Err("push_overflow"); }
            p.bytes()
        };
        self.e = e;
        core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
        let point = lane!(self).submit_internal(session, bar0, clock, self.draw, &[exec(SYS_VA, bytes)]).ok_or("submit")?;
        if !lane!(self).wait_internal(session, bar0, clock, self.draw, point, WAIT_MS) { return Err("wait"); }
        Ok(())
    }

    fn selftest(&mut self, session: &mut Session<'_, '_>, bar0: &mut Bar0, clock: &mut GuardClock) {
        let src = Surface::packed(SYS_VA + PUSH_BYTES as u64, TW, TH, Format::Argb8888);
        let out = Surface::packed(SYS_VA + (PUSH_BYTES + SURF_BYTES) as u64, TW, TH, Format::Argb8888);
        let tgt = Surface::packed(VRAM_VA, TW, TH, Format::Argb8888);
        {
            let s = self.words(PUSH_BYTES, SURF_BYTES);
            for y in 0..TH as i32 { for x in 0..TW as i32 { s[(y * TW as i32 + x) as usize] = src_px(x, y); } }
            self.words(PUSH_BYTES + SURF_BYTES, SURF_BYTES).fill(0xdead_beef);
        }
        let full = Rect::new(0, 0, TW as i32, TH as i32);
        let items = [
            Item::Fill { rect: full, color: 0xff20_3040 },
            Item::Layer(Layer { src, from: Rect::new(0, 0, 200, 100), x: 10, y: 10, op: Op::Over, alpha: 255 }),
            Item::Layer(Layer { src, from: Rect::new(0, 0, 200, 100), x: 100, y: 40, op: Op::Over, alpha: 128 }),
        ];
        let started = sex_pdx::get_ticks();
        const ROUNDS: u64 = 100;
        let mut result = Ok(());
        for _ in 0..ROUNDS {
            result = self.run(session, bar0, clock, |e, p| {
                encode(e, p, &tgt, full, &items);
                e.barrier(p);
                e.dst(p, &out);
                e.src(p, &tgt);
                e.blit(p, full, 0, 0, Op::Copy, 255);
            });
            if result.is_err() { break; }
        }
        let ms = sex_pdx::get_ticks().saturating_sub(started);
        if let Err(why) = result {
            log!("{} selftest ok=0 step={}", LABEL, why);
            return;
        }
        let (mut exact, mut worst, mut bad) = (0u32, 0u32, None);
        let got = self.words(PUSH_BYTES + SURF_BYTES, SURF_BYTES);
        for y in 0..TH as i32 {
            for x in 0..TW as i32 {
                let want = cpu::compose_pixel(&items, &full, x, y, 0, |_, sx, sy| src_px(sx, sy));
                let g = got[(y * TW as i32 + x) as usize];
                let d = cpu::channel_diff(g, want);
                if d == 0 { exact += 1; }
                if d > worst { worst = d; }
                if d > 2 && bad.is_none() { bad = Some((x, y, g, want)); }
            }
        }
        match bad {
            None => log!("{} selftest ok=1 pixels={} exact={} worst={} rounds={} ms={} lane=internal",
                LABEL, TW * TH, exact, worst, ROUNDS, ms),
            Some((x, y, g, w)) => log!("{} selftest ok=0 pixels={} exact={} worst={} first_bad=({},{}) gpu={:#010x} ref={:#010x}",
                LABEL, TW * TH, exact, worst, x, y, g, w),
        }
    }

    /// Lends Display's frame spans (GPU_SLOT) to the device and binds them
    /// at FRAME_VA. None (logged) where BOOT gave no such view: a boot without
    /// Display frames, or a kernel without PR 1532. Display then keeps its CPU path.
    fn attach_frames(&mut self, session: &mut Session<'_, '_>, bar0: &mut Bar0, clock: &mut GuardClock) -> Option<Frames> {
        use sex_pdx::{display_frames as df, dma_lend, memory_region as mr};
        let info = match sex_pdx::memory_region_info(df::GPU_SLOT) {
            Ok(info) => info,
            Err(status) => { log!("{} frames absent=1 status={:#x}", LABEL, status); return None; }
        };
        if info.region_id != df::REGION_ID || info.length == 0 || info.length % PAGE != 0 {
            log!("{} frames stopped step=info region={} bytes={}", LABEL, info.region_id, info.length);
            return None;
        }
        let Ok(view) = sex_pdx::memory_region_view(df::GPU_SLOT, 0, info.length, mr::QUERY_VIEW | mr::READ) else {
            log!("{} frames stopped step=view", LABEL);
            return None;
        };
        // A standing loan in the small slot window makes every VT-d drain answer
        // VTD_ACTIVE_LOANS, which stops all NVK waits (x17 v512): the frames go
        // through PD53's large window (DEVICE_LARGE), like lend_self loans.
        let loan = match dma_lend::lend(df::GPU_SLOT, 0, info.length, dma_lend::DEVICE_READ | dma_lend::DEVICE_WRITE | dma_lend::DEVICE_LARGE) {
            Ok(loan) => loan,
            Err(status) => { log!("{} frames stopped step=lend large=1 status={:#x} bytes={}", LABEL, status, info.length); return None; }
        };
        // Any failure from here gives the loan back: an unbound loan must not stay out.
        let give_back = |why: &str, n: usize| {
            log!("{} frames stopped step={} pins={}", LABEL, why, n);
            let _ = dma_lend::give_back(loan.device_address);
        };
        // Pins hold at most MAX_PIN_PAGES each; consecutive binds make one range.
        let pages = info.length / PAGE;
        let mut records = [bind(0, 0, 0); 16];
        let (mut n, mut done) = (0usize, 0u64);
        while done < pages {
            let step = (pages - done).min(lane!(self).max_pin_pages());
            let Some(object) = lane!(self).pin_device(loan.device_address + done * PAGE, step).filter(|_| n < records.len()) else {
                for r in &records[..n] { lane!(self).unpin_device(r.w[1]); }
                give_back("pin", n);
                return None;
            };
            records[n] = bind(FRAME_VA + done * PAGE, object, step * PAGE);
            n += 1;
            done += step;
        }
        let ok = lane!(self).submit_internal(session, bar0, clock, self.bind, &records[..n])
            .is_some_and(|p| lane!(self).wait_internal(session, bar0, clock, self.bind, p, WAIT_MS));
        if !ok {
            // A bind that may have half happened keeps its pins; the loan goes back
            // only once nothing is bound (unpin refuses a bound object).
            if records[..n].iter().all(|r| lane!(self).unpin_device(r.w[1])) { give_back("bind", n); }
            else { log!("{} frames stopped step=bind pins={} kept=1", LABEL, n); }
            return None;
        }
        log!("{} frames lent=1 bytes={} pages={} pins={} device={:#x} peer={}", LABEL, info.length, pages, n,
            loan.device_address, info.peer_pd.unwrap_or(0));
        let mut pins = [(0u64, 0u64); 16];
        for (k, r) in records[..n].iter().enumerate() { pins[k] = (r.w[1], r.w[3]); }
        Some(Frames { bytes: info.length, device: loan.device_address, cpu: view.virtual_address, pins, n })
    }

    /// The GPU reads the first 128 KiB of span 0 back into the DMA readback
    /// and it is compared with PD53's CPU view of the same bytes. Display may
    /// be drawing meanwhile, so a few differing words are expected; most must match.
    fn read_check(&mut self, session: &mut Session<'_, '_>, bar0: &mut Bar0, clock: &mut GuardClock) {
        let Some(f) = self.frames else { return };
        if f.bytes < SURF_BYTES as u64 { return; }
        let src = Surface::packed(FRAME_VA, CHECK_W, CHECK_H, Format::Argb8888);
        let out = Surface::packed(SYS_VA + (PUSH_BYTES + SURF_BYTES) as u64, CHECK_W, CHECK_H, Format::Argb8888);
        self.words(PUSH_BYTES + SURF_BYTES, SURF_BYTES).fill(0xdead_beef);
        let started = sex_pdx::get_ticks();
        let ran = self.run(session, bar0, clock, |e, p| {
            e.dst(p, &out);
            e.src(p, &src);
            e.blit(p, Rect::new(0, 0, CHECK_W as i32, CHECK_H as i32), 0, 0, Op::Copy, 255);
        });
        let ms = sex_pdx::get_ticks().saturating_sub(started);
        if let Err(why) = ran {
            log!("{} frames read ok=0 step={}", LABEL, why);
            return;
        }
        let cpu = f.cpu as *const u32;
        let (mut same, mut nonzero) = (0u32, 0u32);
        let got = self.words(PUSH_BYTES + SURF_BYTES, SURF_BYTES);
        for (i, g) in got.iter().enumerate() {
            // SAFETY: the view covers f.bytes >= SURF_BYTES.
            let c = unsafe { core::ptr::read_volatile(cpu.add(i)) };
            if *g == c { same += 1; }
            if c != 0 { nonzero += 1; }
        }
        let words = (SURF_BYTES / 4) as u32;
        log!("{} frames read ok={} words={} same={} nonzero={} ms={}", LABEL, (same * 100 >= words * 99) as u8,
            words, same, nonzero, ms);
    }

    /// Takes Organza's messages from the service loop; true = answered.
    /// The serve loop's entry: checks the lane is still the one Organza opened on.
    pub(super) fn handle_rt(&mut self, rt: &mut super::program_channel::LiveNvkV3<'static>, session: &mut Session<'_, '_>, bar0: &mut Bar0, m: &PdxMessage) -> bool {
        if m.type_id != wire::OP_FRAME && m.type_id != wire::OP_FORGET { return false; }
        rt.disarm_awake();
        self.check_lane(rt);
        if self.dead {
            let _ = sex_pdx::pdx_reply(m.caller_pd, if m.type_id == wire::OP_FRAME { wire::GPU_LOST } else { 0 });
            return true;
        }
        if m.caller_pd == sex_pdx::display_ready::DISPLAY_PD_ID {
            match m.type_id {
                wire::OP_FRAME => self.share_images(rt, session, bar0),
                _ => self.end_images(rt, session, bar0, Some(m.arg0 as u32)),
            }
        }
        self.handle(session, bar0, &mut rt.clock, m)
    }

    /// Before a frame: every program image the scene page names is shared into the
    /// lane (or already is). Shares the owner took back are dropped; an image that
    /// cannot be shared is left out, and the frame then answers UNKNOWN_SOURCE.
    fn share_images(&mut self, rt: &mut super::program_channel::LiveNvkV3<'static>, session: &mut Session<'_, '_>, bar0: &mut Bar0) {
        for slot in self.images.iter_mut() {
            if slot.is_some_and(|i| !rt.is_shared(i.id)) { *slot = None; }
        }
        let Some(view) = self.scene_view() else { return };
        // SAFETY: the view is SCENE_BYTES long; Display does not write it while it waits for OP_FRAME.
        let page = unsafe { core::slice::from_raw_parts(view, wire::PAGE_BYTES) };
        let Some((w, h)) = wire::Page::frame_size(page) else { return };
        let mut sources = [None; wire::MAX_SOURCES];
        let mut items = [None; wire::MAX_ITEMS];
        if wire::Page::decode(page, w, h, &mut sources, &mut items).is_none() { return; }
        for s in sources.iter().flatten().filter(|s| s.kind == wire::SourceKind::ClientImage) {
            let (object, offset) = (s.va, s.offset as u64);
            if offset % PAGE != 0 || s.pitch % 64 != 0 { continue; }
            let bytes = (s.pitch as u64 * s.height as u64).div_ceil(PAGE) * PAGE;
            if bytes > IMAGE_VA_STEP { continue; }
            if let Some(i) = self.images.iter_mut().flatten()
                .find(|i| i.program == s.program && i.object == object && i.offset == offset && i.bytes >= bytes) {
                i.used = self.frame_count;
                continue;
            }
            // A free slot, or the one drawn longest ago.
            let k = match self.images.iter().position(Option::is_none) {
                Some(k) => k,
                None => {
                    let k = (0..IMAGES).min_by_key(|&k| self.images[k].map_or(0, |i| i.used)).unwrap_or(0);
                    if let Some(old) = self.images[k].take() { rt.end_share(session, bar0, old.id); }
                    k
                }
            };
            match rt.share(bar0, s.program, object, offset, bytes, IMAGE_VA + k as u64 * IMAGE_VA_STEP, 0) {
                Ok(id) => {
                    self.images[k] = Some(Image { program: s.program, object, offset, bytes, id, used: self.frame_count });
                    log!("{} image shared program={} object={:#x} offset={:#x} bytes={} slot={}", LABEL, s.program, object, offset, bytes, k);
                }
                Err(why) => log!("{} image refused program={} object={:#x} reason={}", LABEL, s.program, object, why),
            }
        }
    }

    /// Ends the shares of `program` (its window is gone), or all of them.
    fn end_images(&mut self, rt: &mut super::program_channel::LiveNvkV3<'static>, session: &mut Session<'_, '_>, bar0: &mut Bar0,
        program: Option<u32>) {
        for slot in self.images.iter_mut() {
            if let Some(i) = slot.filter(|i| program.is_none_or(|p| p == i.program)) {
                rt.end_share(session, bar0, i.id);
                *slot = None;
            }
        }
    }

    /// The lane address of a shared program image, if it is (still) shared.
    fn image_va(&self, s: &wire::Source) -> Option<u64> {
        self.images.iter().position(|i| i.is_some_and(|i| i.program == s.program && i.object == s.va && i.offset == s.offset as u64))
            .map(|k| IMAGE_VA + k as u64 * IMAGE_VA_STEP)
    }

    /// The lane stopped under Organza: its address space went with its channel, so the
    /// loans go straight back, unless the channel could not be proven gone.
    fn check_lane(&mut self, rt: &mut super::program_channel::LiveNvkV3<'static>) {
        if self.dead || rt.desktop().is_some() { return; }
        self.dead = true;
        if !rt.desktop_freed() {
            log!("{} stopped step=lane_lost returned=0", LABEL);
            return;
        }
        let mut returned = 0;
        for k in 0..LOANS {
            if let Some(loan) = self.loans[k].take() {
                for &(device, _) in loan.parts.iter().filter(|p| p.0 != 0) { let _ = sex_pdx::dma_lend::give_back(device); returned += 1; }
            }
        }
        if let Some(f) = self.frames.take() { let _ = sex_pdx::dma_lend::give_back(f.device); returned += 1; }
        log!("{} stopped step=lane_stopped returned={}", LABEL, returned);
    }

    /// Before the GPU is given back (see [`Self::close`]), checking the lane first.
    pub(super) fn close_rt(&mut self, rt: &mut super::program_channel::LiveNvkV3<'static>, session: &mut Session<'_, '_>, bar0: &mut Bar0) {
        self.check_lane(rt);
        if !self.dead {
            self.end_images(rt, session, bar0, None);
            self.close(session, bar0, &mut rt.clock);
        }
    }

    pub(super) fn handle(&mut self, session: &mut Session<'_, '_>, bar0: &mut Bar0, clock: &mut GuardClock, m: &PdxMessage) -> bool {
        match m.type_id {
            wire::OP_FRAME => {
                let answer = if m.caller_pd != sex_pdx::display_ready::DISPLAY_PD_ID { wire::BAD_PAGE }
                    else { self.frame(session, bar0, clock, m.arg0) };
                let _ = sex_pdx::pdx_reply(m.caller_pd, answer);
                true
            }
            wire::OP_FORGET => {
                if m.caller_pd == sex_pdx::display_ready::DISPLAY_PD_ID { self.forget(session, bar0, clock, m.arg0 as u32); }
                let _ = sex_pdx::pdx_reply(m.caller_pd, 0);
                true
            }
            _ => false,
        }
    }

    /// PD53's read view of the scene page (kernel PR 1532: SCENE_SLOT), once.
    fn scene_view(&mut self) -> Option<*const u8> {
        use sex_pdx::{display_frames as df, memory_region as mr};
        if self.scene == 0 {
            self.scene = match sex_pdx::memory_region_view(df::SCENE_SLOT, 0, df::SCENE_BYTES, mr::QUERY_VIEW | mr::READ) {
                Ok(v) if v.region_id == df::SCENE_REGION_ID && v.length >= df::SCENE_BYTES && v.virtual_address > 1 => v.virtual_address,
                _ => 1,
            };
            log!("{} scene view={}", LABEL, (self.scene > 1) as u8);
        }
        (self.scene > 1).then_some(self.scene as *const u8)
    }

    /// One OP_FRAME: copy and check the scene page, lend new app pages,
    /// copy every item into the named frame span, wait for the GPU.
    fn frame(&mut self, session: &mut Session<'_, '_>, bar0: &mut Bar0, clock: &mut GuardClock, sequence: u64) -> u64 {
        let started = tsc();
        let Some(view) = self.scene_view() else { return wire::GPU_LOST };
        // SAFETY: PD53's own static, only touched here; the view is SCENE_BYTES long.
        let page = unsafe {
            let copy = &mut *core::ptr::addr_of_mut!(SCENE_COPY);
            for (i, b) in copy.iter_mut().enumerate() { *b = core::ptr::read_volatile(view.add(i)); }
            &*copy
        };
        let Some((w, h)) = wire::Page::frame_size(page) else { return wire::BAD_PAGE };
        let Some(layout) = sex_pdx::display_frames::Layout::new(w as u64, h as u64, w as u64 * 4) else { return wire::BAD_PAGE };
        if (w * 4) % 64 != 0 { return wire::BAD_PAGE; }
        let mut sources = [None; wire::MAX_SOURCES];
        let mut items = [None; wire::MAX_ITEMS];
        let Some(header) = wire::Page::decode(page, w, h, &mut sources, &mut items) else { return wire::BAD_PAGE };
        if header.sequence != sequence { return wire::BAD_PAGE; }
        self.frame_count += 1;
        // Each source's bound address in the lane.
        let mut at = [0u64; wire::MAX_SOURCES];
        for (i, s) in sources.iter().enumerate() {
            let Some(s) = s else { continue };
            if s.kind == wire::SourceKind::ClientImage {
                match self.image_va(s) { Some(va) => { at[i] = va; continue } None => return wire::UNKNOWN_SOURCE }
            }
            if s.kind != wire::SourceKind::AppPage || s.pitch % 64 != 0 { return wire::UNKNOWN_SOURCE; }
            let bytes = (s.pitch as u64 * s.height as u64).div_ceil(PAGE) * PAGE;
            match self.loan(session, bar0, clock, s.program, s.va, bytes) {
                Some(va) => at[i] = va,
                None => return wire::UNKNOWN_SOURCE,
            }
        }
        // Without Display's frames (no large-window lend yet) the loans above
        // are still proven; GPU_LOST turns Display's link off for this boot.
        let Some(frames) = self.frames else {
            log!("{} frame stopped step=frames sequence={} sources={}", LABEL, sequence, header.sources);
            return wire::GPU_LOST;
        };
        if layout.total_bytes() > frames.bytes { return wire::BAD_PAGE; }
        let target = Surface { va: FRAME_VA + header.target as u64 * layout.span_bytes(), pitch: w * 4, width: w, height: h,
            format: Format::Xrgb8888 };
        let mut list = [Item::Fill { rect: Rect::new(0, 0, 0, 0), color: 0 }; wire::MAX_ITEMS];
        let mut n = 0;
        for it in items.iter().flatten() {
            list[n] = if it.source == 0 {
                Item::Fill { rect: it.dst, color: it.color }
            } else {
                let Some(s) = sources[it.source as usize - 1] else { return wire::UNKNOWN_SOURCE };
                let src = Surface { va: at[it.source as usize - 1], pitch: s.pitch, width: s.width as u32, height: s.height as u32,
                    format: Format::Xrgb8888 };
                if it.sw != 0 {
                    Item::Scaled(Scaled { src, shown_w: it.sw as u32, shown_h: it.sh as u32, dst: it.dst,
                        ox: it.sx, oy: it.sy, op: it.op, alpha: it.alpha })
                } else {
                    Item::Layer(Layer { src, from: Rect::new(it.sx, it.sy, it.dst.w, it.dst.h), x: it.dst.x, y: it.dst.y,
                        op: it.op, alpha: it.alpha })
                }
            };
            n += 1;
        }
        let clip = header.clip;
        if let Err(why) = self.run(session, bar0, clock, |e, p| encode(e, p, &target, clip, &list[..n])) {
            log!("{} frame ok=0 sequence={} step={}", LABEL, sequence, why);
            return wire::GPU_LOST;
        }
        self.frame_cycles += tsc().saturating_sub(started);
        if self.frame_count % 600 == 1 {
            log!("{} frame ok=1 frames={} items={} sources={} avg_kcyc={} loans={}", LABEL, self.frame_count, n,
                header.sources, self.frame_cycles / self.frame_count / 1000, self.loans.iter().flatten().count());
            log!("{} frame images={}", LABEL, self.images.iter().flatten().count());
        }
        sequence
    }

    /// The lane address of `program`'s offered page at `offer_va`: an
    /// existing loan, or a new one taken in SELF_STEP parts and bound.
    fn loan(&mut self, session: &mut Session<'_, '_>, bar0: &mut Bar0, clock: &mut GuardClock,
        program: u32, offer_va: u64, bytes: u64) -> Option<u64> {
        use sex_pdx::dma_lend;
        let now = self.frame_count;
        if let Some(k) = self.loans.iter().position(|l| l.is_some_and(|l| l.program == program && l.offer_va == offer_va && l.bytes >= bytes)) {
            if let Some(l) = self.loans[k].as_mut() { l.used = now; }
            return Some(LOAN_VA + k as u64 * LOAN_VA_STEP);
        }
        if bytes == 0 || bytes > LOAN_STEPS as u64 * dma_lend::SELF_STEP || bytes > LOAN_VA_STEP { return None; }
        // A free slot, else the least recently used one not in this frame.
        let k = match self.loans.iter().position(|l| l.is_none()) {
            Some(k) => k,
            None => {
                let k = (0..LOANS).filter(|&k| self.loans[k].is_some_and(|l| l.used != now))
                    .min_by_key(|&k| self.loans[k].map_or(0, |l| l.used))?;
                self.drop_loan(session, bar0, clock, k);
                k
            }
        };
        let va = LOAN_VA + k as u64 * LOAN_VA_STEP;
        let mut loan = Loan { program, offer_va, bytes, parts: [(0, 0); LOAN_STEPS], used: now };
        let mut records = [bind(0, 0, 0); LOAN_STEPS];
        let (mut done, mut n) = (0u64, 0usize);
        while done < bytes {
            let step = (bytes - done).min(dma_lend::SELF_STEP).min(lane!(self).max_pin_pages() * PAGE);
            let lent = match dma_lend::lend_self(program, offer_va + done, step, dma_lend::DEVICE_READ) {
                Ok(l) => l,
                Err(status) => {
                    log!("{} loan refused program={} va={:#x} at={} bytes={} status={:#x}", LABEL, program, offer_va, done, step, status);
                    self.undo(&loan, n);
                    return None;
                }
            };
            let Some(object) = lane!(self).pin_device(lent.device_address, step / PAGE).filter(|_| n < LOAN_STEPS) else {
                let _ = dma_lend::give_back(lent.device_address);
                log!("{} loan stopped step=pin program={} bytes={}", LABEL, program, step);
                self.undo(&loan, n);
                return None;
            };
            loan.parts[n] = (lent.device_address, object);
            records[n] = bind(va + done, object, step);
            n += 1;
            done += step;
        }
        let ok = lane!(self).submit_internal(session, bar0, clock, self.bind, &records[..n])
            .is_some_and(|p| lane!(self).wait_internal(session, bar0, clock, self.bind, p, WAIT_MS));
        if !ok {
            log!("{} loan stopped step=bind program={}", LABEL, program);
            self.undo(&loan, n);
            return None;
        }
        log!("{} loan program={} va={:#x} bytes={} parts={} slot={}", LABEL, program, offer_va, bytes, n, k);
        self.loans[k] = Some(loan);
        Some(va)
    }

    /// Unpins and gives back the first `n` parts of a loan that was never bound.
    fn undo(&mut self, loan: &Loan, n: usize) {
        for &(device, object) in &loan.parts[..n] {
            lane!(self).unpin_device(object);
            let _ = sex_pdx::dma_lend::give_back(device);
        }
    }

    /// Unbinds slot `k`, then unpins and gives back its parts.
    fn drop_loan(&mut self, session: &mut Session<'_, '_>, bar0: &mut Bar0, clock: &mut GuardClock, k: usize) {
        let Some(loan) = self.loans[k].take() else { return };
        let va = LOAN_VA + k as u64 * LOAN_VA_STEP;
        let mut records = [bind(0, 0, 0); LOAN_STEPS];
        let (mut done, mut n) = (0u64, 0usize);
        while n < LOAN_STEPS && loan.parts[n].1 != 0 {
            let step = (loan.bytes - done).min(sex_pdx::dma_lend::SELF_STEP).min(lane!(self).max_pin_pages() * PAGE);
            records[n] = ring::Record { op: ring::OP_UNBIND, flags: 0, w: [va + done, 0, 0, step, 0, 0, 0] };
            done += step;
            n += 1;
        }
        let ok = lane!(self).submit_internal(session, bar0, clock, self.bind, &records[..n])
            .is_some_and(|p| lane!(self).wait_internal(session, bar0, clock, self.bind, p, WAIT_MS));
        if !ok {
            // Still bound: keep the pages lent rather than let the GPU read freed memory.
            log!("{} loan stuck program={} slot={}", LABEL, loan.program, k);
            return;
        }
        self.undo(&loan, n);
    }

    /// Display: `program`'s window is gone. Its loans end before Display acks the exit.
    fn forget(&mut self, session: &mut Session<'_, '_>, bar0: &mut Bar0, clock: &mut GuardClock, program: u32) {
        for k in 0..LOANS {
            if self.loans[k].is_some_and(|l| l.program == program) { self.drop_loan(session, bar0, clock, k); }
        }
    }

    /// Before the GPU is given back: every program loan and the frame loan end
    /// (unbind, unpin, OP_RETURN), so no loan outlives the lane.
    pub(super) fn close(&mut self, session: &mut Session<'_, '_>, bar0: &mut Bar0, clock: &mut GuardClock) {
        for k in 0..LOANS { self.drop_loan(session, bar0, clock, k); }
        let Some(f) = self.frames.take() else { return };
        let mut records = [bind(0, 0, 0); 16];
        let mut va = FRAME_VA;
        for k in 0..f.n {
            records[k] = ring::Record { op: ring::OP_UNBIND, flags: 0, w: [va, 0, 0, f.pins[k].1, 0, 0, 0] };
            va += f.pins[k].1;
        }
        let ok = lane!(self).submit_internal(session, bar0, clock, self.bind, &records[..f.n])
            .is_some_and(|p| lane!(self).wait_internal(session, bar0, clock, self.bind, p, WAIT_MS));
        if !ok { log!("{} frames stuck=1 (unbind)", LABEL); return; }
        for k in 0..f.n { lane!(self).unpin_device(f.pins[k].0); }
        let back = sex_pdx::dma_lend::give_back(f.device);
        log!("{} frames returned={} bytes={}", LABEL, back.is_ok() as u8, f.bytes);
    }

    #[allow(dead_code)]
    pub(super) fn bind_ctx(&self) -> InternalCtx { self.bind }
}
