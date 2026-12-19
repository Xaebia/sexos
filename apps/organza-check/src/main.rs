// SPDX-License-Identifier: GPL-3.0-only
//! `run organza_check`: the desktop composed by the RTX 3070's 2D engine.
//!
//! An NVK v3 client like `nvkpin` (no Vulkan, no Mesa): it opens a GPU
//! session, makes a 2D+copy context and a bind context, allocates a 1080p
//! frame, a wallpaper and two window textures in VRAM, pins one block of its
//! own memory (pushbuffers, two "app" windows the GPU reads straight from
//! system memory, a cursor, a staging/readback strip) and then composes
//! desktop frames with Organza: wallpaper, four moving rounded windows (one
//! fading, one redrawn by the CPU every frame), SilkBar and cursor.
//!
//! Phase A: 600 frames, each submitted and waited for (latency bound); the
//! CPU redraws a band of one window between frames, as an app would. Frames
//! 0, 299 and 599 are read back strip by strip and every pixel is compared
//! with Organza's CPU reference. Phase B: 1200 frames pipelined 8 deep
//! (throughput). Receipts are `[organza...]` lines; exit 0 = pixels match.
#![no_std]
#![no_main]

use organza::cpu;
use organza::push::Push;
use organza::scene::{encode, Item, Layer};
use organza::twod::{Format, Op, Rect, Surface, TwoD};
use sex_pdx::nvidia_gpu::{ring_v3 as ring, v3, GPU_PD, SWEEP_SLOT};

const W: i32 = 1920;
const H: i32 = 1080;
const TIMEOUT_MS: u64 = 3000;
const PAGE: u64 = 4096;

// System memory block, one pin, bound at SYS_VA.
const SYS_VA: u64 = 0x1_2000_0000;
const PUSH_SLOTS: usize = 8;
const PUSH_SLOT_BYTES: u64 = 16 * 1024;
const PUSH_OFF: u64 = 0;
const CURSOR_OFF: u64 = PUSH_OFF + PUSH_SLOTS as u64 * PUSH_SLOT_BYTES;
const WIN_W: i32 = 640;
const WIN_H: i32 = 400;
const WIN_BYTES: u64 = (WIN_W * 4 * WIN_H) as u64; // 250 pages
const W0_OFF: u64 = CURSOR_OFF + PAGE;
const W1_OFF: u64 = W0_OFF + WIN_BYTES;
const STAGE_OFF: u64 = W1_OFF + WIN_BYTES;
const STAGE_BYTES: u64 = 256 * PAGE;
const STRIP_ROWS: i32 = 128;
const SYS_PAGES: u64 = (STAGE_OFF + STAGE_BYTES) / PAGE;

// VRAM, one object per surface.
const VRAM_VA: u64 = 0x1_4000_0000;
const TARGET_VA: u64 = VRAM_VA;
const WALL_VA: u64 = VRAM_VA + (8 << 20);
const W2_VA: u64 = VRAM_VA + (16 << 20);
const W3_VA: u64 = VRAM_VA + (18 << 20);

const FRAMES_A: u32 = 600;
const FRAMES_B: u32 = 1200;
const CHECK_FRAMES: [u32; 3] = [0, 299, 599];
const TOLERANCE: u32 = 2;

const TARGET: Surface = Surface::packed(TARGET_VA, W as u32, H as u32, Format::Argb8888);
const WALL: Surface = Surface::packed(WALL_VA, W as u32, H as u32, Format::Xrgb8888);
const W0: Surface = Surface::packed(SYS_VA + W0_OFF, WIN_W as u32, WIN_H as u32, Format::Argb8888);
const W1: Surface = Surface::packed(SYS_VA + W1_OFF, WIN_W as u32, WIN_H as u32, Format::Argb8888);
const W2: Surface = Surface::packed(W2_VA, WIN_W as u32, WIN_H as u32, Format::Argb8888);
const W3: Surface = Surface::packed(W3_VA, WIN_W as u32, WIN_H as u32, Format::Argb8888);
const CURSOR: Surface = Surface::packed(SYS_VA + CURSOR_OFF, 32, 32, Format::Argb8888);
const STAGE_WIN: Surface = Surface::packed(SYS_VA + STAGE_OFF, WIN_W as u32, WIN_H as u32, Format::Argb8888);
const STRIP: Surface = Surface::packed(SYS_VA + STAGE_OFF, W as u32, STRIP_ROWS as u32, Format::Argb8888);

#[panic_handler]
fn panic(info: &core::panic::PanicInfo) -> ! {
    sex_pdx::serial_record!("[organza.fatal] {}", info);
    sex_pdx::task_finish(1);
}

fn stop(step: &str, why: &str) -> ! {
    sex_pdx::serial_record!("[organza] stopped step={} reason={}", step, why);
    sex_pdx::task_finish(2);
}

/// One request and the GPU service's one-word reply, other inbox traffic skipped.
fn call(c: v3::Call) -> Result<u64, &'static str> {
    let w = c.wire();
    let deadline = sex_pdx::get_ticks().saturating_add(TIMEOUT_MS);
    let mut cur = sex_pdx::ipc_recv::pdx_call_recv(SWEEP_SLOT, w.opcode, w.args[0], w.args[1], w.args[2])
        .map_err(|_| "no_route")?;
    loop {
        if let Some(m) = cur {
            if m.type_id == 1 && m.caller_pd == GPU_PD {
                return match m.arg0 {
                    v if !v3::is_error(v) => Ok(v),
                    v3::BUSY => Err("busy"), v3::STALE => Err("stale"), v3::LOST => Err("lost"),
                    v3::DENIED => Err("denied"), v3::UNSUPPORTED => Err("unsupported"), _ => Err("invalid"),
                };
            }
        }
        if sex_pdx::get_ticks() > deadline { return Err("timeout"); }
        cur = sex_pdx::pdx_try_listen_raw(0);
        if cur.is_none() { sex_pdx::sys_yield(); }
    }
}

/// `pages` fresh pages of this run's memory, contiguous with nothing else.
fn alloc(pages: u64) -> u64 {
    let mut start = 0;
    let mut left = pages;
    while left != 0 {
        let k = left.min(sex_pdx::program_memory::MAX_PAGES_PER_CALL);
        let m = match sex_pdx::program_memory::grow(k) {
            Ok(m) if m.pages != 0 => m,
            _ => stop("grow", "refused"),
        };
        let first = m.end() - k * PAGE;
        if start == 0 { start = first; } else if first != start + (pages - left) * PAGE { stop("grow", "not_contiguous"); }
        left -= k;
    }
    start
}

/// A context: its token and the ring/status pages the service lent this run.
#[derive(Clone, Copy)]
struct Ctx { token: u64, ring: *mut ring::Ring, status: *const ring::Status, sealed: u64 }

impl Ctx {
    fn create(epoch: u64, engines: u64) -> Result<Ctx, &'static str> {
        let token = call(v3::Call::CtxCreate { epoch, engines })?;
        let ring = call(v3::Call::CtxPage { context: token, which: v3::PAGE_RING })? as *mut ring::Ring;
        let status = call(v3::Call::CtxPage { context: token, which: v3::PAGE_STATUS })? as *const ring::Status;
        Ok(Ctx { token, ring, status, sealed: 0 })
    }

    fn completed(&self) -> u64 {
        // SAFETY: the service lent this page read-only to this run.
        unsafe { core::ptr::addr_of!((*self.status).completed).read_volatile() }
    }

    fn lost(&self) -> u32 { unsafe { core::ptr::addr_of!((*self.status).lost).read_volatile() } }

    /// Queues `records` and a seal; returns the seal's point.
    fn submit(&mut self, records: &[ring::Record]) -> Result<u64, &'static str> {
        let point = self.sealed + 1;
        let seal = ring::Record { op: ring::OP_SEAL, flags: 0, w: [point, 0, 0, 0, 0, 0, 0] };
        // SAFETY: the service lent the ring page read/write to this run.
        unsafe {
            let tail = core::ptr::addr_of!((*self.ring).tail).read_volatile();
            let mut spins = 0u32;
            loop {
                let head = core::ptr::addr_of!((*self.status).head).read_volatile();
                if (tail.wrapping_sub(head) as usize) + records.len() + 1 <= ring::RECORDS { break; }
                spins += 1;
                if spins > 2_000_000 { return Err("ring_full"); }
                sex_pdx::sys_yield();
            }
            for (i, r) in records.iter().chain(core::iter::once(&seal)).enumerate() {
                core::ptr::addr_of_mut!((*self.ring).records[(tail as usize + i) % ring::RECORDS]).write_volatile(*r);
            }
            core::sync::atomic::fence(core::sync::atomic::Ordering::Release);
            core::ptr::addr_of_mut!((*self.ring).tail).write_volatile(tail.wrapping_add(records.len() as u32 + 1));
        }
        core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
        let awake = unsafe { core::ptr::addr_of!((*self.status).awake).read_volatile() };
        if awake == 0 { call(v3::Call::Kick { context: self.token })?; }
        self.sealed = point;
        Ok(point)
    }

    fn wait(&self, point: u64) -> Result<(), &'static str> {
        for _ in 0..50 {
            if self.completed() >= point { return Ok(()); }
            match call(v3::Call::WaitPoint { context: self.token, point }) {
                Ok(v3::WAIT_DONE) => return Ok(()),
                Ok(_) => {}
                Err(e) => return Err(e),
            }
            if self.lost() != 0 { return Err("lost"); }
        }
        Err("not_completed")
    }
}

fn exec(va: u64, bytes: usize) -> ring::Record {
    ring::Record { op: ring::OP_EXEC, flags: 0, w: [va, bytes as u64, 0, 0, 0, 0, 0] }
}

fn bind(va: u64, object: u64, bytes: u64) -> ring::Record {
    ring::Record { op: ring::OP_BIND, flags: 0, w: [va, object, 0, bytes, 0, 0, 0] }
}

// ---- The scene: everything here is a pure function, so the CPU reference
// ---- can recompute any pixel the GPU drew.

const BANDS: i32 = H / 4;

fn wall_band(band: i32) -> u32 {
    let lerp = |a: i32, b: i32| (a + (b - a) * band / (BANDS - 1)) as u32;
    0xff00_0000 | lerp(0x2a, 0xc0) << 16 | lerp(0x10, 0x50) << 8 | lerp(0x30, 0x70)
}

const BLOBS: [(Rect, u32); 6] = [
    (Rect::new(80, 120, 300, 180), 0xff5a1838),
    (Rect::new(1500, 90, 360, 260), 0xff7a2848),
    (Rect::new(700, 640, 520, 300), 0xff3a1040),
    (Rect::new(1200, 820, 640, 200), 0xffa04060),
    (Rect::new(260, 860, 200, 200), 0xff902040),
    (Rect::new(960, 40, 120, 960), 0xff401830),
];

fn wall_px(x: i32, y: i32) -> u32 {
    let mut px = wall_band(y / 4);
    for (r, c) in BLOBS { if r.contains(x, y) { px = c; } }
    px
}

const TITLE: i32 = 28;
const RADIUS: i32 = 12;
const ACCENT: [u32; 4] = [0xe0508a, 0x40a0e0, 0xe0a040, 0x70d090];

/// Premultiplied pixel of window `id` (0..4) at (`x`, `y`); `band` = the CPU
/// redrawn rows of window 0 (none for others).
fn win_px(id: usize, x: i32, y: i32, band: Option<i32>) -> u32 {
    // Rounded corners: hard-edged quarter circles, transparent outside.
    let cx = if x < RADIUS { RADIUS } else if x >= WIN_W - RADIUS { WIN_W - RADIUS } else { x };
    let cy = if y < RADIUS { RADIUS } else if y >= WIN_H - RADIUS { WIN_H - RADIUS } else { y };
    let (dx, dy) = (2 * x + 1 - 2 * cx, 2 * y + 1 - 2 * cy);
    if (cx != x || cy != y) && dx * dx + dy * dy > 4 * RADIUS * RADIUS { return 0; }
    if y < TITLE {
        // Translucent noir candy title bar in the window's accent colour.
        let a = 0xd8;
        let c = ACCENT[id];
        return a << 24 | cpu::mul255(c >> 16 & 0xff, a) << 16 | cpu::mul255(c >> 8 & 0xff, a) << 8 | cpu::mul255(c & 0xff, a);
    }
    if let Some(b) = band { if y >= b && y < b + 8 { return 0xffff_e0f0; } }
    if (x / 16 + y / 16) & 1 == 0 { 0xff1c_1620 } else { 0xff24_1c2a + (id as u32) * 0x0004_0204 }
}

fn cursor_px(x: i32, y: i32) -> u32 {
    if x > y || y >= 24 { return 0; }
    if x == 0 || x == y || y == 23 { 0xff00_0000 } else { 0xffff_ffff }
}

fn band_of(f: u32) -> i32 { TITLE + ((f * 4) % (WIN_H as u32 - TITLE as u32 - 8)) as i32 }

fn tri(v: u32) -> u8 { let v = v % 510; (if v > 255 { 510 - v } else { v }) as u8 }

fn layer(src: Surface, x: i32, y: i32, alpha: u8) -> Item {
    Item::Layer(Layer { src, from: Rect::new(0, 0, src.width as i32, src.height as i32), x, y, op: Op::Over, alpha })
}

fn scene(f: u32) -> [Item; 8] {
    let f = f as i32;
    [
        Item::Layer(Layer { src: WALL, from: Rect::new(0, 0, W, H), x: 0, y: 0, op: Op::Copy, alpha: 255 }),
        layer(W2, 200 + (f * 7) % 900, 150, 255),
        layer(W3, 900, 300 + (f * 3) % 300, tri(f as u32 * 5).max(1)),
        layer(W0, 120 + (f * 11) % 1400, 520 + f % 100, 255),
        layer(W1, 1500 - (f * 5) % 1700, 600, 255),
        Item::Fill { rect: Rect::new(0, 0, W, 36), color: 0xff18_1018 },
        layer(W1, 1300, 4, 0x60), // a translucent menu-like layer over SilkBar
        layer(CURSOR, (f * 13) % W, (f * 9) % H, 255),
    ]
}

/// What the CPU reference reads for a source pixel.
fn fetch(s: &Surface, x: i32, y: i32, band: i32) -> u32 {
    match s.va {
        v if v == WALL.va => wall_px(x, y),
        v if v == W0.va => win_px(0, x, y, Some(band)),
        v if v == W1.va => win_px(1, x, y, None),
        v if v == W2.va => win_px(2, x, y, None),
        v if v == W3.va => win_px(3, x, y, None),
        v if v == CURSOR.va => cursor_px(x, y),
        _ => 0xdead_beef,
    }
}

struct Run {
    sys: u64,
    draw: Ctx,
    e: TwoD,
}

impl Run {
    fn slot(&self, k: usize) -> (&'static mut [u32], u64) {
        let off = PUSH_OFF + k as u64 * PUSH_SLOT_BYTES;
        // SAFETY: this run's pinned block; slot k is not in flight (callers wait).
        let words = unsafe { core::slice::from_raw_parts_mut((self.sys + off) as *mut u32, PUSH_SLOT_BYTES as usize / 4) };
        (words, SYS_VA + off)
    }

    /// Encodes with `fill` into push slot `k`, submits, returns the seal point.
    fn push(&mut self, k: usize, fill: impl FnOnce(&mut TwoD, &mut Push)) -> Result<u64, &'static str> {
        let (words, va) = self.slot(k);
        let mut p = Push::new(words);
        self.e.init(&mut p);
        fill(&mut self.e, &mut p);
        self.e.barrier(&mut p);
        if p.overflowed() { return Err("push_overflow"); }
        let bytes = p.bytes();
        core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
        self.draw.submit(&[exec(va, bytes)])
    }

    fn sys_words(&self, off: u64, words: usize) -> &'static mut [u32] {
        // SAFETY: inside this run's pinned block.
        unsafe { core::slice::from_raw_parts_mut((self.sys + off) as *mut u32, words) }
    }

    fn write_window(&self, off: u64, id: usize, rows: core::ops::Range<i32>, band: Option<i32>) {
        let px = self.sys_words(off, (WIN_W * WIN_H) as usize);
        for y in rows { for x in 0..WIN_W { px[(y * WIN_W + x) as usize] = win_px(id, x, y, band); } }
    }

    /// Reads frame `f` back strip by strip and compares it with the reference.
    fn check(&mut self, f: u32) -> Result<bool, &'static str> {
        let items = scene(f);
        let band = band_of(f);
        let full = Rect::new(0, 0, W, H);
        let (mut exact, mut within, mut worst, mut bad) = (0u64, 0u64, 0u32, None);
        let mut y0 = 0;
        while y0 < H {
            let rows = STRIP_ROWS.min(H - y0);
            let point = self.push(1, |e, p| {
                e.dst(p, &STRIP);
                e.src(p, &TARGET);
                e.blit(p, Rect::new(0, 0, W, rows), 0, y0, Op::Copy, 255);
            })?;
            self.draw.wait(point)?;
            let strip = self.sys_words(STAGE_OFF, (W * STRIP_ROWS) as usize);
            for y in 0..rows {
                for x in 0..W {
                    let gpu = strip[(y * W + x) as usize];
                    let want = cpu::compose_pixel(&items, &full, x, y0 + y, 0, |s, sx, sy| fetch(s, sx, sy, band));
                    let d = cpu::channel_diff(gpu, want);
                    if d == 0 { exact += 1; } else if d <= TOLERANCE { within += 1; }
                    if d > worst { worst = d; }
                    if d > TOLERANCE && bad.is_none() { bad = Some((x, y0 + y, gpu, want)); }
                }
            }
            y0 += rows;
        }
        let total = (W * H) as u64;
        let ok = exact + within == total;
        match bad {
            None => sex_pdx::serial_record!("[organza.check] frame={} pixels={} exact={} within{}={} worst={} ok=1",
                f, total, exact, TOLERANCE, within, worst),
            Some((x, y, g, w)) => sex_pdx::serial_record!(
                "[organza.check] frame={} pixels={} exact={} within{}={} worst={} ok=0 first_bad=({},{}) gpu={:#010x} ref={:#010x}",
                f, total, exact, TOLERANCE, within, worst, x, y, g, w),
        }
        Ok(ok)
    }
}

#[no_mangle]
pub extern "C" fn _start() -> ! {
    let started = sex_pdx::get_ticks();
    let epoch = call(v3::Call::Open).unwrap_or_else(|e| stop("open", e));
    // 2D + copy; a channel without the 2D bit in its mask still carries the
    // 902D object, so fall back to the 3D queue mask.
    let draw = Ctx::create(epoch, v3::ENGINE_2D | v3::ENGINE_COPY)
        .or_else(|_| Ctx::create(epoch, v3::ENGINE_COPY | v3::ENGINE_3D | v3::ENGINE_COMPUTE))
        .unwrap_or_else(|e| stop("ctx_draw", e));
    let mut binder = Ctx::create(epoch, v3::ENGINE_BIND).unwrap_or_else(|e| stop("ctx_bind", e));

    // System memory: one block, offered, pinned and bound once.
    let sys = alloc(SYS_PAGES);
    unsafe { core::ptr::write_bytes(sys as *mut u8, 0, (SYS_PAGES * PAGE) as usize); }
    let access = sex_pdx::dma_lend::DEVICE_READ | sex_pdx::dma_lend::DEVICE_WRITE;
    if let Err(status) = sex_pdx::dma_lend::offer_to(GPU_PD, sys, SYS_PAGES * PAGE, access) {
        sex_pdx::serial_record!("[organza] offer status={:#x}", status);
        stop("offer", "kernel");
    }
    let pin = call(v3::Call::MemPin { epoch, address: sys, pages: SYS_PAGES }).unwrap_or_else(|e| stop("mem_pin", e));
    let mut binds = [bind(SYS_VA, pin, SYS_PAGES * PAGE); 5];
    for (k, (va, pages)) in [(TARGET_VA, 2048u64), (WALL_VA, 2048), (W2_VA, 256), (W3_VA, 256)].into_iter().enumerate() {
        let object = call(v3::Call::VramAlloc { epoch, pages }).unwrap_or_else(|e| stop("vram_alloc", e));
        binds[k + 1] = bind(va, object, pages * PAGE);
    }
    let point = binder.submit(&binds).unwrap_or_else(|e| stop("bind", e));
    binder.wait(point).unwrap_or_else(|e| stop("bind_wait", e));
    let vram = call(v3::Call::VramUsed { epoch }).unwrap_or(0);
    sex_pdx::serial_record!("[organza] open epoch={:#x} draw={:#x} sys_pages={} pin={} vram_bytes={} ms={}",
        epoch, draw.token, SYS_PAGES, pin, vram, sex_pdx::get_ticks().saturating_sub(started));
    let mut run = Run { sys, draw, e: TwoD::new() };

    // Sources: CPU draws the system-memory windows and cursor; the GPU fills
    // the wallpaper and uploads two windows into VRAM through the stage.
    run.write_window(W0_OFF, 0, 0..WIN_H, Some(band_of(0)));
    run.write_window(W1_OFF, 1, 0..WIN_H, None);
    { let c = run.sys_words(CURSOR_OFF, 1024); for y in 0..32 { for x in 0..32 { c[(y * 32 + x) as usize] = cursor_px(x, y); } } }
    let t = sex_pdx::get_ticks();
    let point = run.push(0, |e, p| {
        e.dst(p, &WALL);
        for band in 0..BANDS { e.fill(p, Rect::new(0, band * 4, W, 4), wall_band(band)); }
        for (r, c) in BLOBS { e.fill(p, r, c); }
    }).unwrap_or_else(|e| stop("wallpaper", e));
    run.draw.wait(point).unwrap_or_else(|e| stop("wallpaper_wait", e));
    for (id, dst) in [(2usize, W2), (3, W3)] {
        run.write_window(STAGE_OFF, id, 0..WIN_H, None);
        let point = run.push(0, |e, p| {
            e.dst(p, &dst);
            e.src(p, &STAGE_WIN);
            e.blit(p, Rect::new(0, 0, WIN_W, WIN_H), 0, 0, Op::Copy, 255);
        }).unwrap_or_else(|e| stop("upload", e));
        run.draw.wait(point).unwrap_or_else(|e| stop("upload_wait", e));
    }
    sex_pdx::serial_record!("[organza] sources wallpaper=gpu_fill windows_vram=2 windows_sysmem=2 ms={}",
        sex_pdx::get_ticks().saturating_sub(t));

    // Phase A: one frame at a time, CPU redraws window 0's band in between.
    let full = Rect::new(0, 0, W, H);
    let mut all_ok = true;
    let mut check_ms = 0;
    let t = sex_pdx::get_ticks();
    for f in 0..FRAMES_A {
        if f != 0 {
            let (old, new) = (band_of(f - 1), band_of(f));
            run.write_window(W0_OFF, 0, old..old + 8, Some(new));
            run.write_window(W0_OFF, 0, new..new + 8, Some(new));
        }
        let items = scene(f);
        let point = run.push(0, |e, p| encode(e, p, &TARGET, full, &items)).unwrap_or_else(|e| stop("frame", e));
        run.draw.wait(point).unwrap_or_else(|e| stop("frame_wait", e));
        if CHECK_FRAMES.contains(&f) {
            let c = sex_pdx::get_ticks();
            all_ok &= run.check(f).unwrap_or_else(|e| stop("check", e));
            check_ms += sex_pdx::get_ticks().saturating_sub(c);
        }
    }
    let ms = sex_pdx::get_ticks().saturating_sub(t).saturating_sub(check_ms).max(1);
    sex_pdx::serial_record!("[organza.bench] mode=wait_each frames={} ms={} fps={} us_per_frame={}",
        FRAMES_A, ms, FRAMES_A as u64 * 1000 / ms, ms * 1000 / FRAMES_A as u64);

    // Phase B: pipelined, PUSH_SLOTS frames in flight, sources unchanged.
    let mut points = [0u64; PUSH_SLOTS];
    let t = sex_pdx::get_ticks();
    for i in 0..FRAMES_B {
        let k = i as usize % PUSH_SLOTS;
        if points[k] != 0 { run.draw.wait(points[k]).unwrap_or_else(|e| stop("pipe_wait", e)); }
        let items = scene(FRAMES_A - 1);
        // Move only the cursor and the fading window so frames differ.
        let mut items = items;
        items[7] = layer(CURSOR, (i as i32 * 13) % W, (i as i32 * 9) % H, 255);
        items[2] = layer(W3, 900, 300 + (i as i32 * 3) % 300, tri(i * 5).max(1));
        points[k] = run.push(k, |e, p| encode(e, p, &TARGET, full, &items)).unwrap_or_else(|e| stop("pipe", e));
    }
    let last = *points.iter().max().unwrap_or(&0);
    run.draw.wait(last).unwrap_or_else(|e| stop("pipe_drain", e));
    let ms = sex_pdx::get_ticks().saturating_sub(t).max(1);
    sex_pdx::serial_record!("[organza.bench] mode=pipelined depth={} frames={} ms={} fps={} us_per_frame={}",
        PUSH_SLOTS, FRAMES_B, ms, FRAMES_B as u64 * 1000 / ms, ms * 1000 / FRAMES_B as u64);

    let _ = call(v3::Call::Close { epoch });
    sex_pdx::serial_record!("[organza] complete pixel_ok={} ms={}", all_ok as u8, sex_pdx::get_ticks().saturating_sub(started));
    sex_pdx::task_finish(if all_ok { 0 } else { 3 });
}
