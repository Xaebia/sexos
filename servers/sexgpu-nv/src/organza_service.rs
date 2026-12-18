// SPDX-License-Identifier: GPL-3.0-only
//! Organza inside the GPU service: the desktop compositor for Display.
//!
//! Display is a service, not a program row, so it cannot be an NVK v3 client
//! itself. PD53 keeps the last lane for Organza and drives it through the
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
use organza::{cpu, push::Push, scene::{encode, Item, Layer}, twod::{Format, Op, Rect, Surface, TwoD}, wire};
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

pub(super) struct Organza<'s, 'd> {
    lane: Service<'s>,
    draw: InternalCtx,
    bind: InternalCtx,
    dma: Dma<'d>,
    e: TwoD,
}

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

impl<'s, 'd> Organza<'s, 'd> {
    /// Opens the internal session on `lane`, binds the DMA block, runs the
    /// self-test. None (logged) when any step is refused: the app lanes are
    /// unaffected either way.
    pub(super) fn start(
        mut lane: Service<'s>, dma: Dma<'d>, session: &mut Session<'_, '_>, bar0: &mut Bar0, clock: &mut GuardClock,
    ) -> Option<Self> {
        if dma.len() < DMA_BYTES || dma.bus % PAGE != 0 {
            log!("{} stopped step=dma bytes={} bus={:#x}", LABEL, dma.len(), dma.bus);
            return None;
        }
        let Some((draw, bind_ctx)) = lane.open_internal(v3::ENGINE_2D | v3::ENGINE_COPY) else {
            log!("{} stopped step=open", LABEL);
            return None;
        };
        let pages = DMA_BYTES as u64 / PAGE;
        let Some(sys) = lane.pin_device(dma.bus, pages) else {
            log!("{} stopped step=pin_device", LABEL);
            return None;
        };
        let Some(vram) = lane.vram_internal(bar0, (SURF_BYTES as u64).div_ceil(PAGE)) else {
            log!("{} stopped step=vram", LABEL);
            return None;
        };
        let records = [bind(SYS_VA, sys, pages * PAGE), bind(VRAM_VA, vram, (SURF_BYTES as u64 + 0xffff) & !0xffff)];
        let ok = lane.submit_internal(session, bar0, clock, bind_ctx, &records)
            .is_some_and(|p| lane.wait_internal(session, bar0, clock, bind_ctx, p, WAIT_MS));
        if !ok {
            log!("{} stopped step=bind", LABEL);
            return None;
        }
        let mut o = Organza { lane, draw, bind: bind_ctx, dma, e: TwoD::new() };
        o.selftest(session, bar0, clock);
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
        let point = self.lane.submit_internal(session, bar0, clock, self.draw, &[exec(SYS_VA, bytes)]).ok_or("submit")?;
        if !self.lane.wait_internal(session, bar0, clock, self.draw, point, WAIT_MS) { return Err("wait"); }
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

    /// Takes Organza's messages from the service loop; true = answered.
    pub(super) fn handle(&mut self, _session: &mut Session<'_, '_>, _bar0: &mut Bar0, _clock: &mut GuardClock, m: &PdxMessage) -> bool {
        match m.type_id {
            wire::OP_FRAME | wire::OP_FORGET => {
                // Display's frame spans and app pages arrive with the kernel
                // pairing (scene region, frame view, region offers).
                let _ = sex_pdx::pdx_reply(m.caller_pd, wire::BUSY);
                true
            }
            _ => false,
        }
    }

    #[allow(dead_code)]
    pub(super) fn bind_ctx(&self) -> InternalCtx { self.bind }
}
