//! Clears the program lanes' free video memory with the GPU's copy engine.
//!
//! One lane belongs to the service alone. Only its address space maps the whole VRAM
//! pool, so no program's work can reach another program's memory through it. Memory is
//! cleared after it was freed (and once after boot), so an allocation finds it clean and
//! waits for nothing. Before, every allocation was cleared by the CPU through PRAMIN:
//! 26 s of a 34 s model load on the x17.

use super::*;
use core::ops::Range;
use sex_gpu_nv::{copy_dma, program_vram::{CE2_MAX_CHUNK_BYTES, CHUNK, MAX_CHUNKS}, Error};

/// Where the pool is mapped in the washing lane.
const WINDOW_VA: u64 = 2 << 32;
/// Mapped piece by piece on first use: one page table each.
const BLOCK: u64 = 2 << 20;
/// One bit for each block of the largest pool.
const MAPPED_WORDS: usize = (MAX_CHUNKS as u64 * CHUNK / BLOCK).div_ceil(64) as usize;
/// What one batch clears. Bounds the page table writes of one serve pass at boot.
const BATCH_BYTES: u64 = 32 << 20;
/// A batch takes well under a millisecond at GDDR6 speed.
const LATE_MS: u64 = 500;
const FENCE: usize = 0;

pub(super) struct Wash {
    mapped: [u64; MAPPED_WORDS],
    in_flight: Option<Range<u64>>,
    since: u64,
    point: u32,
    batches: u32,
    bytes: u64,
}

impl Service<'_> {
    /// Makes this lane, which must never serve a program, the one that clears memory.
    pub(in super::super) fn start_washing(&mut self, bar0: &mut Bar0) -> Result<(), Error> {
        self.channel.reset_release_word(FENCE);
        self.channel.stage_service(bar0, &copy_dma::ce2_select())?;
        self.wash = Some(Wash { mapped: [0; MAPPED_WORDS], in_flight: None, since: 0, point: 0, batches: 0, bytes: 0 });
        Ok(())
    }

    pub(in super::super) fn washing(&self) -> bool {
        !self.dead && self.wash.as_ref().is_some_and(|wash| wash.in_flight.is_some())
    }

    /// Takes back a finished batch and sends the next. Returns whether one is running.
    pub(in super::super) fn wash_pass(&mut self, bar0: &mut Bar0, clock: &mut GuardClock) -> bool {
        if self.dead {
            return false;
        }
        let Some(wash) = self.wash.as_mut() else { return false };
        let Some((pool, _)) = self.vram.as_ref() else { return false };
        let now = sex_pdx::get_ticks();
        if let Some(range) = wash.in_flight.take() {
            if self.channel.release_word_for(FENCE) != Some(wash.point) {
                if now.wrapping_sub(wash.since) > LATE_MS {
                    // The range stays marked as in the wash: the engine may still write it.
                    log!("{} phase=wash_stopped reason=late vram={:#x}+{:#x} point={} word={:?} state={:?}", LABEL,
                        range.start, range.end - range.start, wash.point, self.channel.release_word_for(FENCE),
                        self.channel.fifo_state(bar0));
                    self.dead = true;
                    return false;
                }
                wash.in_flight = Some(range);
                return true;
            }
            // The fence says the engine is done; both ends say that it wrote here.
            let whole = pool.borrow().pool();
            for at in [range.start, range.end - 4] {
                // SAFETY: the serve loop owns PRAMIN.
                let word = unsafe { sex_gpu_nv::pramin::read_word(bar0, whole.clone(), at) };
                if !matches!(word, Ok(0)) {
                    log!("{} phase=wash_stopped reason=not_zero vram={:#x} word={:x?}", LABEL, at, word);
                    self.dead = true;
                    return false;
                }
            }
            wash.batches += 1;
            wash.bytes += range.end - range.start;
            pool.borrow_mut().washed(range);
            if pool.borrow().dirty_chunks() == 0 {
                log!("{} phase=washed batches={} mib={} last_ms={}", LABEL, wash.batches, wash.bytes >> 20,
                    now.wrapping_sub(wash.since));
                (wash.batches, wash.bytes) = (0, 0);
            }
        }
        let Some(range) = pool.borrow_mut().take_dirty(BATCH_BYTES) else { return false };
        let whole = pool.borrow().pool();
        let sent = (|| -> Result<(), &'static str> {
            let (first, last) = ((range.start - whole.start) / BLOCK, (range.end - 1 - whole.start) / BLOCK);
            for block in first..=last {
                let (word, bit) = ((block / 64) as usize, 1u64 << (block % 64));
                if wash.mapped[word] & bit != 0 {
                    continue;
                }
                let start = whole.start + block * BLOCK;
                let pages = (whole.end - start).min(BLOCK) / PAGE;
                // SAFETY: the pool is the service's for this GPU epoch and stays mapped here.
                unsafe {
                    self.vas.map_vram(bar0, clock, WINDOW_VA + block * BLOCK, pages, start, whole.clone(), 0)?;
                }
                wash.mapped[word] |= bit;
            }
            let fence = self.channel.release_va_for(FENCE).ok_or("no_fence")?;
            let mut at = range.start;
            while at < range.end {
                let bytes = (range.end - at).min(CE2_MAX_CHUNK_BYTES);
                wash.point = wash.point.wrapping_add(1);
                let words = copy_dma::ce2_inline_zero(WINDOW_VA + (at - whole.start), bytes as u32, fence, wash.point)
                    .ok_or("packet")?;
                self.channel.stage_service(bar0, &words).map_err(|_| "ring")?;
                at += bytes;
            }
            // SAFETY: every packet writes only mapped pool memory that nobody owns.
            unsafe { self.channel.publish(bar0) }.map_err(|_| "publish")
        })();
        if let Err(reason) = sent {
            log!("{} phase=wash_stopped reason={} vram={:#x}+{:#x}", LABEL, reason, range.start, range.end - range.start);
            self.dead = true;
            return false;
        }
        wash.in_flight = Some(range);
        wash.since = now;
        true
    }

    /// Before an allocation of `bytes`: if no clean run is long enough, finish the wash.
    pub(in super::super) fn wash_for(&mut self, bar0: &mut Bar0, clock: &mut GuardClock, bytes: u64) {
        let clean = |service: &Self| {
            service.vram.as_ref().is_none_or(|(pool, _)| pool.borrow().has_clean(bytes))
        };
        if clean(self) {
            return;
        }
        let started = sex_pdx::get_ticks();
        while self.wash_pass(bar0, clock) && !clean(self) {
            core::hint::spin_loop();
        }
        log!("{} phase=wash_waited bytes={:#x} clean={} ms={}", LABEL, bytes, clean(self) as u8,
            sex_pdx::get_ticks().wrapping_sub(started));
    }
}
