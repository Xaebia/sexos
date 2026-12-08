// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! One retained CE channel with triple-buffered overlapping 64-row strips.
//! Each slot owns its staging slice, 128-byte push slot, and 8-byte fence slot
//! until GP_GET, its C7B5 copy semaphore, and its terminal semaphore agree.
use super::*;
use crate::{gr_vm::{self, MappedExtent}, layout::Range, pte::{Access, Aperture}};

pub const STRIP_BYTES: usize = 1920 * 64 * 4;
pub const STRIP_SLOTS: usize = 3;
pub const STAGING_BYTES: usize = STRIP_SLOTS * STRIP_BYTES;
const PUSH_SLOT_BYTES: usize = 128;
const FENCE_SLOT_BYTES: usize = 8;
const VISIBLE_BYTES: u64 = 1920 * 1080 * 4;
const SOURCE: u64 = 0x00800000;
const DESTINATIONS: [u64; 3] = [0x01000000, 0x02000000, 0x03000000];
const CONTROL: u64 = 0x00400000;

const _: () = assert!(STAGING_BYTES as u64 <= copy_vm::WINDOW_BYTES);
const _: () = assert!(STRIP_SLOTS * PUSH_SLOT_BYTES <= PAGE_BYTES);
const _: () = assert!(STRIP_SLOTS * FENCE_SLOT_BYTES <= PAGE_BYTES);

const fn slot_source_va(slot: usize) -> u64 {
    debug_assert!(slot < STRIP_SLOTS);
    SOURCE + (slot * STRIP_BYTES) as u64
}

const fn slot_push_offset(slot: usize) -> usize {
    debug_assert!(slot < STRIP_SLOTS);
    slot * PUSH_SLOT_BYTES
}

const fn slot_fence_offset(slot: usize) -> usize {
    debug_assert!(slot < STRIP_SLOTS);
    slot * FENCE_SLOT_BYTES
}

const fn slot_staging_range(slot: usize) -> core::ops::Range<usize> {
    debug_assert!(slot < STRIP_SLOTS);
    let start = slot * STRIP_BYTES;
    start..start + STRIP_BYTES
}

fn fill_staging_opaque(dst: &mut [u8], pixels: &[u32]) {
    debug_assert_eq!(dst.len(), core::mem::size_of_val(pixels));
    const OPAQUE_PAIR: u64 = 0xff00_0000_ff00_0000;
    let mut pairs = pixels.chunks_exact(2);
    let mut dst_chunks = dst.chunks_exact_mut(8);
    for (out, pair) in dst_chunks.by_ref().zip(pairs.by_ref()) {
        let packed = u64::from(pair[0]) | (u64::from(pair[1]) << 32);
        out.copy_from_slice(&(packed | OPAQUE_PAIR).to_le_bytes());
    }
    if let Some(&tail) = pairs.remainder().first() {
        dst_chunks.into_remainder()[..4]
            .copy_from_slice(&(tail | 0xff00_0000).to_le_bytes());
    }
}

pub struct Upload<'a> {
    probe: Probe<'a>,
    staging: Dma<'a>,
    images: [Range; 3],
    count: usize,
    sequence: u32,
    in_flight: [Option<(u32, u32)>; STRIP_SLOTS],
    next_slot: usize,
    early_completions: u64,
    ready: bool,
    /// TSC cycles spent filling staging (CPU) and waiting for CE2, since the
    /// last `take_cycles`.
    cpu_cycles: u64,
    wait_cycles: u64,
}

fn tsc() -> u64 {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: RDTSC has no memory effects.
    { unsafe { core::arch::x86_64::_rdtsc() } }
    #[cfg(not(target_arch = "x86_64"))]
    { 0 }
}

fn carve<'a>(tail: Dma<'a>, bytes: usize) -> Result<(Dma<'a>, Dma<'a>), Error> {
    if bytes > tail.len() {
        return Err(Error::BufferTooSmall { need: bytes, have: tail.len() });
    }
    let end = tail.bus.checked_add(bytes as u64).ok_or(Error::Gsp("CE2 DMA overflow"))?;
    let (head, rest) = tail.cpu.split_at_mut(bytes);
    Ok((Dma::new(head, tail.bus), Dma::new(rest, end)))
}

/// # Safety
/// The two or three images must be the disjoint pinned linear images of this
/// display epoch. The BOOT DMA tail must be unused after the two display push pages.
/// Retain all backing on every error, including an indeterminate RM reply.
pub unsafe fn prepare<'a>(session: &mut Session<'_, '_>, io: &mut impl Mmio,
    clock: &mut impl Clock, config: CoherentConfig, tail: Dma<'a>, images: &[Range])
    -> Result<Upload<'a>, Error> {
    if config.window != CONTROL || config.channel.id != 0 || config.channel.engine != 11
        || !(2..=3).contains(&images.len()) || images.iter().any(|r| r.size < VISIBLE_BYTES
        || r.addr.checked_add(r.size).is_none()) {
        return Err(Error::Gsp("invalid desktop CE2 extents"));
    }
    let count = images.len();
    let mut all = [images[0]; 3];
    all[..count].copy_from_slice(images);
    let images = all;
    let (dma, tail) = SmokeDma::reserve(tail, config.method_bytes, CONTROL)?;
    let (staging, tail) = carve(tail, STAGING_BYTES)?;
    let (mut tables, tail) = carve(tail, gr_vm::TABLE_PAGES * PAGE_BYTES)?;
    let (instance, tail) = carve(tail, PAGE_BYTES)?;
    let (userd, _unused) = carve(tail, PAGE_BYTES)?;
    let ring = dma.page_va(Page::Ring);
    let plan = CopyChannel {
        va_space: config.vaspace, channel_id: config.channel.id, runqueue: config.runqueue,
        copy_engine_type: config.channel.engine, ring_va: ring..ring + PAGE,
        aperture: Aperture::CoherentSystem, instance: instance.bus..instance.bus + PAGE,
        userd_page: userd.bus..userd.bus + PAGE, method_dma: dma.method_range(),
        reported_method_bytes: config.method_bytes,
    };
    plan.encode()?;
    instance.cpu.fill(0);
    userd.cpu.fill(0);
    let [_, _, fence, ring, push] = dma.mappings();
    let to_span = |m: Mapping| MappedExtent { gpu_va: m.va, backing: m.backing,
        aperture: m.aperture, access: m.access, privileged: false };
    let dest = |i: usize| MappedExtent { gpu_va: DESTINATIONS[i],
        backing: images[i].addr..images[i].addr + VISIBLE_BYTES,
        aperture: Aperture::LocalVideo, access: Access::ReadWrite, privileged: false };
    let spans = [to_span(fence), to_span(ring),
        to_span(push), MappedExtent { gpu_va: SOURCE, backing: staging.bus..staging.bus + STAGING_BYTES as u64,
            aperture: Aperture::CoherentSystem, access: Access::ReadOnly, privileged: false },
        dest(0), dest(1), dest(2)];
    let root = unsafe { gr_vm::stage_coherent(&mut tables, &spans[..4 + count]) }?;
    let mut prepared = finish_prepare(session, io, clock, PrepareChannel { plan,
        copy_object: config.copy_object, root, dma: ManuallyDrop::new(dma),
        userd_dma: Some(ManuallyDrop::new(userd)),
        backing: ProbeBacking::Desktop { _tables: tables, _instance: instance },
        bounce: None }).map_err(|failure| failure.error)?;
    // Same fixed FIFO route and USERD key as the v124 CHID 0 execution.
    prepared.diagnostic_r535_doorbell(1, 0)?;
    Ok(Upload { probe: prepared.probe, staging, images, count, sequence: 0,
        in_flight: [None; STRIP_SLOTS], next_slot: 0, early_completions: 0,
        ready: true, cpu_cycles: 0, wait_cycles: 0 })
}

fn strip_destination(images: &[Range], address: u64, offset: u64, bytes: usize) -> Result<u64, Error> {
    let slot = images.iter().position(|r| r.addr == address)
        .ok_or(Error::Gsp("unmapped desktop CE2 destination"))?;
    if bytes == 0 || bytes > STRIP_BYTES || offset % STRIP_BYTES as u64 != 0
        || offset >= VISIBLE_BYTES || bytes as u64 != (VISIBLE_BYTES - offset).min(STRIP_BYTES as u64) {
        return Err(Error::Gsp("invalid desktop CE2 strip"));
    }
    Ok(DESTINATIONS[slot] + offset)
}

// Sample short CE2 completions earlier while retaining the original two-second
// delay budget. Each strip adds at most one guarded poll on a slow channel.
fn fence_poll_delays_us() -> impl Iterator<Item = u32> {
    [25, 75].into_iter().chain(core::iter::repeat_n(100, 19_999))
}

impl Upload<'_> {
    fn in_flight_count(&self) -> usize {
        self.in_flight.iter().filter(|slot| slot.is_some()).count()
    }

    fn wait_slot(
        probe: &mut Probe<'_>, io: &mut impl Mmio, clock: &mut impl Clock,
        slot: usize, copy: u32, terminal: u32, active: u32, early_completions: &mut u64,
    ) -> Result<(), Error> {
        let fence_offset = slot_fence_offset(slot);
        for delay_us in fence_poll_delays_us() {
            if unsafe { probe.dma.terminal_fence_reached_at(fence_offset, terminal) }
                && probe.dma.fence_words_at(fence_offset) == (copy, terminal)
                && probe.userd.upload_in_flight(io, probe.ring.put(), active)? < active
            {
                clock.checkpoint()?;
                // The 75-us delay follows the extra check at +25 us.
                if delay_us == 75 { *early_completions += 1; }
                return Ok(());
            }
            clock.delay_us(delay_us);
        }
        Err(Error::Gsp("CE2 desktop upload fence timeout"))
    }

    /// Enqueue one desktop strip into the next ring slot, reclaiming only that
    /// slot if it is still in flight so up to `STRIP_SLOTS` strips overlap on CE2.
    ///
    /// # Safety
    /// The addressed image must be the retired back owned by DisplayVram.
    /// Any failure permanently parks the retained channel and display pair.
    pub(crate) unsafe fn enqueue(&mut self, io: &mut impl Mmio, clock: &mut impl Clock,
        address: u64, offset: u64, pixels: &[u32]) -> Result<(), Error> {
        if !self.ready { return Err(Error::Gsp("CE2 desktop uploader faulted")); }
        let bytes = core::mem::size_of_val(pixels);
        let dest = strip_destination(&self.images[..self.count], address, offset, bytes)?;
        let copy = self.sequence.checked_add(1).ok_or(Error::Gsp("CE2 fence exhausted"))?;
        let terminal = copy.checked_add(1).ok_or(Error::Gsp("CE2 fence exhausted"))?;
        self.ready = false;
        let slot = self.next_slot;
        let active = self.in_flight_count() as u32;
        if let Some((old_copy, old_term)) = self.in_flight[slot] {
            let waiting = tsc();
            Self::wait_slot(
                &mut self.probe, io, clock, slot, old_copy, old_term, active,
                &mut self.early_completions,
            )?;
            self.wait_cycles += tsc().wrapping_sub(waiting);
            self.in_flight[slot] = None;
        } else {
            self.probe.userd.upload_in_flight(io, self.probe.ring.put(), active)?;
        }
        let filling = tsc();
        fill_staging_opaque(&mut self.staging.cpu[slot_staging_range(slot)][..bytes], pixels);
        let filled = tsc();
        self.cpu_cycles += filled.wrapping_sub(filling);
        let probe = &mut self.probe;
        let fence_addr = probe.dma.page_va(Page::Fence) + slot_fence_offset(slot) as u64;
        let source_addr = slot_source_va(slot);
        let mut packet = [0u32; 30];
        push::Push::new(&mut packet[..2]).inc(push::SUBC_COPY, push::method::SET_OBJECT,
            &[push::AMPERE_DMA_COPY_B]).map_err(|_| Error::Gsp("CE2 object packet invalid"))?;
        let methods = push::copy_linear(source_addr, dest, bytes as u32, fence_addr, copy)
            .ok_or(Error::Gsp("CE2 desktop copy packet invalid"))?;
        let end = 2 + methods.len();
        packet[2..end].copy_from_slice(&methods);
        let release = push::copy_terminal_sys_fence_irq(fence_addr + 4, terminal, false)
            .ok_or(Error::Gsp("CE2 desktop fence invalid"))?;
        let words = end + release.len();
        if words * 4 > PUSH_SLOT_BYTES {
            return Err(Error::Gsp("CE2 desktop push slot overflow"));
        }
        packet[end..words].copy_from_slice(&release);
        let push_offset = slot_push_offset(slot);
        let push_addr = probe.dma.page_va(Page::Push) + push_offset as u64;
        let push_page = unsafe { probe.dma.page_mut(Page::Push) };
        for (dst, word) in push_page[push_offset..push_offset + PUSH_SLOT_BYTES]
            .chunks_exact_mut(4)
            .zip(&packet[..words])
        {
            dst.copy_from_slice(&word.to_le_bytes());
        }
        let ring_page = unsafe { probe.dma.page_mut(Page::Ring) };
        let mut port = Port { io, userd: &mut probe.userd, ring_page, put: 0, error: None };
        probe.ring.submit_push(&mut port, push_addr, words as u32)
            .map_err(|_| port.error.unwrap_or(Error::Gsp("CE2 desktop submit rejected")))?;
        self.in_flight[slot] = Some((copy, terminal));
        self.next_slot = (slot + 1) % STRIP_SLOTS;
        self.sequence = terminal;
        self.ready = true;
        Ok(())
    }

    /// Drain all remaining in-flight strip slots in submission order and confirm
    /// that `GP_GET == GP_PUT`.
    ///
    /// # Safety
    /// Any failure permanently parks the retained channel and display pair.
    pub(crate) unsafe fn flush(
        &mut self, io: &mut impl Mmio, clock: &mut impl Clock,
    ) -> Result<(), Error> {
        if !self.ready { return Err(Error::Gsp("CE2 desktop uploader faulted")); }
        self.ready = false;
        let waiting = tsc();
        for i in 0..STRIP_SLOTS {
            let slot = (self.next_slot + i) % STRIP_SLOTS;
            if let Some((copy, terminal)) = self.in_flight[slot] {
                let active = self.in_flight_count() as u32;
                Self::wait_slot(
                    &mut self.probe, io, clock, slot, copy, terminal, active,
                    &mut self.early_completions,
                )?;
                self.in_flight[slot] = None;
            }
        }
        self.probe.userd.upload_in_flight(io, self.probe.ring.put(), 0)?;
        self.wait_cycles += tsc().wrapping_sub(waiting);
        self.ready = true;
        Ok(())
    }

    /// # Safety
    /// The addressed image must be the retired back owned by DisplayVram.
    /// Any failure permanently parks the retained channel and display pair.
    pub(crate) unsafe fn write(&mut self, io: &mut impl Mmio, clock: &mut impl Clock,
        address: u64, offset: u64, pixels: &[u32]) -> Result<(), Error> {
        unsafe { self.enqueue(io, clock, address, offset, pixels) }?;
        unsafe { self.flush(io, clock) }
    }

    pub fn early_completions(&self) -> u64 { self.early_completions }

    /// (CPU staging fill, submit-to-fence) TSC cycles since the last call.
    pub fn take_cycles(&mut self) -> (u64, u64) {
        let taken = (self.cpu_cycles, self.wait_cycles);
        self.cpu_cycles = 0;
        self.wait_cycles = 0;
        taken
    }

    pub fn terminal_token(&self) -> u32 { self.sequence }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use std::{collections::VecDeque, vec, vec::Vec};

    #[test]
    fn short_fence_poll_preserves_slow_channel_cadence_and_timeout() {
        let mut delays = fence_poll_delays_us();
        assert_eq!(delays.next(), Some(25));
        assert_eq!(delays.next(), Some(75));
        assert!(delays.all(|delay| delay == 100));
        assert_eq!(fence_poll_delays_us().sum::<u32>(), 2_000_000);
    }

    #[test]
    fn admits_only_whole_visible_strips_inside_the_two_registered_images() {
        let pair = [0x2200000, 0x4200000].map(|addr| Range { addr, size: 0x7f0000 });
        for (i, image) in pair.iter().enumerate() {
            let mut offset = 0;
            for row in (0..1080).step_by(64) {
                let bytes = (1080 - row).min(64) * 7680;
                assert_eq!(strip_destination(&pair, image.addr, offset, bytes), Ok(DESTINATIONS[i] + offset));
                offset += bytes as u64;
            }
            assert_eq!(offset, VISIBLE_BYTES);
            assert!(strip_destination(&pair, image.addr, offset, STRIP_BYTES).is_err());
        }
        assert!(strip_destination(&pair, pair[0].addr + 4096, 0, STRIP_BYTES).is_err());
        assert!(strip_destination(&pair, pair[0].addr, 1, STRIP_BYTES).is_err());
        assert!(strip_destination(&pair, pair[0].addr, 0, 4).is_err());
    }

    #[test]
    fn triple_slot_va_push_fence_and_staging_offsets_are_disjoint_and_fit_one_window() {
        assert_eq!(STRIP_SLOTS, 3);
        assert_eq!(STAGING_BYTES, 1_474_560);
        assert!((STAGING_BYTES as u64) < copy_vm::WINDOW_BYTES);
        for slot in 0..STRIP_SLOTS {
            let va = slot_source_va(slot);
            assert_eq!(va, SOURCE + (slot * STRIP_BYTES) as u64);
            assert!(va + STRIP_BYTES as u64 <= SOURCE + copy_vm::WINDOW_BYTES);
            assert_eq!(slot_push_offset(slot), slot * 128);
            assert!(slot_push_offset(slot) + 128 <= PAGE_BYTES);
            assert_eq!(slot_fence_offset(slot), slot * 8);
            assert!(slot_fence_offset(slot) + 8 <= PAGE_BYTES);
            assert_eq!(slot_staging_range(slot), slot * STRIP_BYTES..(slot + 1) * STRIP_BYTES);
        }
    }

    #[test]
    fn u64_staging_fill_forces_opaque_alpha_for_even_odd_and_empty_slices() {
        // Empty
        let mut empty = [];
        fill_staging_opaque(&mut empty, &[]);

        // Single odd pixel
        let mut one = [0u8; 4];
        fill_staging_opaque(&mut one, &[0x0012_3456]);
        assert_eq!(one, 0xff12_3456u32.to_le_bytes());

        // Even pairs (mix of zero, partial, and full alpha)
        let even_pixels = [0x0011_2233, 0x5544_5566, 0xff77_8899, 0x00aa_bbcc];
        let mut even_out = [0u8; 16];
        fill_staging_opaque(&mut even_out, &even_pixels);
        for (chunk, &px) in even_out.chunks_exact(4).zip(&even_pixels) {
            assert_eq!(chunk, (px | 0xff00_0000).to_le_bytes());
        }

        // Odd length > 2 (pairs + trailing pixel)
        let odd_pixels = [0x0001_0203, 0x1204_0506, 0x8007_0809, 0xfe0a_0b0c, 0x000d_0e0f];
        let mut odd_out = [0u8; 20];
        fill_staging_opaque(&mut odd_out, &odd_pixels);
        for (chunk, &px) in odd_out.chunks_exact(4).zip(&odd_pixels) {
            assert_eq!(chunk, (px | 0xff00_0000).to_le_bytes());
        }
    }

    struct SimMmio {
        doorbells: usize,
    }

    impl Mmio for SimMmio {
        fn read(&mut self, offset: u32) -> u32 {
            if offset == crate::regs::PMC_BOOT_0 { 0x1740_00a1 } else { 0 }
        }
        fn write(&mut self, offset: u32, _value: u32) {
            if offset == 0xbb0090 { self.doorbells += 1; }
        }
    }

    struct SimClock {
        fence_page: *mut u8,
        userd_page: *mut u8,
        pending: VecDeque<(usize, u32, u32)>,
        completed: Vec<(usize, u32, u32)>,
        get: u32,
        delays: usize,
    }

    impl Clock for SimClock {
        fn delay_us(&mut self, _us: u32) {
            self.delays += 1;
            if let Some((slot, copy, term)) = self.pending.pop_front() {
                unsafe {
                    let fptr = self.fence_page.add(slot_fence_offset(slot)).cast::<u32>();
                    fptr.write_volatile(copy.to_le());
                    fptr.add(1).write_volatile(term.to_le());
                    self.get = (self.get + 1) % RING_ENTRIES;
                    // CHID 0 USERD slot starts at byte 0; GP_GET is at offset 0x88.
                    let gptr = self.userd_page.add(0x88).cast::<u32>();
                    gptr.write_volatile(self.get.to_le());
                }
                self.completed.push((slot, copy, term));
            }
        }
    }

    fn aligned_bytes(words: usize) -> Vec<u32> {
        vec![0u32; words]
    }

    fn as_bytes_mut(words: &mut [u32]) -> &mut [u8] {
        unsafe { core::slice::from_raw_parts_mut(words.as_mut_ptr().cast::<u8>(), words.len() * 4) }
    }

    #[test]
    fn triple_buffered_enqueue_reclaim_flush_and_write_order() {
        let mut dma_words = aligned_bytes((6 * PAGE_BYTES) / 4);
        let mut staging_words = aligned_bytes(STAGING_BYTES / 4);
        let mut userd_words = aligned_bytes(PAGE_BYTES / 4);
        let mut tables_words = aligned_bytes(PAGE_BYTES / 4);
        let mut instance_words = aligned_bytes(PAGE_BYTES / 4);

        let dma_slice = as_bytes_mut(&mut dma_words);
        let staging_slice = as_bytes_mut(&mut staging_words);
        let userd_slice = as_bytes_mut(&mut userd_words);
        let tables_slice = as_bytes_mut(&mut tables_words);
        let instance_slice = as_bytes_mut(&mut instance_words);

        let fence_page_ptr = unsafe { dma_slice.as_mut_ptr().add(Page::Fence as usize * PAGE_BYTES) };
        let userd_page_ptr = userd_slice.as_mut_ptr();

        let (dma, _unused) = SmokeDma::reserve(Dma::new(dma_slice, 0x1000_0000), 4096, CONTROL)
            .expect("reserve SmokeDma");
        let ring_va = dma.page_va(Page::Ring);
        let push_base_va = dma.page_va(Page::Push);
        let plan = CopyChannel {
            va_space: 0x0010_0001,
            channel_id: 0,
            runqueue: 0,
            copy_engine_type: 11,
            ring_va: ring_va..ring_va + PAGE,
            aperture: Aperture::CoherentSystem,
            instance: 0x2000_0000..0x2000_0000 + PAGE,
            userd_page: 0x2001_0000..0x2001_0000 + PAGE,
            method_dma: dma.method_range(),
            reported_method_bytes: 4096,
        };
        let channel = unsafe { CopyLifecycle::from_allocated(&plan, 0x0010_0002, ()) }
            .ok().expect("lifecycle");
        let vas = unsafe { ExternalVas::coherent_sysmem(plan.va_space, 0x2002_0000..0x2002_0000 + PAGE) }
            .expect("vas");
        let userd = unsafe {
            CopyUserd::new_coherent(&plan, 0x1_0000, ManuallyDrop::new(Dma::new(userd_slice, 0x2001_0000)))
        }.expect("userd");
        let ring = Ring::new(RING_ENTRIES, 0x1_0000).expect("ring");

        let images = [
            Range { addr: 0x2200_0000, size: 0x7f_0000 },
            Range { addr: 0x4200_0000, size: 0x7f_0000 },
            Range { addr: 0x2200_0000, size: 0x7f_0000 },
        ];
        let mut upload = Upload {
            probe: Probe {
                dma: ManuallyDrop::new(dma),
                channel,
                userd,
                backing: ProbeBacking::Desktop {
                    _tables: Dma::new(tables_slice, 0x2002_0000),
                    _instance: Dma::new(instance_slice, 0x2000_0000),
                },
                vas,
                copy_fence_token: FENCE_TOKEN,
                terminal_fence_token: TERMINAL_FENCE_TOKEN,
                ring,
                bounce: None,
                nonblocking_irq: false,
                published: 0,
            },
            staging: Dma::new(staging_slice, 0x3000_0000),
            images,
            count: 2,
            sequence: 0,
            in_flight: [None; STRIP_SLOTS],
            next_slot: 0,
            early_completions: 0,
            ready: true,
            cpu_cycles: 0,
            wait_cycles: 0,
        };

        let mut io = SimMmio { doorbells: 0 };
        let mut clock = SimClock {
            fence_page: fence_page_ptr,
            userd_page: userd_page_ptr,
            pending: VecDeque::new(),
            completed: Vec::new(),
            get: 0,
            delays: 0,
        };

        let pixels_per_strip = STRIP_BYTES / 4;
        let strip_pixels = |tag: u32| -> Vec<u32> { vec![tag & 0x00ff_ffff; pixels_per_strip] };

        // 1. Enqueue 3 strips: all 3 overlap without waiting for any fence.
        for s in 0..3u32 {
            let px = strip_pixels(0x0010_0000 + s);
            unsafe {
                upload.enqueue(&mut io, &mut clock, images[0].addr, u64::from(s) * STRIP_BYTES as u64, &px)
            }.expect("enqueue initial strip");
            clock.pending.push_back((s as usize, 2 * s + 1, 2 * s + 2));
        }
        assert_eq!(clock.delays, 0);
        assert_eq!(io.doorbells, 3);
        assert_eq!(upload.in_flight, [Some((1, 2)), Some((3, 4)), Some((5, 6))]);
        assert_eq!(upload.next_slot, 0);
        assert_eq!(upload.probe.userd.snapshot_indices(&mut io), Ok((0, 3)));

        // Verify distinct staging contents and distinct GPFIFO push slot addresses.
        for s in 0..3usize {
            let expected_word = (0xff10_0000u32 + s as u32).to_le_bytes();
            let range = slot_staging_range(s);
            assert_eq!(&upload.staging.cpu[range.start..range.start + 4], &expected_word);
            assert_eq!(&upload.staging.cpu[range.end - 4..range.end], &expected_word);
            let entry = upload.probe.dma.ring_entry_at(s as u32);
            // GPFIFO entry encodes bits [39:2] of push VA in bits [39:2] (low bits [1:0] are flags).
            let entry_va = entry & 0x0000_00ff_ffff_fffc;
            assert_eq!(entry_va, push_base_va + slot_push_offset(s) as u64);
        }

        // 2. Enqueue strip 3: reclaims slot 0 (1, 2) while slots 1 & 2 stay in flight.
        let px3 = strip_pixels(0x0020_0003);
        unsafe {
            upload.enqueue(&mut io, &mut clock, images[0].addr, 3 * STRIP_BYTES as u64, &px3)
        }.expect("enqueue strip 3");
        clock.pending.push_back((0, 7, 8));
        assert_eq!(clock.delays, 1);
        assert_eq!(upload.in_flight, [Some((7, 8)), Some((3, 4)), Some((5, 6))]);
        assert_eq!(upload.next_slot, 1);
        assert_eq!(upload.probe.userd.snapshot_indices(&mut io), Ok((1, 4)));

        // 3. Enqueue strip 4: reclaims slot 1 (3, 4) while slots 2 & 0 stay in flight.
        let px4 = strip_pixels(0x0020_0004);
        unsafe {
            upload.enqueue(&mut io, &mut clock, images[0].addr, 4 * STRIP_BYTES as u64, &px4)
        }.expect("enqueue strip 4");
        clock.pending.push_back((1, 9, 10));
        assert_eq!(clock.delays, 2);
        assert_eq!(upload.in_flight, [Some((7, 8)), Some((9, 10)), Some((5, 6))]);
        assert_eq!(upload.next_slot, 2);
        assert_eq!(upload.probe.userd.snapshot_indices(&mut io), Ok((2, 5)));

        // 4. Flush: drains slots 2 (5,6), 0 (7,8), 1 (9,10) in exact submission order.
        unsafe { upload.flush(&mut io, &mut clock) }.expect("flush remaining strips");
        assert_eq!(upload.in_flight, [None, None, None]);
        assert_eq!(upload.probe.userd.snapshot_indices(&mut io), Ok((5, 5)));
        assert_eq!(clock.completed, vec![
            (0, 1, 2), (1, 3, 4), (2, 5, 6), (0, 7, 8), (1, 9, 10),
        ]);

        // 5. Synchronous write() enqueues into slot 2 and flushes immediately.
        let px5 = strip_pixels(0x0030_0005);
        clock.pending.push_back((2, 11, 12));
        unsafe {
            upload.write(&mut io, &mut clock, images[0].addr, 5 * STRIP_BYTES as u64, &px5)
        }.expect("synchronous write");
        assert_eq!(upload.in_flight, [None, None, None]);
        assert_eq!(upload.next_slot, 0);
        assert_eq!(upload.probe.userd.snapshot_indices(&mut io), Ok((6, 6)));
        assert_eq!(upload.terminal_token(), 12);
        assert_eq!(clock.completed.last(), Some(&(2, 11, 12)));
    }
}
