// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! One retained CE channel. Each 64-row upload owns its staging and command
//! pages until GP_GET, the C7B5 copy semaphore and terminal semaphore agree.
use super::*;
use crate::{gr_vm::{self, MappedExtent}, layout::Range, pte::{Access, Aperture}};

pub const STRIP_BYTES: usize = 1920 * 64 * 4;
const VISIBLE_BYTES: u64 = 1920 * 1080 * 4;
const SOURCE: u64 = 0x00800000;
const DESTINATIONS: [u64; 3] = [0x01000000, 0x02000000, 0x03000000];
const CONTROL: u64 = 0x00400000;

pub struct Upload<'a> {
    probe: Probe<'a>,
    staging: Dma<'a>,
    images: [Range; 3],
    count: usize,
    sequence: u32,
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
    let (staging, tail) = carve(tail, STRIP_BYTES)?;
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
        to_span(push), MappedExtent { gpu_va: SOURCE, backing: staging.bus..staging.bus + STRIP_BYTES as u64,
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
    Ok(Upload { probe: prepared.probe, staging, images, count, sequence: 0, early_completions: 0,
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
    /// # Safety
    /// The addressed image must be the retired back owned by DisplayVram.
    /// Any failure permanently parks the retained channel and display pair.
    pub(crate) unsafe fn write(&mut self, io: &mut impl Mmio, clock: &mut impl Clock,
        address: u64, offset: u64, pixels: &[u32]) -> Result<(), Error> {
        if !self.ready { return Err(Error::Gsp("CE2 desktop uploader faulted")); }
        let bytes = core::mem::size_of_val(pixels);
        let dest = strip_destination(&self.images[..self.count], address, offset, bytes)?;
        let copy = self.sequence.checked_add(1).ok_or(Error::Gsp("CE2 fence exhausted"))?;
        let terminal = copy.checked_add(1).ok_or(Error::Gsp("CE2 fence exhausted"))?;
        self.ready = false;
        let probe = &mut self.probe;
        if !probe.userd.upload_consumed(io, probe.ring.put())? {
            return Err(Error::Gsp("CE2 upload ring not drained"));
        }
        let filling = tsc();
        for (word, &pixel) in self.staging.cpu[..bytes].chunks_exact_mut(4).zip(pixels) {
            word.copy_from_slice(&(pixel | 0xff000000).to_le_bytes());
        }
        let filled = tsc();
        self.cpu_cycles += filled.wrapping_sub(filling);
        let fence_addr = probe.dma.page_va(Page::Fence);
        let mut packet = [0u32; 30];
        push::Push::new(&mut packet[..2]).inc(push::SUBC_COPY, push::method::SET_OBJECT,
            &[push::AMPERE_DMA_COPY_B]).map_err(|_| Error::Gsp("CE2 object packet invalid"))?;
        let methods = push::copy_linear(SOURCE, dest, bytes as u32, fence_addr, copy)
            .ok_or(Error::Gsp("CE2 desktop copy packet invalid"))?;
        let end = 2 + methods.len();
        packet[2..end].copy_from_slice(&methods);
        let release = push::copy_terminal_sys_fence_irq(fence_addr + 4, terminal, false)
            .ok_or(Error::Gsp("CE2 desktop fence invalid"))?;
        let words = end + release.len();
        packet[end..words].copy_from_slice(&release);
        let push_addr = probe.dma.page_va(Page::Push);
        let push_page = unsafe { probe.dma.page_mut(Page::Push) };
        for (slot, word) in push_page.chunks_exact_mut(4).zip(&packet[..words]) {
            slot.copy_from_slice(&word.to_le_bytes());
        }
        let ring_page = unsafe { probe.dma.page_mut(Page::Ring) };
        let mut port = Port { io, userd: &mut probe.userd, ring_page, put: 0, error: None };
        probe.ring.submit_push(&mut port, push_addr, words as u32)
            .map_err(|_| port.error.unwrap_or(Error::Gsp("CE2 desktop submit rejected")))?;
        for delay_us in fence_poll_delays_us() {
            if unsafe { probe.dma.terminal_fence_reached(terminal) }
                && probe.dma.fence_words() == (copy, terminal)
                && probe.userd.upload_consumed(io, probe.ring.put())? {
                clock.checkpoint()?;
                // The 75-us delay follows the extra check at +25 us.
                if delay_us == 75 { self.early_completions += 1; }
                self.wait_cycles += tsc().wrapping_sub(filled);
                self.sequence = terminal;
                self.ready = true;
                return Ok(());
            }
            clock.delay_us(delay_us);
        }
        Err(Error::Gsp("CE2 desktop upload fence timeout"))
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
    use super::*;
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
}
