// SPDX-License-Identifier: GPL-3.0-only
//! SexOS SASOS real-time audio primitives (`#![no_std]`, zero heap allocation).
//!
//! Designed directly around SexOS's non-POSIX single-address-space microkernel:
//! - [`SasosDmaRing`]: cache-line-aligned lock-free SPSC hardware DMA ring buffer
//!   targeting 16-sample (333 µs) and 32-sample (667 µs) live quanta at 48 kHz,
//!   paired with a [`Doorbell`] abstraction matching `sexbell`'s Dekker wake
//!   protocol (`sex_pdx::pdx_call(SLOT_BELL, OP_PLAY, ...)`).
//! - [`L1FusedBlock`]: 64-byte-aligned stereo scratch block (32 frames = 256 B,
//!   4 cache lines) that keeps `Instrument -> FX1 -> FX2 -> ... -> BusAccum`
//!   100% resident in L1d cache with zero intermediate RAM round-trips.
//! - [`SasosBusSlice`]: zero-copy, capability-scoped stereo slice view for
//!   passing multitrack buses and sidechain feeds across the global SASOS
//!   virtual address space with zero `memcpy`.

use core::cell::UnsafeCell;
use core::sync::atomic::{fence, AtomicBool, AtomicU64, AtomicUsize, Ordering};

use crate::Frame;

/// Standard SexOS / `sexbell` hardware audio sample rate (48 kHz).
pub const SAMPLE_RATE_48K: u32 = 48_000;
/// Ultra-low-latency live quantum: 16 stereo frames = 333 µs at 48 kHz.
pub const QUANTUM_16: usize = 16;
/// Standard sub-millisecond live quantum: 32 stereo frames = 667 µs at 48 kHz.
pub const QUANTUM_32: usize = 32;

/// Computes the duration of a quantum in microseconds (rounded down).
#[inline]
pub const fn quantum_duration_us(frames: usize, sample_rate_hz: u32) -> u64 {
    if sample_rate_hz == 0 {
        return 0;
    }
    ((frames as u64) * 1_000_000) / (sample_rate_hz as u64)
}

/// Doorbell abstraction for waking SexOS's `sexbell` audio server (Domain 10)
/// or an HDA/USB-Audio hardware stream when a DMA ring transitions from idle
/// to active.
///
/// On SexOS, implementations invoke `sex_pdx::pdx_call(SLOT_BELL, OP_PLAY, 0, 0, 0)`
/// only when the consumer has armed its `wake_armed` flag (matching `sex-app`'s
/// lock-free Dekker wake protocol so steady-state audio never traps into the kernel).
pub trait Doorbell {
    fn ring(&self);
}

/// Zero-cost doorbell that performs no notification (e.g., polling or offline render).
#[derive(Clone, Copy, Debug, Default)]
pub struct NoopDoorbell;

impl Doorbell for NoopDoorbell {
    #[inline(always)]
    fn ring(&self) {}
}

/// Lock-free counting doorbell for tests, diagnostics, and telemetry.
#[derive(Debug, Default)]
pub struct AtomicDoorbell {
    rings: AtomicU64,
}

impl AtomicDoorbell {
    pub const fn new() -> Self {
        Self {
            rings: AtomicU64::new(0),
        }
    }

    #[inline]
    pub fn count(&self) -> u64 {
        self.rings.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn reset(&self) {
        self.rings.store(0, Ordering::Relaxed);
    }
}

impl Doorbell for AtomicDoorbell {
    #[inline]
    fn ring(&self) {
        self.rings.fetch_add(1, Ordering::Release);
    }
}

/// Closure-backed doorbell for binding directly to `sex_pdx::pdx_call` without
/// pulling SexOS kernel crates into portable `moan-core` builds.
pub struct FnDoorbell<F: Fn()>(pub F);

impl<F: Fn()> Doorbell for FnDoorbell<F> {
    #[inline]
    fn ring(&self) {
        (self.0)();
    }
}

/// Cache-line-padded atomic cursor to eliminate false sharing between the
/// producer (Moan RT DSP core) and consumer (`sexbell` / HDA DMA core).
#[repr(C, align(64))]
struct CacheAlignedCursor {
    value: AtomicUsize,
}

impl CacheAlignedCursor {
    const fn new() -> Self {
        Self {
            value: AtomicUsize::new(0),
        }
    }
}

/// Cache-line-aligned, lock-free, single-producer / single-consumer (SPSC)
/// zero-copy DMA audio ring buffer for SexOS's single address space.
///
/// `FRAMES` must be a power of two and at least 16 (verified at compile time).
/// Typical live configurations:
/// - `SasosDmaRing<64>` for 16-sample quanta (4 periods = 1.33 ms total ring)
/// - `SasosDmaRing<128>` for 32-sample quanta (4 periods = 2.67 ms total ring)
///
/// Memory ordering:
/// - Producer writes sample frames into `frames`, then publishes `written` with
///   `Ordering::Release`.
/// - Consumer loads `written` with `Ordering::Acquire`, reads frames, then
///   publishes `taken` with `Ordering::Release`.
/// - Doorbell wakeup uses a `SeqCst` Dekker fence between `written` and
///   `wake_armed`, mirroring `sex-app/src/sound.rs::ring_doorbell`.
#[repr(C, align(64))]
pub struct SasosDmaRing<const FRAMES: usize> {
    written: CacheAlignedCursor,
    taken: CacheAlignedCursor,
    wake_armed: AtomicBool,
    xruns: AtomicU64,
    frames: [UnsafeCell<[f32; 2]>; FRAMES],
}

// SAFETY: `SasosDmaRing` enforces a strict SPSC contract where producer and
// consumer never concurrently access the same slot: producer only mutates
// slots in `[written, taken + FRAMES)` and consumer only reads slots in
// `[taken, written)`, synchronized by `Release`/`Acquire` cursors.
unsafe impl<const FRAMES: usize> Sync for SasosDmaRing<FRAMES> {}

impl<const FRAMES: usize> SasosDmaRing<FRAMES> {
    const VALID_SIZE: () = assert!(
        FRAMES >= 16 && FRAMES.is_power_of_two(),
        "SasosDmaRing FRAMES must be a power of two >= 16"
    );

    /// Creates an empty DMA ring suitable for static placement in a BOOT-granted
    /// SexOS DMA region (`sex_pdx::dma_pool::DmaRegionPool`).
    pub const fn new() -> Self {
        let () = Self::VALID_SIZE;
        Self {
            written: CacheAlignedCursor::new(),
            taken: CacheAlignedCursor::new(),
            wake_armed: AtomicBool::new(false),
            xruns: AtomicU64::new(0),
            frames: [const { UnsafeCell::new([0.0, 0.0]) }; FRAMES],
        }
    }

    /// Ring capacity in stereo frames.
    #[inline]
    pub const fn capacity(&self) -> usize {
        FRAMES
    }

    /// Number of stereo frames currently queued for the consumer.
    #[inline]
    pub fn available_read(&self) -> usize {
        let w = self.written.value.load(Ordering::Acquire);
        let r = self.taken.value.load(Ordering::Relaxed);
        w.wrapping_sub(r).min(FRAMES)
    }

    /// Number of free stereo frame slots available for the producer.
    #[inline]
    pub fn available_write(&self) -> usize {
        let w = self.written.value.load(Ordering::Relaxed);
        let r = self.taken.value.load(Ordering::Acquire);
        FRAMES.saturating_sub(w.wrapping_sub(r))
    }

    /// Total underruns + overruns recorded since creation or last [`Self::reset`].
    #[inline]
    pub fn xrun_count(&self) -> u64 {
        self.xruns.load(Ordering::Relaxed)
    }

    /// Consumer arms wakeup before sleeping on `PDX_WAIT_SELF` / HDA IRQ.
    #[inline]
    pub fn arm_wake(&self) {
        self.wake_armed.store(true, Ordering::SeqCst);
    }

    /// Consumer disarms wakeup upon resuming.
    #[inline]
    pub fn disarm_wake(&self) {
        self.wake_armed.store(false, Ordering::Release);
    }

    /// Returns true if the consumer has requested a doorbell wake.
    #[inline]
    pub fn is_wake_armed(&self) -> bool {
        self.wake_armed.load(Ordering::Acquire)
    }

    /// Resets cursors, wake state, and xrun counter. Call only when audio is stopped.
    pub fn reset(&self) {
        self.written.value.store(0, Ordering::Release);
        self.taken.value.store(0, Ordering::Release);
        self.wake_armed.store(false, Ordering::Release);
        self.xruns.store(0, Ordering::Release);
    }

    /// Producer: writes a stereo quantum (`left`, `right`) directly into the
    /// lock-free DMA ring and rings `doorbell` if the consumer is sleeping.
    ///
    /// Returns the number of frames written. If the ring cannot fit the entire
    /// slice, increments the xrun counter (overrun).
    pub fn write_quantum<D: Doorbell>(
        &self,
        left: &[f32],
        right: &[f32],
        doorbell: &D,
    ) -> usize {
        let requested = left.len().min(right.len());
        if requested == 0 {
            return 0;
        }

        let w = self.written.value.load(Ordering::Relaxed);
        let r = self.taken.value.load(Ordering::Acquire);
        let free = FRAMES.saturating_sub(w.wrapping_sub(r));
        let to_write = requested.min(free);

        if to_write < requested {
            self.xruns.fetch_add(1, Ordering::Relaxed);
        }

        let mask = FRAMES - 1;
        for i in 0..to_write {
            let slot = (w.wrapping_add(i)) & mask;
            // SAFETY: `slot` is within the producer-owned window `[w, r + FRAMES)`.
            unsafe {
                *self.frames[slot].get() = [left[i], right[i]];
            }
        }

        if to_write > 0 {
            self.written
                .value
                .store(w.wrapping_add(to_write), Ordering::Release);
            // Dekker fence: publish `written` before checking `wake_armed`.
            fence(Ordering::SeqCst);
            if self.wake_armed.swap(false, Ordering::AcqRel) {
                doorbell.ring();
            }
        }

        to_write
    }

    /// Producer convenience: writes an [`L1FusedBlock`] directly into the DMA ring.
    #[inline]
    pub fn write_block<const N: usize, D: Doorbell>(
        &self,
        block: &L1FusedBlock<N>,
        doorbell: &D,
    ) -> usize {
        self.write_quantum(&block.left, &block.right, doorbell)
    }

    /// Consumer: reads up to `out_left.len().min(out_right.len())` stereo frames
    /// from the DMA ring. Any shortfall is zero-filled and recorded as an xrun
    /// (underrun) so the DAC never plays stale garbage.
    pub fn read_quantum(&self, out_left: &mut [f32], out_right: &mut [f32]) -> usize {
        let requested = out_left.len().min(out_right.len());
        if requested == 0 {
            return 0;
        }

        let r = self.taken.value.load(Ordering::Relaxed);
        let w = self.written.value.load(Ordering::Acquire);
        let avail = w.wrapping_sub(r).min(FRAMES);
        let to_read = requested.min(avail);

        let mask = FRAMES - 1;
        for i in 0..to_read {
            let slot = (r.wrapping_add(i)) & mask;
            // SAFETY: `slot` is within the consumer-owned window `[r, w)`.
            let [l, rr] = unsafe { *self.frames[slot].get() };
            out_left[i] = l;
            out_right[i] = rr;
        }

        if to_read < requested {
            for i in to_read..requested {
                out_left[i] = 0.0;
                out_right[i] = 0.0;
            }
            self.xruns.fetch_add(1, Ordering::Relaxed);
        }

        if to_read > 0 {
            self.taken
                .value
                .store(r.wrapping_add(to_read), Ordering::Release);
        }

        to_read
    }

    /// Consumer: drains directly into `sexbell`'s `FORMAT_48K_S16_STEREO`
    /// (`moan_core::Frame = [i16; 2]`) HDA DMA period buffer with hard-clip
    /// saturation and zero intermediate allocations.
    pub fn read_quantum_i16(&self, out: &mut [Frame]) -> usize {
        let requested = out.len();
        if requested == 0 {
            return 0;
        }

        let r = self.taken.value.load(Ordering::Relaxed);
        let w = self.written.value.load(Ordering::Acquire);
        let avail = w.wrapping_sub(r).min(FRAMES);
        let to_read = requested.min(avail);

        let mask = FRAMES - 1;
        for (i, dst) in out.iter_mut().take(to_read).enumerate() {
            let slot = (r.wrapping_add(i)) & mask;
            // SAFETY: `slot` is within the consumer-owned window `[r, w)`.
            let [l, rr] = unsafe { *self.frames[slot].get() };
            *dst = [f32_to_i16(l), f32_to_i16(rr)];
        }

        if to_read < requested {
            for dst in &mut out[to_read..] {
                *dst = [0, 0];
            }
            self.xruns.fetch_add(1, Ordering::Relaxed);
        }

        if to_read > 0 {
            self.taken
                .value
                .store(r.wrapping_add(to_read), Ordering::Release);
        }

        to_read
    }
}

impl<const FRAMES: usize> Default for SasosDmaRing<FRAMES> {
    fn default() -> Self {
        Self::new()
    }
}

#[inline(always)]
fn f32_to_i16(sample: f32) -> i16 {
    let clamped = sample.clamp(-1.0, 1.0);
    if clamped >= 1.0 {
        i16::MAX
    } else if clamped <= -1.0 {
        i16::MIN
    } else {
        (clamped * 32767.0) as i16
    }
}

/// 64-byte-aligned L1d-resident stereo scratch block.
///
/// At `N = 32` (`L1Block32`), the entire block occupies `32 * 4 * 2 = 256` bytes
/// (4 cache lines, < 0.8% of a 32 KiB L1d cache), enabling an entire channel
/// strip (`Instrument -> FX1 -> FX2 -> ... -> BusAccum`) to execute in-place
/// with zero heap allocations and zero DRAM round-trips.
#[repr(C, align(64))]
#[derive(Clone, Debug)]
pub struct L1FusedBlock<const N: usize> {
    pub left: [f32; N],
    pub right: [f32; N],
}

/// 32-frame (256-byte, 4-cache-line) L1d fused stereo block.
pub type L1Block32 = L1FusedBlock<QUANTUM_32>;
/// 16-frame (128-byte, 2-cache-line) L1d fused stereo block.
pub type L1Block16 = L1FusedBlock<QUANTUM_16>;

impl<const N: usize> L1FusedBlock<N> {
    /// Creates a zeroed L1-aligned stereo block on the stack.
    pub const fn new() -> Self {
        Self {
            left: [0.0; N],
            right: [0.0; N],
        }
    }

    /// Zeroes both channels in-place.
    #[inline]
    pub fn clear(&mut self) {
        self.left = [0.0; N];
        self.right = [0.0; N];
    }

    /// Returns mutable references to the left and right channel arrays.
    #[inline]
    pub fn as_mut_slices(&mut self) -> (&mut [f32; N], &mut [f32; N]) {
        (&mut self.left, &mut self.right)
    }

    /// Borrows this block as a zero-copy capability-scoped [`SasosBusSlice`].
    #[inline]
    pub fn as_bus_slice(&self, cap_token: u64, pku_key: u8) -> Option<SasosBusSlice<'_>> {
        SasosBusSlice::new(&self.left, &self.right, cap_token, pku_key)
    }

    /// Fuses `Instrument -> FX1 -> FX2 -> ...` completely in-place inside L1d.
    #[inline]
    pub fn fuse_chain<Gen, Fx>(&mut self, generator: Gen, fx_chain: &mut [Fx])
    where
        Gen: FnOnce(&mut [f32; N], &mut [f32; N]),
        Fx: FnMut(&mut [f32; N], &mut [f32; N]),
    {
        generator(&mut self.left, &mut self.right);
        for fx in fx_chain.iter_mut() {
            fx(&mut self.left, &mut self.right);
        }
    }

    /// Accumulates this L1 block into a destination stereo mix bus with `gain`.
    #[inline]
    pub fn accumulate_into(&self, bus_left: &mut [f32], bus_right: &mut [f32], gain: f32) {
        let len = N.min(bus_left.len()).min(bus_right.len());
        for i in 0..len {
            bus_left[i] += self.left[i] * gain;
            bus_right[i] += self.right[i] * gain;
        }
    }

    /// Runs `Instrument -> FX1 -> FX2 -> ... -> BusAccum` in one L1d-hot pass
    /// without ever touching an intermediate heap buffer.
    #[inline]
    pub fn fuse_chain_and_accumulate<Gen, Fx>(
        &mut self,
        generator: Gen,
        fx_chain: &mut [Fx],
        bus_left: &mut [f32],
        bus_right: &mut [f32],
        gain: f32,
    ) where
        Gen: FnOnce(&mut [f32; N], &mut [f32; N]),
        Fx: FnMut(&mut [f32; N], &mut [f32; N]),
    {
        self.fuse_chain(generator, fx_chain);
        self.accumulate_into(bus_left, bus_right, gain);
    }
}

impl<const N: usize> Default for L1FusedBlock<N> {
    fn default() -> Self {
        Self::new()
    }
}

/// Zero-copy, capability-scoped read-only stereo slice view across SexOS's
/// global single virtual address space (`GLOBAL_VAS`).
///
/// Because every SexOS protection domain shares a single page-table root,
/// multitrack buses and sidechain feeds can be passed by reference together
/// with their capability token (`cap_token`) and hardware PKU key (`pku_key`)
/// without any `memcpy`, pipe serialization, or page-table remapping.
#[derive(Clone, Copy, Debug)]
pub struct SasosBusSlice<'a> {
    left: &'a [f32],
    right: &'a [f32],
    cap_token: u64,
    pku_key: u8,
}

impl<'a> SasosBusSlice<'a> {
    /// Constructs a validated zero-copy bus view.
    ///
    /// Returns `None` if `left.len() != right.len()` or `pku_key > 15`
    /// (x86_64 PKU supports 16 protection keys, `0..=15`).
    #[inline]
    pub const fn new(
        left: &'a [f32],
        right: &'a [f32],
        cap_token: u64,
        pku_key: u8,
    ) -> Option<Self> {
        if left.len() != right.len() || pku_key > 15 {
            return None;
        }
        Some(Self {
            left,
            right,
            cap_token,
            pku_key,
        })
    }

    #[inline]
    pub const fn len(&self) -> usize {
        self.left.len()
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.left.is_empty()
    }

    #[inline]
    pub const fn left(&self) -> &'a [f32] {
        self.left
    }

    #[inline]
    pub const fn right(&self) -> &'a [f32] {
        self.right
    }

    /// SexOS capability slot / badge authorizing read access to this bus.
    #[inline]
    pub const fn cap_token(&self) -> u64 {
        self.cap_token
    }

    /// x86_64 PKU key (`0..=15`) tagging the backing pages of this bus.
    #[inline]
    pub const fn pku_key(&self) -> u8 {
        self.pku_key
    }

    /// Zero-copy subslice narrowing that preserves capability authority and PKU key.
    #[inline]
    pub fn subslice(&self, start: usize, len: usize) -> Option<Self> {
        let end = start.checked_add(len)?;
        if end > self.left.len() {
            return None;
        }
        Some(Self {
            left: &self.left[start..end],
            right: &self.right[start..end],
            cap_token: self.cap_token,
            pku_key: self.pku_key,
        })
    }

    /// Computes stereo peak magnitude directly on the zero-copy view (for UiIR meters).
    #[inline]
    pub fn peak_abs(&self) -> (f32, f32) {
        let mut pl = 0.0f32;
        let mut pr = 0.0f32;
        for (&l, &r) in self.left.iter().zip(self.right.iter()) {
            let al = l.abs();
            let ar = r.abs();
            if al > pl {
                pl = al;
            }
            if ar > pr {
                pr = ar;
            }
        }
        (pl, pr)
    }

    /// Sums this bus view into a destination stereo bus with `gain`.
    #[inline]
    pub fn mix_into(&self, dst_left: &mut [f32], dst_right: &mut [f32], gain: f32) {
        let len = self.len().min(dst_left.len()).min(dst_right.len());
        for i in 0..len {
            dst_left[i] += self.left[i] * gain;
            dst_right[i] += self.right[i] * gain;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::{align_of, size_of};

    #[test]
    fn alignment_and_l1_footprint() {
        assert_eq!(align_of::<SasosDmaRing<128>>(), 64);
        assert_eq!(align_of::<L1Block32>(), 64);
        assert_eq!(size_of::<L1Block32>(), 256);
        assert_eq!(size_of::<L1Block16>(), 128);
        assert_eq!(quantum_duration_us(QUANTUM_16, SAMPLE_RATE_48K), 333);
        assert_eq!(quantum_duration_us(QUANTUM_32, SAMPLE_RATE_48K), 666);
    }

    #[test]
    fn dma_ring_wraparound_and_doorbell() {
        let ring = SasosDmaRing::<64>::new();
        let bell = AtomicDoorbell::new();

        // Arm wake once; first write should ring the doorbell, second should not.
        ring.arm_wake();
        assert!(ring.is_wake_armed());

        let mut block = L1Block32::new();
        for i in 0..QUANTUM_32 {
            block.left[i] = i as f32 * 0.01;
            block.right[i] = -(i as f32) * 0.01;
        }

        assert_eq!(ring.write_block(&block, &bell), 32);
        assert_eq!(bell.count(), 1);
        assert!(!ring.is_wake_armed());

        // Write a second 32-frame block (ring is now full: 64/64).
        assert_eq!(ring.write_block(&block, &bell), 32);
        assert_eq!(bell.count(), 1);
        assert_eq!(ring.available_read(), 64);
        assert_eq!(ring.available_write(), 0);
        assert_eq!(ring.xrun_count(), 0);

        // Third write overflows -> 0 frames written, xrun increments.
        assert_eq!(ring.write_block(&block, &bell), 0);
        assert_eq!(ring.xrun_count(), 1);

        // Drain 32 frames, then write 32 frames to exercise index wraparound.
        let mut out_l = [0.0f32; 32];
        let mut out_r = [0.0f32; 32];
        assert_eq!(ring.read_quantum(&mut out_l, &mut out_r), 32);
        assert!((out_l[15] - 0.15).abs() < 1e-6);
        assert!((out_r[15] + 0.15).abs() < 1e-6);

        assert_eq!(ring.write_block(&block, &bell), 32);
        assert_eq!(ring.available_read(), 64);

        // Drain remaining 64 frames as i16 HDA frames.
        let mut hda_buf = [[0i16; 2]; 64];
        assert_eq!(ring.read_quantum_i16(&mut hda_buf), 64);
        assert_eq!(ring.available_read(), 0);
        assert!(hda_buf[31][0] > 9000);
        assert!(hda_buf[31][1] < -9000);

        // Reading when empty zero-fills and counts an underrun.
        out_l[0] = 1.0;
        assert_eq!(ring.read_quantum(&mut out_l, &mut out_r), 0);
        assert_eq!(out_l[0], 0.0);
        assert_eq!(ring.xrun_count(), 2);
    }

    #[test]
    fn l1_fused_chain_and_bus_accumulation() {
        let mut scratch = L1Block32::new();
        let mut bus_l = [0.5f32; 32];
        let mut bus_r = [-0.5f32; 32];

        let mut fx: [fn(&mut [f32; 32], &mut [f32; 32]); 2] = [
            |l, r| {
                for i in 0..32 {
                    l[i] *= 2.0;
                    r[i] *= 2.0;
                }
            },
            |l, r| {
                for i in 0..32 {
                    l[i] += 0.25;
                    r[i] -= 0.25;
                }
            },
        ];

        scratch.fuse_chain_and_accumulate(
            |l, r| {
                for i in 0..32 {
                    l[i] = 0.25;
                    r[i] = -0.25;
                }
            },
            &mut fx,
            &mut bus_l,
            &mut bus_r,
            0.5,
        );

        // Gen(0.25) -> FX1(*2 = 0.5) -> FX2(+0.25 = 0.75) -> Bus(0.5 + 0.75*0.5 = 0.875)
        assert!((scratch.left[0] - 0.75).abs() < 1e-6);
        assert!((scratch.right[0] + 0.75).abs() < 1e-6);
        assert!((bus_l[0] - 0.875).abs() < 1e-6);
        assert!((bus_r[0] + 0.875).abs() < 1e-6);
    }

    #[test]
    fn zero_copy_bus_slice_and_subslice() {
        let left = [0.1f32, -0.8, 0.3, 0.2];
        let right = [0.2f32, 0.4, -0.9, 0.1];

        // Invalid PKU key (> 15) rejected.
        assert!(SasosBusSlice::new(&left, &right, 42, 16).is_none());
        // Mismatched lengths rejected.
        assert!(SasosBusSlice::new(&left[..3], &right, 42, 5).is_none());

        let bus = SasosBusSlice::new(&left, &right, 0xCAFE, 5).unwrap();
        assert_eq!(bus.cap_token(), 0xCAFE);
        assert_eq!(bus.pku_key(), 5);
        assert_eq!(bus.peak_abs(), (0.8, 0.9));

        let sub = bus.subslice(1, 2).unwrap();
        assert_eq!(sub.len(), 2);
        assert_eq!(sub.left().as_ptr(), unsafe { left.as_ptr().add(1) });
        assert_eq!(sub.cap_token(), 0xCAFE);
        assert_eq!(sub.pku_key(), 5);

        let mut dst_l = [0.0f32; 2];
        let mut dst_r = [0.0f32; 2];
        sub.mix_into(&mut dst_l, &mut dst_r, 0.5);
        assert!((dst_l[0] + 0.4).abs() < 1e-6);
        assert!((dst_r[1] + 0.45).abs() < 1e-6);
    }
}
