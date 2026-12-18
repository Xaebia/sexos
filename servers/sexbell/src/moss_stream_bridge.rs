// SPDX-License-Identifier: GPL-3.0-only
//! Zero-copy, zero-heap, lock-free MOSS-TTS streaming audio bridge for SexBell.
//!
//! Bridges `MOSS-TTS-v1.5` (24 kHz mono CAT-v1), `MOSS-TTS-Local-v1.5`
//! (48 kHz stereo CAT-v2), and 0 ms speculative `sex-voice` Klatt previews
//! directly into SexBell's 64-frame (`1.33 ms` at 48 kHz) real-time DSP consumer:
//! - Pure `#![no_std]`, zero-heap, zero-float (`i16`/`i32`/`i64` Q15 fixed-point).
//! - 64-byte cache-line-aligned SPSC ring indices (`head`/`tail`) eliminating
//!   false sharing between GPU/voice producer and SexBell DSP consumer.
//! - Zero-float Q15 linear 2x upsampling + mono-to-stereo duplication for
//!   24 kHz mono streams (`Pcm24kMono` and `Klatt24kMonoPreview`).
//! - Click-free 64-sample Q15 linear crossfade when handing off from 0 ms
//!   `Klatt24kMonoPreview` to the first arriving GPU neural frame.
//! - Click-free 64-sample Q15 linear fade-out ramp before draining on mid-utterance
//!   cancellation.
//!
//! Compiles both inside `servers/sexbell` (`#![no_std]`) and standalone on the
//! host via `rustc --edition=2021 --test`.

use core::cell::UnsafeCell;
use core::sync::atomic::{AtomicBool, AtomicI16, AtomicU64, AtomicUsize, Ordering};

/// Unity gain in Q15 fixed-point (`1 << 15 = 32_768`).
pub const Q15_ONE: i32 = 32_768;
/// Fractional bit shift for Q15 fixed-point arithmetic.
pub const Q15_SHIFT: u32 = 15;
/// Half-LSB rounding bias for Q15 arithmetic.
const Q15_HALF: i64 = (Q15_ONE as i64) / 2;

/// Output sample rate of SexBell's master mixer (48 kHz).
pub const OUTPUT_SAMPLE_RATE_HZ: u32 = 48_000;
/// Input sample rate of 24 kHz mono MOSS-TTS / Klatt streams.
pub const INPUT_24K_SAMPLE_RATE_HZ: u32 = 24_000;

/// MOSS-TTS codec frame duration in milliseconds (12.5 Hz = 80 ms).
pub const MOSS_CODEC_FRAME_MS: u32 = 80;
/// Samples per 80 ms 12.5 Hz frame for `MOSS-TTS-v1.5` 8B CAT-v1 (24 kHz mono).
pub const MOSS_24K_MONO_FRAME_SAMPLES: usize = 1_920;
/// Stereo frames per 80 ms 12.5 Hz frame for `MOSS-TTS-Local-v1.5` CAT-v2 (48 kHz stereo).
pub const MOSS_48K_STEREO_FRAME_COUNT: usize = 3_840;
/// Interleaved `i16` samples per 80 ms 12.5 Hz frame for `MOSS-TTS-Local-v1.5` CAT-v2.
pub const MOSS_48K_STEREO_FRAME_SAMPLES: usize = MOSS_48K_STEREO_FRAME_COUNT * 2;

/// SexBell DSP block size in stereo frames (`64` frames ≈ `1.33 ms` at 48 kHz).
pub const DEFAULT_BLOCK_FRAMES: usize = 64;
/// Interleaved stereo `i16` sample count per 64-frame DSP block.
pub const DEFAULT_BLOCK_SAMPLES: usize = DEFAULT_BLOCK_FRAMES * 2;

/// Default power-of-two ring capacity in stereo 48 kHz frames (`8192` ≈ `170.67 ms`).
pub const DEFAULT_RING_FRAMES: usize = 8_192;

/// Crossfade length (in stereo frames) for preview-to-GPU neural handoff.
pub const CROSSFADE_FRAMES: usize = DEFAULT_BLOCK_FRAMES;
/// Fade-out length (in stereo frames) for click-free mid-utterance cancel.
pub const CANCEL_FADE_FRAMES: usize = DEFAULT_BLOCK_FRAMES;

/// Q15 step per sample for a 64-sample linear ramp (`32768 / 64 = 512`).
const RAMP_64_STEP_Q15: i32 = Q15_ONE / (DEFAULT_BLOCK_FRAMES as i32);

/// Clamp an `i64` sample value cleanly into `i16` range without wraparound.
#[inline]
pub const fn clamp_i16(v: i64) -> i16 {
    if v > i16::MAX as i64 {
        i16::MAX
    } else if v < i16::MIN as i64 {
        i16::MIN
    } else {
        v as i16
    }
}

/// Multiply a signed S16 sample by a Q15 gain (`0..=32768`) with symmetric
/// half-LSB rounding and saturation to `i16`.
#[inline]
pub const fn mul_q15_i16(sample: i16, gain_q15: i32) -> i16 {
    let prod = (sample as i64) * (gain_q15 as i64);
    let rounded = if prod >= 0 {
        (prod + Q15_HALF) >> Q15_SHIFT
    } else {
        -((-prod + Q15_HALF) >> Q15_SHIFT)
    };
    clamp_i16(rounded)
}

/// Linearly crossfade two S16 samples using Q15 weight `w_new_q15` (`0..=32768`):
/// `old * (1 - w) + new * w`, with symmetric half-LSB rounding.
#[inline]
pub const fn crossfade_q15_i16(old: i16, new: i16, w_new_q15: i32) -> i16 {
    let w_new = if w_new_q15 < 0 {
        0
    } else if w_new_q15 > Q15_ONE {
        Q15_ONE
    } else {
        w_new_q15
    };
    let w_old = Q15_ONE - w_new;
    let acc = (old as i64) * (w_old as i64) + (new as i64) * (w_new as i64);
    let rounded = if acc >= 0 {
        (acc + Q15_HALF) >> Q15_SHIFT
    } else {
        -((-acc + Q15_HALF) >> Q15_SHIFT)
    };
    clamp_i16(rounded)
}

/// Zero-float Q15 2x linear midpoint between `prev` and `curr` 24 kHz samples.
#[inline]
pub const fn upsample_midpoint_q15(prev: i16, curr: i16) -> i16 {
    let sum = (prev as i32) + (curr as i32);
    if sum >= 0 {
        ((sum + 1) >> 1) as i16
    } else {
        -((-sum + 1) >> 1) as i16
    }
}

/// Incoming MOSS-TTS / `sex-voice` PCM stream format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum MossAudioFormat {
    /// `MOSS-TTS-v1.5` 8B CAT-v1: 24 kHz mono S16 PCM
    /// (`1920` samples per 80 ms 12.5 Hz frame).
    Pcm24kMono = 0,
    /// `MOSS-TTS-Local-v1.5` CAT-v2: 48 kHz interleaved stereo S16 PCM
    /// (`3840` stereo frames = `7680` `i16` samples per 80 ms 12.5 Hz frame).
    Pcm48kStereo = 1,
    /// 0 ms speculative Klatt formant preview from `sex-voice` (24 kHz mono S16 PCM).
    Klatt24kMonoPreview = 2,
}

impl MossAudioFormat {
    /// Decode from raw `u8` (returns `None` on unknown values).
    #[inline]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Pcm24kMono),
            1 => Some(Self::Pcm48kStereo),
            2 => Some(Self::Klatt24kMonoPreview),
            _ => None,
        }
    }

    /// Native sample rate in Hz.
    #[inline]
    pub const fn sample_rate_hz(self) -> u32 {
        match self {
            Self::Pcm24kMono | Self::Klatt24kMonoPreview => INPUT_24K_SAMPLE_RATE_HZ,
            Self::Pcm48kStereo => OUTPUT_SAMPLE_RATE_HZ,
        }
    }

    /// Native channel count (`1` for mono, `2` for stereo).
    #[inline]
    pub const fn channels(self) -> usize {
        match self {
            Self::Pcm24kMono | Self::Klatt24kMonoPreview => 1,
            Self::Pcm48kStereo => 2,
        }
    }

    /// Expected `i16` samples per 80 ms 12.5 Hz codec frame.
    #[inline]
    pub const fn samples_per_codec_frame(self) -> usize {
        match self {
            Self::Pcm24kMono | Self::Klatt24kMonoPreview => MOSS_24K_MONO_FRAME_SAMPLES,
            Self::Pcm48kStereo => MOSS_48K_STEREO_FRAME_SAMPLES,
        }
    }

    /// Returns `true` if this format is a GPU neural MOSS-TTS stream.
    #[inline]
    pub const fn is_neural(self) -> bool {
        matches!(self, Self::Pcm24kMono | Self::Pcm48kStereo)
    }

    /// Returns `true` if this format is the 0 ms speculative Klatt preview.
    #[inline]
    pub const fn is_preview(self) -> bool {
        matches!(self, Self::Klatt24kMonoPreview)
    }
}

/// Cache-line-aligned (64-byte) atomic index to eliminate false sharing
/// between the SPSC producer (`tail`) and consumer (`head`).
#[repr(align(64))]
struct CacheAlignedAtomicUsize {
    value: AtomicUsize,
}

impl CacheAlignedAtomicUsize {
    const fn new(v: usize) -> Self {
        Self {
            value: AtomicUsize::new(v),
        }
    }

    #[inline]
    fn load(&self, order: Ordering) -> usize {
        self.value.load(order)
    }

    #[inline]
    fn store(&self, v: usize, order: Ordering) {
        self.value.store(v, order);
    }
}

/// Lock-free, zero-copy, zero-heap SPSC stereo 48 kHz PCM ring buffer.
///
/// `CAP_FRAMES` MUST be a power of two `>= 2` (default `8192` stereo frames ≈
/// `170.67 ms` jitter buffer at 48 kHz).
///
/// # Concurrency Contract (SPSC)
/// - At most one producer thread may call `push_chunk_48k_stereo` /
///   `push_chunk_24k_mono_upsampled`.
/// - At most one consumer thread may call `pop_block_64` / `clear`.
/// - `head` and `tail` are 64-byte cache-line-aligned and synchronized via
///   `Acquire` / `Release` memory orderings.
#[repr(C)]
pub struct MossZeroCopyRing<const CAP_FRAMES: usize = DEFAULT_RING_FRAMES> {
    head: CacheAlignedAtomicUsize,
    tail: CacheAlignedAtomicUsize,
    buf: UnsafeCell<[[i16; 2]; CAP_FRAMES]>,
}

// SAFETY: Under the documented SPSC contract, the producer exclusively writes
// slots in `[tail, head + CAP_FRAMES)` and publishes via `Release` store to
// `tail`, while the consumer exclusively reads slots in `[head, tail)` after
// an `Acquire` load of `tail` and releases via `Release` store to `head`.
// The two index intervals are strictly disjoint.
unsafe impl<const CAP_FRAMES: usize> Sync for MossZeroCopyRing<CAP_FRAMES> {}
unsafe impl<const CAP_FRAMES: usize> Send for MossZeroCopyRing<CAP_FRAMES> {}

impl<const CAP_FRAMES: usize> MossZeroCopyRing<CAP_FRAMES> {
    /// Construct an empty ring buffer at compile time (zero heap).
    pub const fn new() -> Self {
        assert!(
            CAP_FRAMES >= 2 && (CAP_FRAMES & (CAP_FRAMES - 1)) == 0,
            "MossZeroCopyRing CAP_FRAMES must be a power of two >= 2"
        );
        Self {
            head: CacheAlignedAtomicUsize::new(0),
            tail: CacheAlignedAtomicUsize::new(0),
            buf: UnsafeCell::new([[0i16; 2]; CAP_FRAMES]),
        }
    }

    /// Ring capacity in stereo 48 kHz frames.
    #[inline]
    pub const fn capacity(&self) -> usize {
        CAP_FRAMES
    }

    /// Number of buffered stereo 48 kHz frames currently available to consume.
    #[inline]
    pub fn len(&self) -> usize {
        let tail = self.tail.load(Ordering::Acquire);
        let head = self.head.load(Ordering::Acquire);
        tail.wrapping_sub(head)
    }

    /// Returns `true` if the ring currently holds zero frames.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Number of free stereo 48 kHz frame slots available for the producer.
    #[inline]
    pub fn room(&self) -> usize {
        CAP_FRAMES.saturating_sub(self.len())
    }

    /// Consumer-side instant drain (advances `head` to `tail`).
    #[inline]
    pub fn clear(&self) {
        let tail = self.tail.load(Ordering::Acquire);
        self.head.store(tail, Ordering::Release);
    }

    /// Producer side: zero-copy direct pass-through of 48 kHz interleaved
    /// stereo S16 PCM into the ring.
    ///
    /// Odd trailing samples on untrusted input slices are safely ignored.
    /// Returns the number of stereo 48 kHz frames written (`<= stereo_interleaved.len() / 2`).
    pub fn push_chunk_48k_stereo(&self, stereo_interleaved: &[i16]) -> usize {
        let total_frames = stereo_interleaved.len() / 2;
        if total_frames == 0 {
            return 0;
        }

        let head = self.head.load(Ordering::Acquire);
        let tail = self.tail.load(Ordering::Relaxed);
        let avail = CAP_FRAMES.saturating_sub(tail.wrapping_sub(head));
        let to_write = total_frames.min(avail);
        if to_write == 0 {
            return 0;
        }

        let mask = CAP_FRAMES - 1;
        let start = tail & mask;
        let first_len = to_write.min(CAP_FRAMES - start);
        let second_len = to_write - first_len;

        let buf_ptr = self.buf.get() as *mut [i16; 2];
        // SAFETY: Producer exclusively owns `[tail, tail + to_write)` in `buf`,
        // partitioned into disjoint wrap segments `[start..start + first_len]`
        // and `[0..second_len]`.
        unsafe {
            let first = core::slice::from_raw_parts_mut(buf_ptr.add(start), first_len);
            for (i, dst) in first.iter_mut().enumerate() {
                let idx = i * 2;
                *dst = [stereo_interleaved[idx], stereo_interleaved[idx + 1]];
            }
            if second_len > 0 {
                let second = core::slice::from_raw_parts_mut(buf_ptr, second_len);
                for (i, dst) in second.iter_mut().enumerate() {
                    let idx = (first_len + i) * 2;
                    *dst = [stereo_interleaved[idx], stereo_interleaved[idx + 1]];
                }
            }
        }

        self.tail
            .store(tail.wrapping_add(to_write), Ordering::Release);
        to_write
    }

    /// Producer side: zero-float Q15 linear 2x upsampler + mono-to-stereo
    /// duplication directly into the 48 kHz ring.
    ///
    /// Each 24 kHz mono sample produces 2 stereo 48 kHz frames:
    /// `[midpoint(prev, curr), midpoint(prev, curr)]` followed by `[curr, curr]`.
    /// Updates `*prev_sample` with the last ingested 24 kHz sample for seamless
    /// chunk-to-chunk continuity.
    ///
    /// Returns the number of stereo 48 kHz frames written (`2 * consumed_24k_samples`).
    pub fn push_chunk_24k_mono_upsampled(&self, mono_24k: &[i16], prev_sample: &mut i16) -> usize {
        if mono_24k.is_empty() {
            return 0;
        }

        let head = self.head.load(Ordering::Acquire);
        let tail = self.tail.load(Ordering::Relaxed);
        let avail = CAP_FRAMES.saturating_sub(tail.wrapping_sub(head));
        let max_in_samples = (avail / 2).min(mono_24k.len());
        if max_in_samples == 0 {
            return 0;
        }

        let to_write = max_in_samples * 2;
        let mask = CAP_FRAMES - 1;
        let buf_ptr = self.buf.get() as *mut [i16; 2];
        let mut prev = *prev_sample;
        let mut cursor = tail;

        // SAFETY: Producer exclusively owns `[tail, tail + to_write)` in `buf`,
        // and `cursor & mask` stays strictly within `0..CAP_FRAMES`.
        unsafe {
            for &curr in &mono_24k[..max_in_samples] {
                let mid = upsample_midpoint_q15(prev, curr);
                *buf_ptr.add(cursor & mask) = [mid, mid];
                cursor = cursor.wrapping_add(1);
                *buf_ptr.add(cursor & mask) = [curr, curr];
                cursor = cursor.wrapping_add(1);
                prev = curr;
            }
        }

        *prev_sample = prev;
        self.tail
            .store(tail.wrapping_add(to_write), Ordering::Release);
        to_write
    }

    /// Consumer side: pop up to `64` stereo 48 kHz frames (`128` interleaved
    /// `i16` samples ≈ `1.33 ms`, matching `sexbell::DEFAULT_BLOCK_FRAMES`).
    ///
    /// Any remaining slots beyond the returned frame count are zero-filled so
    /// the caller never observes stale audio on partial or empty reads.
    /// Returns the number of valid stereo frames popped (`0..=64`).
    pub fn pop_block_64(&self, out_stereo: &mut [i16; DEFAULT_BLOCK_SAMPLES]) -> usize {
        let tail = self.tail.load(Ordering::Acquire);
        let head = self.head.load(Ordering::Relaxed);
        let avail = tail.wrapping_sub(head);
        let to_read = avail.min(DEFAULT_BLOCK_FRAMES);

        if to_read > 0 {
            let mask = CAP_FRAMES - 1;
            let start = head & mask;
            let first_len = to_read.min(CAP_FRAMES - start);
            let second_len = to_read - first_len;

            let buf_ptr = self.buf.get() as *const [i16; 2];
            // SAFETY: Consumer exclusively reads `[head, head + to_read)`
            // published by the producer's `Release` store to `tail`.
            unsafe {
                let first = core::slice::from_raw_parts(buf_ptr.add(start), first_len);
                for (i, frame) in first.iter().enumerate() {
                    let idx = i * 2;
                    out_stereo[idx] = frame[0];
                    out_stereo[idx + 1] = frame[1];
                }
                if second_len > 0 {
                    let second = core::slice::from_raw_parts(buf_ptr, second_len);
                    for (i, frame) in second.iter().enumerate() {
                        let idx = (first_len + i) * 2;
                        out_stereo[idx] = frame[0];
                        out_stereo[idx + 1] = frame[1];
                    }
                }
            }

            self.head
                .store(head.wrapping_add(to_read), Ordering::Release);
        }

        if to_read < DEFAULT_BLOCK_FRAMES {
            for s in &mut out_stereo[to_read * 2..] {
                *s = 0;
            }
        }

        to_read
    }
}

impl<const CAP_FRAMES: usize> Default for MossZeroCopyRing<CAP_FRAMES> {
    fn default() -> Self {
        Self::new()
    }
}

/// Real-time telemetry snapshot for [`MossStreamBridge`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MossBridgeStats {
    /// Total PCM chunks accepted by the producer.
    pub chunks_ingested: u64,
    /// Total active stereo 48 kHz frames emitted by the consumer.
    pub frames_output: u64,
    /// Mid-utterance consumer underrun events (ring dry while speaking).
    pub underruns: u64,
    /// Total stereo 48 kHz frames dropped due to ring full.
    pub overruns: u64,
    /// Number of click-free 64-sample Klatt-preview -> GPU neural handoffs.
    pub preview_handoffs: u64,
    /// Number of mid-utterance cancel requests processed.
    pub cancels: u64,
    /// `true` while TTS speech is actively buffered/playing (triggers SexBell
    /// `StreamPriority::Voice` sidechain ducking of `Media` streams).
    pub voice_ducking_active: bool,
    /// `true` once the first GPU neural frame (`Pcm48kStereo` / `Pcm24kMono`)
    /// has arrived for the current utterance.
    pub first_gpu_frame_received: bool,
}

/// Lock-free, zero-heap MOSS-TTS streaming bridge with click-free preview-to-GPU
/// crossfade and click-free cancel fade-out.
///
/// Uses dual lock-free [`MossZeroCopyRing`] buffers (`preview_ring` for 0 ms
/// speculative Klatt previews and `neural_ring` for GPU neural frames) so that
/// the first arriving GPU frame immediately crossfades over 64 samples without
/// waiting behind queued preview audio.
pub struct MossStreamBridge<const CAP_FRAMES: usize = DEFAULT_RING_FRAMES> {
    preview_ring: MossZeroCopyRing<CAP_FRAMES>,
    neural_ring: MossZeroCopyRing<CAP_FRAMES>,
    // Producer-side 2x upsampler continuity state:
    upsample_prev_preview: AtomicI16,
    upsample_prev_neural: AtomicI16,
    // Consumer-side last output frame (for click-free fade/crossfade boundaries):
    last_output_l: AtomicI16,
    last_output_r: AtomicI16,
    // Cross-thread state flags:
    preview_active: AtomicBool,
    first_gpu_frame_received: AtomicBool,
    voice_ducking_active: AtomicBool,
    cancel_requested: AtomicBool,
    eos_requested: AtomicBool,
    // Telemetry counters:
    chunks_ingested: AtomicU64,
    frames_output: AtomicU64,
    underruns: AtomicU64,
    overruns: AtomicU64,
    preview_handoffs: AtomicU64,
    cancels: AtomicU64,
}

impl<const CAP_FRAMES: usize> MossStreamBridge<CAP_FRAMES> {
    /// Construct a new idle bridge at compile time (zero heap).
    pub const fn new() -> Self {
        Self {
            preview_ring: MossZeroCopyRing::new(),
            neural_ring: MossZeroCopyRing::new(),
            upsample_prev_preview: AtomicI16::new(0),
            upsample_prev_neural: AtomicI16::new(0),
            last_output_l: AtomicI16::new(0),
            last_output_r: AtomicI16::new(0),
            preview_active: AtomicBool::new(false),
            first_gpu_frame_received: AtomicBool::new(false),
            voice_ducking_active: AtomicBool::new(false),
            cancel_requested: AtomicBool::new(false),
            eos_requested: AtomicBool::new(false),
            chunks_ingested: AtomicU64::new(0),
            frames_output: AtomicU64::new(0),
            underruns: AtomicU64::new(0),
            overruns: AtomicU64::new(0),
            preview_handoffs: AtomicU64::new(0),
            cancels: AtomicU64::new(0),
        }
    }

    /// Ring capacity per lane in stereo 48 kHz frames.
    #[inline]
    pub const fn capacity(&self) -> usize {
        CAP_FRAMES
    }

    /// Buffered stereo 48 kHz frames currently queued in the neural ring.
    #[inline]
    pub fn neural_buffered_frames(&self) -> usize {
        self.neural_ring.len()
    }

    /// Buffered stereo 48 kHz frames currently queued in the preview ring.
    #[inline]
    pub fn preview_buffered_frames(&self) -> usize {
        self.preview_ring.len()
    }

    /// Returns `true` if a cancel fade-out is currently pending consumer drain.
    #[inline]
    pub fn is_cancelling(&self) -> bool {
        self.cancel_requested.load(Ordering::Acquire)
    }

    /// Producer side: reset per-utterance upsampler history before starting a
    /// new utterance (call when idle or after cancel drain completes).
    pub fn begin_utterance(&self) {
        self.upsample_prev_preview.store(0, Ordering::Relaxed);
        self.upsample_prev_neural.store(0, Ordering::Relaxed);
        self.eos_requested.store(false, Ordering::Release);
    }

    /// Producer side: mark graceful end-of-utterance so the consumer disables
    /// voice ducking once queued audio finishes without counting underruns.
    pub fn end_utterance(&self) {
        self.eos_requested.store(true, Ordering::Release);
    }

    /// Producer/control side: request a click-free mid-utterance cancel.
    ///
    /// On the next `pop_block_64`, the consumer emits a 64-sample Q15 linear
    /// fade-out ramp and then drains both rings cleanly.
    pub fn cancel(&self) {
        self.cancels.fetch_add(1, Ordering::Relaxed);
        self.cancel_requested.store(true, Ordering::Release);
    }

    /// Producer side: ingest a PCM chunk in `format`.
    ///
    /// - `Pcm48kStereo`: direct zero-copy push into `neural_ring`.
    /// - `Pcm24kMono`: zero-float Q15 2x upsample + stereo dup into `neural_ring`.
    /// - `Klatt24kMonoPreview`: zero-float Q15 2x upsample + stereo dup into
    ///   `preview_ring` (ignored once a GPU neural frame has arrived for the
    ///   current utterance).
    ///
    /// Returns the number of 48 kHz stereo frames written into the bridge.
    pub fn ingest_chunk(&self, format: MossAudioFormat, samples: &[i16]) -> usize {
        if samples.is_empty() || self.cancel_requested.load(Ordering::Acquire) {
            return 0;
        }

        match format {
            MossAudioFormat::Klatt24kMonoPreview => {
                // Never regress from neural GPU speech back to Klatt preview.
                if self.first_gpu_frame_received.load(Ordering::Acquire) {
                    return 0;
                }
                let expected_frames = samples.len().saturating_mul(2);
                let mut prev = self.upsample_prev_preview.load(Ordering::Relaxed);
                let written = self
                    .preview_ring
                    .push_chunk_24k_mono_upsampled(samples, &mut prev);
                self.upsample_prev_preview.store(prev, Ordering::Relaxed);

                if written < expected_frames {
                    self.overruns
                        .fetch_add((expected_frames - written) as u64, Ordering::Relaxed);
                }
                if written > 0 {
                    self.eos_requested.store(false, Ordering::Release);
                    self.voice_ducking_active.store(true, Ordering::Release);
                    self.chunks_ingested.fetch_add(1, Ordering::Relaxed);
                }
                written
            }
            MossAudioFormat::Pcm24kMono => {
                let expected_frames = samples.len().saturating_mul(2);
                let mut prev = self.upsample_prev_neural.load(Ordering::Relaxed);
                let written = self
                    .neural_ring
                    .push_chunk_24k_mono_upsampled(samples, &mut prev);
                self.upsample_prev_neural.store(prev, Ordering::Relaxed);

                if written < expected_frames {
                    self.overruns
                        .fetch_add((expected_frames - written) as u64, Ordering::Relaxed);
                }
                if written > 0 {
                    self.eos_requested.store(false, Ordering::Release);
                    self.voice_ducking_active.store(true, Ordering::Release);
                    self.first_gpu_frame_received.store(true, Ordering::Release);
                    self.chunks_ingested.fetch_add(1, Ordering::Relaxed);
                }
                written
            }
            MossAudioFormat::Pcm48kStereo => {
                let expected_frames = samples.len() / 2;
                if expected_frames == 0 {
                    return 0;
                }
                let written = self.neural_ring.push_chunk_48k_stereo(samples);
                if written < expected_frames {
                    self.overruns
                        .fetch_add((expected_frames - written) as u64, Ordering::Relaxed);
                }
                if written > 0 {
                    self.eos_requested.store(false, Ordering::Release);
                    self.voice_ducking_active.store(true, Ordering::Release);
                    self.first_gpu_frame_received.store(true, Ordering::Release);
                    self.chunks_ingested.fetch_add(1, Ordering::Relaxed);
                }
                written
            }
        }
    }

    /// Consumer side (SexBell 64-frame DSP tick): pop the next `64` stereo
    /// 48 kHz frames (`128` interleaved `i16` samples).
    ///
    /// Automatically handles:
    /// 1. Click-free 64-sample Q15 fade-out and ring drain on `cancel()`.
    /// 2. Click-free 64-sample Q15 linear crossfade when transitioning from
    ///    `Klatt24kMonoPreview` to the first arriving GPU neural frame.
    /// 3. Underrun detection and voice-ducking state updates.
    ///
    /// Returns the number of active stereo frames written (`0..=64`). Any
    /// remaining slots are zero-filled.
    pub fn pop_block_64(&self, out_stereo: &mut [i16; DEFAULT_BLOCK_SAMPLES]) -> usize {
        // 1. Click-free cancel fade-out & drain.
        if self.cancel_requested.load(Ordering::Acquire) {
            return self.process_cancel_fade_out(out_stereo);
        }

        let gpu_ready = self.first_gpu_frame_received.load(Ordering::Acquire);
        let preview_was_active = self.preview_active.load(Ordering::Acquire);

        // 2. Click-free 64-sample Q15 crossfade from Klatt preview -> GPU neural.
        if gpu_ready && preview_was_active && !self.neural_ring.is_empty() {
            return self.process_preview_to_neural_crossfade(out_stereo);
        }

        // 3. Normal GPU neural playback.
        if gpu_ready {
            // If GPU arrived before the consumer ever played preview audio,
            // discard any unplayed preview frames immediately.
            if !self.preview_ring.is_empty() {
                self.preview_ring.clear();
            }

            let popped = self.neural_ring.pop_block_64(out_stereo);
            if popped > 0 {
                let last_idx = (popped - 1) * 2;
                self.last_output_l
                    .store(out_stereo[last_idx], Ordering::Relaxed);
                self.last_output_r
                    .store(out_stereo[last_idx + 1], Ordering::Relaxed);
                self.frames_output
                    .fetch_add(popped as u64, Ordering::Relaxed);
            }

            if popped < DEFAULT_BLOCK_FRAMES {
                if self.eos_requested.load(Ordering::Acquire) && self.neural_ring.is_empty() {
                    self.finish_utterance_clean();
                } else if self.voice_ducking_active.load(Ordering::Acquire) {
                    self.underruns.fetch_add(1, Ordering::Relaxed);
                }
            }
            return popped;
        }

        // 4. Speculative 0 ms Klatt preview playback.
        let popped = self.preview_ring.pop_block_64(out_stereo);
        if popped > 0 {
            self.preview_active.store(true, Ordering::Release);
            let last_idx = (popped - 1) * 2;
            self.last_output_l
                .store(out_stereo[last_idx], Ordering::Relaxed);
            self.last_output_r
                .store(out_stereo[last_idx + 1], Ordering::Relaxed);
            self.frames_output
                .fetch_add(popped as u64, Ordering::Relaxed);
        }

        if popped < DEFAULT_BLOCK_FRAMES {
            if self.eos_requested.load(Ordering::Acquire) && self.preview_ring.is_empty() {
                self.finish_utterance_clean();
            } else if self.voice_ducking_active.load(Ordering::Acquire) {
                self.underruns.fetch_add(1, Ordering::Relaxed);
            }
        }
        popped
    }

    /// Snapshot current bridge telemetry.
    pub fn stats(&self) -> MossBridgeStats {
        MossBridgeStats {
            chunks_ingested: self.chunks_ingested.load(Ordering::Relaxed),
            frames_output: self.frames_output.load(Ordering::Relaxed),
            underruns: self.underruns.load(Ordering::Relaxed),
            overruns: self.overruns.load(Ordering::Relaxed),
            preview_handoffs: self.preview_handoffs.load(Ordering::Relaxed),
            cancels: self.cancels.load(Ordering::Relaxed),
            voice_ducking_active: self.voice_ducking_active.load(Ordering::Acquire),
            first_gpu_frame_received: self.first_gpu_frame_received.load(Ordering::Acquire),
        }
    }

    /// Hard consumer-side reset of rings, state flags, and telemetry counters.
    pub fn reset(&mut self) {
        self.preview_ring.clear();
        self.neural_ring.clear();
        self.upsample_prev_preview.store(0, Ordering::Relaxed);
        self.upsample_prev_neural.store(0, Ordering::Relaxed);
        self.last_output_l.store(0, Ordering::Relaxed);
        self.last_output_r.store(0, Ordering::Relaxed);
        self.preview_active.store(false, Ordering::Release);
        self.first_gpu_frame_received.store(false, Ordering::Release);
        self.voice_ducking_active.store(false, Ordering::Release);
        self.cancel_requested.store(false, Ordering::Release);
        self.eos_requested.store(false, Ordering::Release);
        self.chunks_ingested.store(0, Ordering::Relaxed);
        self.frames_output.store(0, Ordering::Relaxed);
        self.underruns.store(0, Ordering::Relaxed);
        self.overruns.store(0, Ordering::Relaxed);
        self.preview_handoffs.store(0, Ordering::Relaxed);
        self.cancels.store(0, Ordering::Relaxed);
    }

    fn process_preview_to_neural_crossfade(
        &self,
        out_stereo: &mut [i16; DEFAULT_BLOCK_SAMPLES],
    ) -> usize {
        let mut preview_buf = [0i16; DEFAULT_BLOCK_SAMPLES];
        let mut neural_buf = [0i16; DEFAULT_BLOCK_SAMPLES];

        let preview_popped = self.preview_ring.pop_block_64(&mut preview_buf);
        let neural_popped = self.neural_ring.pop_block_64(&mut neural_buf);

        // Hold the last preview sample if the preview ring ran short during the
        // 64-sample crossfade so the outgoing side decays smoothly without a step.
        if preview_popped < CROSSFADE_FRAMES {
            let (hold_l, hold_r) = if preview_popped > 0 {
                let idx = (preview_popped - 1) * 2;
                (preview_buf[idx], preview_buf[idx + 1])
            } else {
                (
                    self.last_output_l.load(Ordering::Relaxed),
                    self.last_output_r.load(Ordering::Relaxed),
                )
            };
            for i in preview_popped..CROSSFADE_FRAMES {
                preview_buf[i * 2] = hold_l;
                preview_buf[i * 2 + 1] = hold_r;
            }
        }

        for i in 0..CROSSFADE_FRAMES {
            // i = 0 -> 512 (1/64 new, 63/64 old); i = 63 -> 32768 (1.0 new, 0.0 old).
            let w_new_q15 = ((i + 1) as i32) * RAMP_64_STEP_Q15;
            out_stereo[i * 2] = crossfade_q15_i16(preview_buf[i * 2], neural_buf[i * 2], w_new_q15);
            out_stereo[i * 2 + 1] =
                crossfade_q15_i16(preview_buf[i * 2 + 1], neural_buf[i * 2 + 1], w_new_q15);
        }

        // Discard any remaining stale preview frames after handoff completes.
        self.preview_ring.clear();
        self.preview_active.store(false, Ordering::Release);
        self.preview_handoffs.fetch_add(1, Ordering::Relaxed);

        let last_idx = (CROSSFADE_FRAMES - 1) * 2;
        self.last_output_l
            .store(out_stereo[last_idx], Ordering::Relaxed);
        self.last_output_r
            .store(out_stereo[last_idx + 1], Ordering::Relaxed);
        self.frames_output
            .fetch_add(CROSSFADE_FRAMES as u64, Ordering::Relaxed);

        if neural_popped < CROSSFADE_FRAMES
            && self.eos_requested.load(Ordering::Acquire)
            && self.neural_ring.is_empty()
        {
            self.finish_utterance_clean();
        }

        CROSSFADE_FRAMES
    }

    fn process_cancel_fade_out(&self, out_stereo: &mut [i16; DEFAULT_BLOCK_SAMPLES]) -> usize {
        let last_l = self.last_output_l.load(Ordering::Relaxed);
        let last_r = self.last_output_r.load(Ordering::Relaxed);
        let was_active = self.voice_ducking_active.load(Ordering::Acquire)
            || !self.neural_ring.is_empty()
            || !self.preview_ring.is_empty()
            || last_l != 0
            || last_r != 0;

        if !was_active {
            for s in out_stereo.iter_mut() {
                *s = 0;
            }
            self.drain_after_cancel();
            return 0;
        }

        // Pull up to 64 frames from whichever lane is currently active.
        let popped = if self.first_gpu_frame_received.load(Ordering::Acquire) {
            self.neural_ring.pop_block_64(out_stereo)
        } else {
            self.preview_ring.pop_block_64(out_stereo)
        };

        // If fewer than 64 frames were queued, hold the last level so the
        // linear fade-out decays smoothly to 0 instead of stepping early.
        if popped < CANCEL_FADE_FRAMES {
            let (hold_l, hold_r) = if popped > 0 {
                let idx = (popped - 1) * 2;
                (out_stereo[idx], out_stereo[idx + 1])
            } else {
                (last_l, last_r)
            };
            for i in popped..CANCEL_FADE_FRAMES {
                out_stereo[i * 2] = hold_l;
                out_stereo[i * 2 + 1] = hold_r;
            }
        }

        for i in 0..CANCEL_FADE_FRAMES {
            // i = 0 -> 63/64 (32256); i = 63 -> 0/64 (exact silence).
            let gain_q15 = ((CANCEL_FADE_FRAMES - 1 - i) as i32) * RAMP_64_STEP_Q15;
            out_stereo[i * 2] = mul_q15_i16(out_stereo[i * 2], gain_q15);
            out_stereo[i * 2 + 1] = mul_q15_i16(out_stereo[i * 2 + 1], gain_q15);
        }

        self.drain_after_cancel();
        self.frames_output
            .fetch_add(CANCEL_FADE_FRAMES as u64, Ordering::Relaxed);
        CANCEL_FADE_FRAMES
    }

    #[inline]
    fn drain_after_cancel(&self) {
        self.preview_ring.clear();
        self.neural_ring.clear();
        self.last_output_l.store(0, Ordering::Relaxed);
        self.last_output_r.store(0, Ordering::Relaxed);
        self.upsample_prev_preview.store(0, Ordering::Relaxed);
        self.upsample_prev_neural.store(0, Ordering::Relaxed);
        self.preview_active.store(false, Ordering::Release);
        self.first_gpu_frame_received.store(false, Ordering::Release);
        self.voice_ducking_active.store(false, Ordering::Release);
        self.eos_requested.store(false, Ordering::Release);
        self.cancel_requested.store(false, Ordering::Release);
    }

    #[inline]
    fn finish_utterance_clean(&self) {
        self.last_output_l.store(0, Ordering::Relaxed);
        self.last_output_r.store(0, Ordering::Relaxed);
        self.preview_active.store(false, Ordering::Release);
        self.first_gpu_frame_received.store(false, Ordering::Release);
        self.voice_ducking_active.store(false, Ordering::Release);
        self.eos_requested.store(false, Ordering::Release);
    }
}

impl<const CAP_FRAMES: usize> Default for MossStreamBridge<CAP_FRAMES> {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_metadata_matches_moss_specs() {
        assert_eq!(MossAudioFormat::Pcm24kMono.sample_rate_hz(), 24_000);
        assert_eq!(MossAudioFormat::Pcm24kMono.channels(), 1);
        assert_eq!(
            MossAudioFormat::Pcm24kMono.samples_per_codec_frame(),
            1_920
        );
        assert!(MossAudioFormat::Pcm24kMono.is_neural());
        assert!(!MossAudioFormat::Pcm24kMono.is_preview());

        assert_eq!(MossAudioFormat::Pcm48kStereo.sample_rate_hz(), 48_000);
        assert_eq!(MossAudioFormat::Pcm48kStereo.channels(), 2);
        assert_eq!(
            MossAudioFormat::Pcm48kStereo.samples_per_codec_frame(),
            7_680
        );
        assert!(MossAudioFormat::Pcm48kStereo.is_neural());

        assert_eq!(
            MossAudioFormat::Klatt24kMonoPreview.sample_rate_hz(),
            24_000
        );
        assert!(MossAudioFormat::Klatt24kMonoPreview.is_preview());
        assert!(!MossAudioFormat::Klatt24kMonoPreview.is_neural());
        assert_eq!(MossAudioFormat::from_u8(0), Some(MossAudioFormat::Pcm24kMono));
        assert_eq!(
            MossAudioFormat::from_u8(1),
            Some(MossAudioFormat::Pcm48kStereo)
        );
        assert_eq!(
            MossAudioFormat::from_u8(2),
            Some(MossAudioFormat::Klatt24kMonoPreview)
        );
        assert_eq!(MossAudioFormat::from_u8(99), None);
    }

    #[test]
    fn cache_line_alignment_prevents_false_sharing() {
        assert_eq!(core::mem::align_of::<CacheAlignedAtomicUsize>(), 64);
        assert!(core::mem::size_of::<CacheAlignedAtomicUsize>() >= 64);
        let ring = MossZeroCopyRing::<256>::new();
        let head_addr = &ring.head as *const _ as usize;
        let tail_addr = &ring.tail as *const _ as usize;
        assert!(
            tail_addr.abs_diff(head_addr) >= 64,
            "head and tail must sit on distinct 64-byte cache lines"
        );
    }

    #[test]
    fn ring_48k_stereo_passthrough_and_wraparound() {
        let ring = MossZeroCopyRing::<128>::new();
        assert_eq!(ring.capacity(), 128);
        assert!(ring.is_empty());
        assert_eq!(ring.room(), 128);

        // Push 100 stereo frames (200 i16 samples), pop 64, then push 80 to force wraparound.
        let mut chunk1 = [0i16; 200];
        for i in 0..100 {
            chunk1[i * 2] = (i as i16) * 10;
            chunk1[i * 2 + 1] = -(i as i16) * 10;
        }
        assert_eq!(ring.push_chunk_48k_stereo(&chunk1), 100);
        assert_eq!(ring.len(), 100);
        assert_eq!(ring.room(), 28);

        let mut out = [0i16; DEFAULT_BLOCK_SAMPLES];
        assert_eq!(ring.pop_block_64(&mut out), 64);
        for i in 0..64 {
            assert_eq!(out[i * 2], (i as i16) * 10);
            assert_eq!(out[i * 2 + 1], -(i as i16) * 10);
        }
        assert_eq!(ring.len(), 36);

        let mut chunk2 = [0i16; 160];
        for i in 0..80 {
            chunk2[i * 2] = 1000 + (i as i16);
            chunk2[i * 2 + 1] = -1000 - (i as i16);
        }
        assert_eq!(ring.push_chunk_48k_stereo(&chunk2), 80);
        assert_eq!(ring.len(), 116);

        // Pop remaining 36 from chunk1 + first 28 from chunk2 across wrap boundary.
        assert_eq!(ring.pop_block_64(&mut out), 64);
        for i in 0..36 {
            let orig = 64 + i;
            assert_eq!(out[i * 2], (orig as i16) * 10);
            assert_eq!(out[i * 2 + 1], -(orig as i16) * 10);
        }
        for i in 0..28 {
            let dst = 36 + i;
            assert_eq!(out[dst * 2], 1000 + (i as i16));
            assert_eq!(out[dst * 2 + 1], -1000 - (i as i16));
        }

        // Pop remaining 52 frames and verify zero-fill tail.
        out.fill(0x5555);
        assert_eq!(ring.pop_block_64(&mut out), 52);
        for i in 0..52 {
            let orig = 28 + i;
            assert_eq!(out[i * 2], 1000 + (orig as i16));
            assert_eq!(out[i * 2 + 1], -1000 - (orig as i16));
        }
        for s in &out[52 * 2..] {
            assert_eq!(*s, 0);
        }
        assert!(ring.is_empty());
    }

    #[test]
    fn ring_odd_length_untrusted_stereo_slice_never_panics() {
        let ring = MossZeroCopyRing::<64>::new();
        let odd = [100i16, -100, 200, -200, 999];
        assert_eq!(ring.push_chunk_48k_stereo(&odd), 2);
        let mut out = [0i16; DEFAULT_BLOCK_SAMPLES];
        assert_eq!(ring.pop_block_64(&mut out), 2);
        assert_eq!(out[0], 100);
        assert_eq!(out[1], -100);
        assert_eq!(out[2], 200);
        assert_eq!(out[3], -200);
        assert_eq!(out[4], 0);
    }

    #[test]
    fn ring_24k_mono_q15_linear_upsampler_accuracy_and_continuity() {
        let ring = MossZeroCopyRing::<128>::new();
        let mut prev: i16 = 0;

        // Ramp 0 -> 1000 -> 2000 -> 3000 -> 4000 at 24 kHz
        let chunk_a = [1000i16, 2000, 3000, 4000];
        let written_a = ring.push_chunk_24k_mono_upsampled(&chunk_a, &mut prev);
        assert_eq!(written_a, 8);
        assert_eq!(prev, 4000);

        // Next chunk continues seamlessly from prev = 4000 -> 5000 -> 6000
        let chunk_b = [5000i16, 6000];
        let written_b = ring.push_chunk_24k_mono_upsampled(&chunk_b, &mut prev);
        assert_eq!(written_b, 4);
        assert_eq!(prev, 6000);

        let mut out = [0i16; DEFAULT_BLOCK_SAMPLES];
        assert_eq!(ring.pop_block_64(&mut out), 12);

        let expected = [
            500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 5500, 6000,
        ];
        for (i, &exp) in expected.iter().enumerate() {
            assert_eq!(out[i * 2], exp, "left mismatch at frame {i}");
            assert_eq!(out[i * 2 + 1], exp, "right mismatch at frame {i}");
        }
    }

    #[test]
    fn upsample_midpoint_extremes_never_overflow() {
        assert_eq!(upsample_midpoint_q15(i16::MAX, i16::MAX), i16::MAX);
        assert_eq!(upsample_midpoint_q15(i16::MIN, i16::MIN), i16::MIN);
        assert_eq!(upsample_midpoint_q15(i16::MIN, i16::MAX), -1);
        assert_eq!(upsample_midpoint_q15(-1000, 1000), 0);
    }

    #[test]
    fn bridge_click_free_preview_to_gpu_crossfade() {
        let bridge = MossStreamBridge::<512>::new();

        // 1. Feed 0 ms Klatt preview (constant -16384 at 24 kHz mono).
        let preview = [-16_384i16; 128]; // -> 256 stereo 48 kHz frames
        assert_eq!(
            bridge.ingest_chunk(MossAudioFormat::Klatt24kMonoPreview, &preview),
            256
        );
        let stats0 = bridge.stats();
        assert!(stats0.voice_ducking_active);
        assert!(!stats0.first_gpu_frame_received);
        assert_eq!(stats0.preview_handoffs, 0);

        // Consumer plays one 64-frame preview block (now steady at -16384).
        let mut block1 = [0i16; DEFAULT_BLOCK_SAMPLES];
        assert_eq!(bridge.pop_block_64(&mut block1), 64);
        assert_eq!(block1[126], -16_384);
        assert_eq!(block1[127], -16_384);

        // 2. First GPU neural frame arrives (constant +16384 at 48 kHz stereo —
        //    worst-case full polarity flip that would click loudly without crossfade!).
        let neural = [16_384i16; 256]; // 128 stereo frames
        assert_eq!(
            bridge.ingest_chunk(MossAudioFormat::Pcm48kStereo, &neural),
            128
        );
        assert!(bridge.stats().first_gpu_frame_received);

        // 3. Next consumer block MUST smoothly crossfade -16384 -> +16384 over 64 samples.
        let mut xfade = [0i16; DEFAULT_BLOCK_SAMPLES];
        assert_eq!(bridge.pop_block_64(&mut xfade), 64);

        // Verify monotonic, bounded step-by-step transition with zero click!
        // Total delta = 32768 over 64 samples -> exact step = +512 per sample.
        let mut prev_l = block1[126];
        for i in 0..64 {
            let l = xfade[i * 2];
            let r = xfade[i * 2 + 1];
            assert_eq!(l, r);
            let step = (l as i32) - (prev_l as i32);
            assert!(
                (510..=514).contains(&step),
                "click detected at crossfade sample {i}: prev={prev_l}, cur={l}, step={step}"
            );
            prev_l = l;
        }
        // Ends cleanly at +16384 (matching the neural signal).
        assert_eq!(xfade[126], 16_384);
        assert_eq!(xfade[127], 16_384);

        // Verify stale preview ring was drained and handoff was recorded.
        assert_eq!(bridge.preview_buffered_frames(), 0);
        let stats1 = bridge.stats();
        assert_eq!(stats1.preview_handoffs, 1);
        assert!(stats1.first_gpu_frame_received);

        // Late Klatt preview chunks after GPU arrival must be ignored.
        assert_eq!(
            bridge.ingest_chunk(MossAudioFormat::Klatt24kMonoPreview, &preview),
            0
        );
        assert_eq!(bridge.preview_buffered_frames(), 0);
    }

    #[test]
    fn bridge_click_free_cancel_fade_out_and_drain() {
        let bridge = MossStreamBridge::<512>::new();

        // Feed constant +24576 stereo audio (256 frames).
        let neural = [24_576i16; 512];
        assert_eq!(
            bridge.ingest_chunk(MossAudioFormat::Pcm48kStereo, &neural),
            256
        );

        // Play one normal 64-frame block.
        let mut block1 = [0i16; DEFAULT_BLOCK_SAMPLES];
        assert_eq!(bridge.pop_block_64(&mut block1), 64);
        assert_eq!(block1[126], 24_576);
        assert_eq!(bridge.neural_buffered_frames(), 192);

        // Cancel mid-utterance!
        bridge.cancel();
        assert!(bridge.is_cancelling());

        // Chunks pushed while cancel fade-out is pending are ignored.
        assert_eq!(
            bridge.ingest_chunk(MossAudioFormat::Pcm48kStereo, &neural),
            0
        );

        // Next consumer tick emits 64-sample linear fade-out to exact 0, then drains.
        let mut fade = [0i16; DEFAULT_BLOCK_SAMPLES];
        assert_eq!(bridge.pop_block_64(&mut fade), 64);

        let mut prev_l = block1[126];
        for i in 0..64 {
            let l = fade[i * 2];
            let r = fade[i * 2 + 1];
            assert_eq!(l, r);
            let step = (prev_l as i32) - (l as i32);
            // 24576 / 64 = 384 exact step per sample.
            assert!(
                (382..=386).contains(&step),
                "click detected during cancel fade at sample {i}: prev={prev_l}, cur={l}, step={step}"
            );
            prev_l = l;
        }
        assert_eq!(fade[126], 0);
        assert_eq!(fade[127], 0);

        // Ring is completely drained and ducking is deactivated.
        assert_eq!(bridge.neural_buffered_frames(), 0);
        assert!(!bridge.is_cancelling());
        let stats = bridge.stats();
        assert_eq!(stats.cancels, 1);
        assert!(!stats.voice_ducking_active);
        assert!(!stats.first_gpu_frame_received);

        // Subsequent pop produces bit-exact silence with 0 frames.
        let mut silence = [0x1234i16; DEFAULT_BLOCK_SAMPLES];
        assert_eq!(bridge.pop_block_64(&mut silence), 0);
        assert!(silence.iter().all(|&s| s == 0));
    }

    #[test]
    fn bridge_overrun_underrun_and_graceful_eos_telemetry() {
        let bridge = MossStreamBridge::<128>::new();

        // Push 200 stereo frames into 128-frame ring -> 128 written, 72 overrun.
        let big = [1000i16; 400];
        assert_eq!(bridge.ingest_chunk(MossAudioFormat::Pcm48kStereo, &big), 128);
        assert_eq!(bridge.stats().overruns, 72);
        assert_eq!(bridge.stats().chunks_ingested, 1);

        // Drain 128 frames in 2 blocks.
        let mut out = [0i16; DEFAULT_BLOCK_SAMPLES];
        assert_eq!(bridge.pop_block_64(&mut out), 64);
        assert_eq!(bridge.pop_block_64(&mut out), 64);
        assert_eq!(bridge.stats().underruns, 0);

        // Pop again without EOS -> counts 1 mid-utterance underrun.
        assert_eq!(bridge.pop_block_64(&mut out), 0);
        assert_eq!(bridge.stats().underruns, 1);
        assert!(bridge.stats().voice_ducking_active);

        // Now signal graceful EOS and pop -> disables ducking without new underrun.
        bridge.end_utterance();
        assert_eq!(bridge.pop_block_64(&mut out), 0);
        assert_eq!(bridge.stats().underruns, 1);
        assert!(!bridge.stats().voice_ducking_active);
        assert!(!bridge.stats().first_gpu_frame_received);
    }

    #[test]
    fn bridge_full_80ms_moss_codec_frames_default_ring() {
        let bridge = MossStreamBridge::<DEFAULT_RING_FRAMES>::new();

        // 1. 80 ms MOSS-TTS-v1.5 24 kHz mono frame (1920 samples -> 3840 48 kHz stereo frames).
        let frame_24k = [12_000i16; MOSS_24K_MONO_FRAME_SAMPLES];
        assert_eq!(
            bridge.ingest_chunk(MossAudioFormat::Pcm24kMono, &frame_24k),
            MOSS_48K_STEREO_FRAME_COUNT
        );

        // 2. 80 ms MOSS-TTS-Local-v1.5 48 kHz stereo frame (7680 samples -> 3840 stereo frames).
        let frame_48k = [-8_000i16; MOSS_48K_STEREO_FRAME_SAMPLES];
        assert_eq!(
            bridge.ingest_chunk(MossAudioFormat::Pcm48kStereo, &frame_48k),
            MOSS_48K_STEREO_FRAME_COUNT
        );

        // Total buffered: 7680 stereo frames (160 ms) inside 8192-frame (170.67 ms) ring!
        assert_eq!(bridge.neural_buffered_frames(), 7_680);
        assert_eq!(bridge.stats().overruns, 0);

        // Drain all 120 blocks of 64 frames (120 * 64 = 7680).
        bridge.end_utterance();
        let mut out = [0i16; DEFAULT_BLOCK_SAMPLES];
        let mut total = 0usize;
        for _ in 0..120 {
            total += bridge.pop_block_64(&mut out);
        }
        assert_eq!(total, 7_680);
        assert_eq!(bridge.pop_block_64(&mut out), 0);
        assert_eq!(bridge.stats().frames_output, 7_680);
        assert_eq!(bridge.stats().underruns, 0);
        assert!(!bridge.stats().voice_ducking_active);
    }
}
