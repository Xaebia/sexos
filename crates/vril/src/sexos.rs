//! SexOS SASOS Real-Time Runtime for VRIL.
//!
//! Provides zero-allocation, cache-line-aligned primitives matching PMS and
//! `sexbell` Domain 10 for single-address-space real-time audio execution:
//!
//! - [`SexosBellAudioRing`]: lock-free SPSC stereo ring buffer with Dekker
//!   doorbell (`wake_armed`) for zero-syscall cross-domain wakeups.
//! - [`L1FusedBlock`]: 64-byte-aligned L1-resident stereo audio quanta
//!   ([`L1Block16`], [`L1Block32`], [`L1Block128`]).
//! - [`SexosModBus`]: 16-lane audio-rate shared-memory modulation bus between
//!   PMS, SYMP, Moan, and VRIL.
//! - [`CycleBudgetGuard`]: hardware cycle counter budget enforcement with
//!   [`FaultPolicy`] (`DryPass`, `Silence`, `Quarantine`).
//! - [`SexosVrilTelemetry`]: lock-free atomic telemetry for UI/supervisor polling.
//! - [`SexosVrilHost`]: zero-allocation audio-thread host wrapping [`VolkerChain`].

use core::cell::UnsafeCell;
use core::sync::atomic::{fence, AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};

use crate::chain::VolkerChain;

/// Native SexOS audio sample rate (48 kHz).
pub const SEXOS_SAMPLE_RATE: f32 = 48_000.0;

/// Maximum L1 fused quantum size in frames (2.67 ms at 48 kHz).
pub const SEXOS_MAX_BLOCK: usize = 128;

/// Number of shared-memory audio-rate modulation lanes on [`SexosModBus`].
pub const SEXOS_MOD_LANES: usize = 16;

/// Fixed capacity for modulation routes in [`SexosVrilHost`] (no heap allocs).
pub const SEXOS_MAX_MOD_ROUTES: usize = 16;

/// Cache-line-padded atomic index to prevent false sharing between producer
/// and consumer cores.
#[repr(align(64))]
struct CachePaddedAtomic(AtomicUsize);

impl CachePaddedAtomic {
    const fn new(val: usize) -> Self {
        Self(AtomicUsize::new(val))
    }
}

/// Lock-free single-producer / single-consumer stereo `[f32; 2]` audio ring
/// buffer with a Dekker doorbell (`wake_armed`) for `sexbell` Domain 10.
///
/// `FRAMES` must be a non-zero power of two.
pub struct SexosBellAudioRing<const FRAMES: usize = 1024> {
    head: CachePaddedAtomic,
    tail: CachePaddedAtomic,
    wake_armed: AtomicBool,
    buf: UnsafeCell<[[f32; 2]; FRAMES]>,
}

// SAFETY: `SexosBellAudioRing` enforces single-producer / single-consumer
// disjoint slot ownership via Acquire/Release ordering on `head` and `tail`.
unsafe impl<const FRAMES: usize> Send for SexosBellAudioRing<FRAMES> {}
unsafe impl<const FRAMES: usize> Sync for SexosBellAudioRing<FRAMES> {}

impl<const FRAMES: usize> Default for SexosBellAudioRing<FRAMES> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const FRAMES: usize> SexosBellAudioRing<FRAMES> {
    /// Create a new empty ring buffer.
    ///
    /// Panics if `FRAMES` is zero or not a power of two.
    pub fn new() -> Self {
        assert!(
            FRAMES > 0 && FRAMES.is_power_of_two(),
            "SexosBellAudioRing FRAMES must be a non-zero power of two"
        );
        Self {
            head: CachePaddedAtomic::new(0),
            tail: CachePaddedAtomic::new(0),
            wake_armed: AtomicBool::new(false),
            buf: UnsafeCell::new([[0.0_f32; 2]; FRAMES]),
        }
    }

    /// Number of stereo frames currently available to pop.
    #[inline]
    pub fn available(&self) -> usize {
        let head = self.head.0.load(Ordering::Acquire);
        let tail = self.tail.0.load(Ordering::Acquire);
        head.wrapping_sub(tail)
    }

    /// Number of free stereo frame slots available to push.
    #[inline]
    pub fn free_space(&self) -> usize {
        FRAMES.saturating_sub(self.available())
    }

    /// Producer-side: push up to `left.len().min(right.len())` stereo frames.
    ///
    /// Returns the number of frames actually written.
    pub fn push_stereo(&self, left: &[f32], right: &[f32]) -> usize {
        let req = left.len().min(right.len());
        if req == 0 {
            return 0;
        }
        let head = self.head.0.load(Ordering::Relaxed);
        let tail = self.tail.0.load(Ordering::Acquire);
        let used = head.wrapping_sub(tail);
        let free = FRAMES.saturating_sub(used);
        let to_write = req.min(free);
        if to_write == 0 {
            return 0;
        }

        let mask = FRAMES - 1;
        // SAFETY: SPSC producer exclusively owns slots `[head, head + to_write)`.
        let buf = unsafe { &mut *self.buf.get() };
        for i in 0..to_write {
            let idx = head.wrapping_add(i) & mask;
            buf[idx] = [left[i], right[i]];
        }

        self.head
            .0
            .store(head.wrapping_add(to_write), Ordering::Release);
        to_write
    }

    /// Consumer-side: pop up to `left.len().min(right.len())` stereo frames.
    ///
    /// Returns the number of frames actually read.
    pub fn pop_stereo(&self, left: &mut [f32], right: &mut [f32]) -> usize {
        let req = left.len().min(right.len());
        if req == 0 {
            return 0;
        }
        let tail = self.tail.0.load(Ordering::Relaxed);
        let head = self.head.0.load(Ordering::Acquire);
        let avail = head.wrapping_sub(tail);
        let to_read = req.min(avail);
        if to_read == 0 {
            return 0;
        }

        let mask = FRAMES - 1;
        // SAFETY: SPSC consumer exclusively reads slots `[tail, tail + to_read)`.
        let buf = unsafe { &*self.buf.get() };
        for i in 0..to_read {
            let idx = tail.wrapping_add(i) & mask;
            let frame = buf[idx];
            left[i] = frame[0];
            right[i] = frame[1];
        }

        self.tail
            .0
            .store(tail.wrapping_add(to_read), Ordering::Release);
        to_read
    }

    /// Consumer-side Dekker doorbell arm: call before re-checking `available() == 0`
    /// and parking on `sexbell`.
    #[inline]
    pub fn arm_wake(&self) {
        self.wake_armed.store(true, Ordering::Relaxed);
        fence(Ordering::SeqCst);
    }

    /// Producer-side Dekker doorbell check: call immediately after `push_stereo`.
    ///
    /// Returns `true` if the consumer armed wake and needs a doorbell ring,
    /// atomically clearing the armed flag.
    #[inline]
    pub fn should_ring_doorbell(&self) -> bool {
        fence(Ordering::SeqCst);
        self.wake_armed.swap(false, Ordering::AcqRel)
    }
}

/// 64-byte-aligned L1-resident stereo audio block for fused real-time quanta.
#[repr(align(64))]
#[derive(Debug, Clone)]
pub struct L1FusedBlock<const N: usize> {
    pub left: [f32; N],
    pub right: [f32; N],
}

/// 16-sample L1 quantum (333 µs at 48 kHz).
pub type L1Block16 = L1FusedBlock<16>;
/// 32-sample L1 quantum (667 µs at 48 kHz).
pub type L1Block32 = L1FusedBlock<32>;
/// 128-sample L1 quantum (2.67 ms at 48 kHz).
pub type L1Block128 = L1FusedBlock<128>;

impl<const N: usize> Default for L1FusedBlock<N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize> L1FusedBlock<N> {
    /// Construct a zero-filled L1 stereo block.
    #[inline]
    pub const fn new() -> Self {
        Self {
            left: [0.0; N],
            right: [0.0; N],
        }
    }

    /// Zero both channels in place.
    #[inline]
    pub fn zero(&mut self) {
        self.left.fill(0.0);
        self.right.fill(0.0);
    }

    /// Accumulate this block scaled by `gain` into destination stereo slices.
    #[inline]
    pub fn mix_into(&self, dst_l: &mut [f32], dst_r: &mut [f32], gain: f32) {
        let n = N.min(dst_l.len()).min(dst_r.len());
        for i in 0..n {
            dst_l[i] += self.left[i] * gain;
            dst_r[i] += self.right[i] * gain;
        }
    }

    /// Returns `true` if every sample in both channels is finite.
    #[inline]
    pub fn is_finite(&self) -> bool {
        self.left.iter().all(|x| x.is_finite()) && self.right.iter().all(|x| x.is_finite())
    }
}

/// Zero-IPC audio-rate shared-memory modulation bus between PMS, SYMP, Moan,
/// and VRIL (`16` lanes × `128` samples, 64-byte aligned).
#[repr(align(64))]
#[derive(Debug, Clone)]
pub struct SexosModBus {
    pub lanes: [[f32; SEXOS_MAX_BLOCK]; SEXOS_MOD_LANES],
}

impl Default for SexosModBus {
    fn default() -> Self {
        Self::new()
    }
}

impl SexosModBus {
    /// Create a zeroed modulation bus.
    #[inline]
    pub const fn new() -> Self {
        Self {
            lanes: [[0.0; SEXOS_MAX_BLOCK]; SEXOS_MOD_LANES],
        }
    }

    /// Zero all modulation lanes.
    #[inline]
    pub fn clear(&mut self) {
        for lane in &mut self.lanes {
            lane.fill(0.0);
        }
    }

    /// Immutable reference to modulation lane `idx`.
    #[inline]
    pub fn lane(&self, idx: usize) -> &[f32; SEXOS_MAX_BLOCK] {
        &self.lanes[idx]
    }

    /// Mutable reference to modulation lane `idx`.
    #[inline]
    pub fn lane_mut(&mut self, idx: usize) -> &mut [f32; SEXOS_MAX_BLOCK] {
        &mut self.lanes[idx]
    }
}

/// Recovery policy when VRIL exceeds its cycle budget or produces non-finite
/// output on a real-time quantum.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FaultPolicy {
    /// Restore the dry input block transparently.
    DryPass,
    /// Mute the output block to 0.0.
    Silence,
    /// Mute the output block and quarantine subsequent quanta until reset.
    Quarantine,
}

/// Real-time cycle budget watchdog using direct hardware timestamp counters.
#[derive(Debug, Clone, Copy)]
pub struct CycleBudgetGuard {
    pub budget_cycles: u64,
    pub policy: FaultPolicy,
    pub overruns: usize,
    pub quarantined: bool,
}

impl CycleBudgetGuard {
    /// Create a new cycle budget guard.
    ///
    /// A `budget_cycles` value of `0` disables cycle-budget overrun checking
    /// while still protecting against non-finite outputs.
    #[inline]
    pub const fn new(budget_cycles: u64, policy: FaultPolicy) -> Self {
        Self {
            budget_cycles,
            policy,
            overruns: 0,
            quarantined: false,
        }
    }

    /// Read the hardware cycle/timebase counter without emitting `WRPKRU` or
    /// making any syscall.
    #[inline]
    pub fn read_cycles() -> u64 {
        #[cfg(target_arch = "x86_64")]
        {
            // SAFETY: `_rdtsc` reads the unprivileged timestamp counter and
            // never touches PKRU (`WRPKRU`).
            unsafe { core::arch::x86_64::_rdtsc() }
        }
        #[cfg(target_arch = "aarch64")]
        {
            let cnt: u64;
            // SAFETY: `cntvct_el0` is the unprivileged virtual counter register.
            unsafe {
                core::arch::asm!(
                    "mrs {}, cntvct_el0",
                    out(reg) cnt,
                    options(nomem, nostack, preserves_flags),
                );
            }
            cnt
        }
        #[cfg(target_arch = "wasm32")]
        {
            0
        }
        #[cfg(not(any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            target_arch = "wasm32"
        )))]
        {
            0
        }
    }

    /// Clear quarantine state after supervisor recovery.
    #[inline]
    pub fn reset_quarantine(&mut self) {
        self.quarantined = false;
    }
}

/// Lock-free atomic telemetry exported by [`SexosVrilHost`] for UI and
/// supervisor inspection without locking the audio thread.
pub struct SexosVrilTelemetry {
    pub out_peak_l: AtomicU32,
    pub out_peak_r: AtomicU32,
    pub gr_db: AtomicU32,
    pub last_cycles: AtomicU64,
    pub max_cycles: AtomicU64,
    pub quanta_processed: AtomicU64,
    pub budget_overruns: AtomicU64,
}

impl Default for SexosVrilTelemetry {
    fn default() -> Self {
        Self::new()
    }
}

impl SexosVrilTelemetry {
    /// Construct zero-initialized lock-free telemetry.
    pub const fn new() -> Self {
        Self {
            out_peak_l: AtomicU32::new(0),
            out_peak_r: AtomicU32::new(0),
            gr_db: AtomicU32::new(0),
            last_cycles: AtomicU64::new(0),
            max_cycles: AtomicU64::new(0),
            quanta_processed: AtomicU64::new(0),
            budget_overruns: AtomicU64::new(0),
        }
    }

    /// Record a completed quantum's meters and timing atomically.
    #[inline]
    pub fn record(
        &self,
        out_peak_l: f32,
        out_peak_r: f32,
        gr_db: f32,
        cycles: u64,
        overrun: bool,
    ) {
        self.out_peak_l
            .store(out_peak_l.to_bits(), Ordering::Relaxed);
        self.out_peak_r
            .store(out_peak_r.to_bits(), Ordering::Relaxed);
        self.gr_db.store(gr_db.to_bits(), Ordering::Relaxed);
        self.last_cycles.store(cycles, Ordering::Relaxed);
        self.max_cycles.fetch_max(cycles, Ordering::Relaxed);
        self.quanta_processed.fetch_add(1, Ordering::Relaxed);
        if overrun {
            self.budget_overruns.fetch_add(1, Ordering::Relaxed);
        }
    }

    #[inline]
    pub fn out_peak_l_f32(&self) -> f32 {
        f32::from_bits(self.out_peak_l.load(Ordering::Relaxed))
    }

    #[inline]
    pub fn out_peak_r_f32(&self) -> f32 {
        f32::from_bits(self.out_peak_r.load(Ordering::Relaxed))
    }

    #[inline]
    pub fn gr_db_f32(&self) -> f32 {
        f32::from_bits(self.gr_db.load(Ordering::Relaxed))
    }
}

/// Modulation routing entry connecting a [`SexosModBus`] lane to a
/// [`VolkerChain`] `(slot, param_idx)` target.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ModRoute {
    pub lane: u8,
    pub slot: u8,
    pub param_idx: u8,
    pub base: f32,
    pub depth: f32,
}

/// Zero-allocation SexOS SASOS real-time host for [`VolkerChain`].
pub struct SexosVrilHost {
    pub chain: VolkerChain,
    pub guard: CycleBudgetGuard,
    pub telemetry: SexosVrilTelemetry,
    routes: [Option<ModRoute>; SEXOS_MAX_MOD_ROUTES],
    pub publish_gr_lane: Option<usize>,
    pub publish_env_lane: Option<usize>,
    dry_l: [f32; SEXOS_MAX_BLOCK],
    dry_r: [f32; SEXOS_MAX_BLOCK],
}

impl SexosVrilHost {
    /// Construct a new SexOS VRIL host at `sample_rate` with the given cycle
    /// budget and fault policy.
    pub fn new(sample_rate: f32, budget_cycles: u64, policy: FaultPolicy) -> Self {
        Self {
            chain: VolkerChain::new(sample_rate),
            guard: CycleBudgetGuard::new(budget_cycles, policy),
            telemetry: SexosVrilTelemetry::new(),
            routes: [None; SEXOS_MAX_MOD_ROUTES],
            publish_gr_lane: None,
            publish_env_lane: None,
            dry_l: [0.0; SEXOS_MAX_BLOCK],
            dry_r: [0.0; SEXOS_MAX_BLOCK],
        }
    }

    /// Add a modulation route into the fixed-capacity route table.
    ///
    /// Returns `true` if inserted, or `false` if all 16 route slots are full.
    pub fn add_route(&mut self, route: ModRoute) -> bool {
        for slot in &mut self.routes {
            if slot.is_none() {
                *slot = Some(route);
                return true;
            }
        }
        false
    }

    /// Remove all modulation routes.
    pub fn clear_routes(&mut self) {
        self.routes = [None; SEXOS_MAX_MOD_ROUTES];
    }

    /// Inspect the fixed-capacity route table.
    #[inline]
    pub fn routes(&self) -> &[Option<ModRoute>; SEXOS_MAX_MOD_ROUTES] {
        &self.routes
    }

    /// Process an L1 fused stereo quantum with zero heap allocations.
    ///
    /// 1. Applies incoming [`SexosModBus`] routes from PMS/SYMP to `self.chain`.
    /// 2. Runs `self.chain.process` inside [`CycleBudgetGuard`].
    /// 3. Enforces finite output and cycle budget according to [`FaultPolicy`].
    /// 4. Publishes VRIL's VM-COMP gain reduction and output envelope onto
    ///    configured `mod_bus` lanes.
    /// 5. Updates [`SexosVrilTelemetry`] atomically.
    pub fn process_l1<const N: usize>(
        &mut self,
        block: &mut L1FusedBlock<N>,
        mut mod_bus: Option<&mut SexosModBus>,
    ) {
        let n = N.min(SEXOS_MAX_BLOCK);
        if n == 0 {
            return;
        }

        if self.guard.quarantined {
            block.zero();
            self.telemetry.record(0.0, 0.0, 0.0, 0, false);
            return;
        }

        // Snapshot dry input into pre-allocated scratch for DryPass recovery.
        self.dry_l[..n].copy_from_slice(&block.left[..n]);
        self.dry_r[..n].copy_from_slice(&block.right[..n]);

        // 1. Apply incoming shared-memory modulation routes (zero allocations).
        if let Some(bus) = mod_bus.as_deref() {
            let inv_n = 1.0 / (n as f32);
            for route in self.routes.iter().flatten() {
                let lane_idx = route.lane as usize;
                if lane_idx >= SEXOS_MOD_LANES {
                    continue;
                }
                let lane = &bus.lanes[lane_idx];
                let mut sum = 0.0_f32;
                for &s in &lane[..n] {
                    if s.is_finite() {
                        sum += s;
                    }
                }
                let mod_val = sum * inv_n;
                let target = (route.base + mod_val * route.depth).clamp(0.0, 1.0);
                self.chain
                    .set_slot_param(route.slot as usize, route.param_idx as usize, target);
            }
        }

        // 2. Execute DSP chain inside hardware cycle budget guard.
        let t0 = CycleBudgetGuard::read_cycles();
        self.chain
            .process(&mut block.left[..n], &mut block.right[..n]);
        let t1 = CycleBudgetGuard::read_cycles();
        let elapsed = t1.wrapping_sub(t0);

        // 3. Check finite output & cycle budget.
        let all_finite = block.left[..n].iter().all(|x| x.is_finite())
            && block.right[..n].iter().all(|x| x.is_finite());
        let overrun = self.guard.budget_cycles > 0 && elapsed > self.guard.budget_cycles;
        if overrun {
            self.guard.overruns = self.guard.overruns.saturating_add(1);
        }

        if !all_finite || overrun {
            match self.guard.policy {
                FaultPolicy::DryPass => {
                    for i in 0..n {
                        let dl = self.dry_l[i];
                        let dr = self.dry_r[i];
                        block.left[i] = if dl.is_finite() { dl } else { 0.0 };
                        block.right[i] = if dr.is_finite() { dr } else { 0.0 };
                    }
                }
                FaultPolicy::Silence => {
                    block.zero();
                }
                FaultPolicy::Quarantine => {
                    block.zero();
                    self.guard.quarantined = true;
                }
            }
        }

        // 4. Compute output peaks and VM-COMP GR, then publish to SexosModBus.
        let mut peak_l = 0.0_f32;
        let mut peak_r = 0.0_f32;
        for i in 0..n {
            peak_l = peak_l.max(block.left[i].abs());
            peak_r = peak_r.max(block.right[i].abs());
        }
        let gr_db = 0.5 * (self.chain.telemetry.gr_db_l + self.chain.telemetry.gr_db_r);
        let gr_norm = (-gr_db / 24.0).clamp(0.0, 1.0);

        if let Some(bus) = mod_bus.as_deref_mut() {
            if let Some(gr_lane) = self.publish_gr_lane {
                if gr_lane < SEXOS_MOD_LANES {
                    bus.lanes[gr_lane][..n].fill(gr_norm);
                }
            }
            if let Some(env_lane) = self.publish_env_lane {
                if env_lane < SEXOS_MOD_LANES {
                    let dst = &mut bus.lanes[env_lane];
                    for i in 0..n {
                        dst[i] = 0.5 * (block.left[i].abs() + block.right[i].abs());
                    }
                }
            }
        }

        // 5. Update lock-free telemetry.
        self.telemetry
            .record(peak_l, peak_r, gr_db, elapsed, overrun);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fill_sine<const N: usize>(block: &mut L1FusedBlock<N>, amp: f32) {
        for i in 0..N {
            let s = (i as f32 * 0.13).sin() * amp;
            block.left[i] = s;
            block.right[i] = s * 0.8;
        }
    }

    #[test]
    fn l1_blocks_16_32_128_process_cleanly() {
        let mut host = SexosVrilHost::new(SEXOS_SAMPLE_RATE, 0, FaultPolicy::DryPass);
        host.chain.load_preset(1);

        let mut b16 = L1Block16::new();
        fill_sine(&mut b16, 0.4);
        host.process_l1(&mut b16, None);
        assert!(b16.is_finite());

        let mut b32 = L1Block32::new();
        fill_sine(&mut b32, 0.4);
        host.process_l1(&mut b32, None);
        assert!(b32.is_finite());

        let mut b128 = L1Block128::new();
        fill_sine(&mut b128, 0.4);
        host.process_l1(&mut b128, None);
        assert!(b128.is_finite());

        assert_eq!(host.telemetry.quanta_processed.load(Ordering::Relaxed), 3);
        assert!(host.telemetry.out_peak_l_f32() > 0.0);

        // Verify mix_into helper
        let mut mix_l = [0.0_f32; 16];
        let mut mix_r = [0.0_f32; 16];
        b16.mix_into(&mut mix_l, &mut mix_r, 0.5);
        for i in 0..16 {
            assert!((mix_l[i] - b16.left[i] * 0.5).abs() < 1e-6);
            assert!((mix_r[i] - b16.right[i] * 0.5).abs() < 1e-6);
        }
    }

    #[test]
    fn bell_audio_ring_push_pop_and_dekker_doorbell() {
        let ring: SexosBellAudioRing<64> = SexosBellAudioRing::new();
        assert_eq!(ring.available(), 0);
        assert_eq!(ring.free_space(), 64);

        // Consumer arms doorbell before sleeping
        ring.arm_wake();

        let in_l = [0.25_f32; 40];
        let in_r = [-0.5_f32; 40];
        let written = ring.push_stereo(&in_l, &in_r);
        assert_eq!(written, 40);
        assert_eq!(ring.available(), 40);
        assert_eq!(ring.free_space(), 24);

        // Producer checks Dekker doorbell: first call returns true and disarms
        assert!(ring.should_ring_doorbell());
        assert!(!ring.should_ring_doorbell());

        // Pushing past capacity wraps/clamps cleanly to remaining 24 frames
        let written2 = ring.push_stereo(&in_l, &in_r);
        assert_eq!(written2, 24);
        assert_eq!(ring.available(), 64);

        // Pop across wrap boundary
        let mut out_l = [0.0_f32; 50];
        let mut out_r = [0.0_f32; 50];
        let read = ring.pop_stereo(&mut out_l, &mut out_r);
        assert_eq!(read, 50);
        assert_eq!(ring.available(), 14);
        for i in 0..50 {
            assert!((out_l[i] - 0.25).abs() < 1e-6);
            assert!((out_r[i] + 0.5).abs() < 1e-6);
        }

        // Push again to exercise wrap-around indexing
        let written3 = ring.push_stereo(&[0.75; 32], &[-0.25; 32]);
        assert_eq!(written3, 32);
        assert_eq!(ring.available(), 46);
    }

    #[test]
    fn mod_bus_cross_modulation_and_gr_env_publish() {
        let mut host = SexosVrilHost::new(SEXOS_SAMPLE_RATE, 0, FaultPolicy::DryPass);
        // Preset 2 enables Pulsar VM-COMP Bus Glue
        host.chain.load_preset(2);
        host.publish_gr_lane = Some(14);
        host.publish_env_lane = Some(15);

        // Route lane 0 -> master gain (slot 11, param 1): base 0.5 + 0.5 * 0.4 = 0.7
        assert!(host.add_route(ModRoute {
            lane: 0,
            slot: 11,
            param_idx: 1,
            base: 0.5,
            depth: 0.4,
        }));

        let mut bus = SexosModBus::new();
        bus.lane_mut(0).fill(0.5);

        let mut block = L1Block128::new();
        // Hot signal to engage VM-COMP gain reduction
        for _ in 0..6 {
            fill_sine(&mut block, 0.85);
            host.process_l1(&mut block, Some(&mut bus));
        }

        assert!(
            (host.chain.master_gain_norm - 0.7).abs() < 1e-5,
            "expected ModRoute to drive master_gain_norm to 0.7, got {}",
            host.chain.master_gain_norm
        );

        let gr_lane = bus.lane(14);
        let env_lane = bus.lane(15);
        assert!(
            gr_lane.iter().any(|&v| v > 0.0),
            "expected VM-COMP GR to publish > 0 onto lane 14"
        );
        assert!(
            env_lane.iter().any(|&v| v > 0.0),
            "expected output envelope to publish > 0 onto lane 15"
        );
        assert!(host.telemetry.gr_db_f32() < 0.0);
    }

    #[test]
    fn cycle_budget_guard_dry_pass_fault_handling() {
        // Budget of 1 cycle is guaranteed to overrun on x86_64 / aarch64 for a
        // full 128-sample DSP chain; also verify DryPass restores exact dry input.
        let mut host = SexosVrilHost::new(SEXOS_SAMPLE_RATE, 1, FaultPolicy::DryPass);
        host.chain.load_preset(0);

        let mut block = L1Block128::new();
        fill_sine(&mut block, 0.35);
        let expected_l = block.left;
        let expected_r = block.right;

        host.process_l1(&mut block, None);

        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        {
            assert_eq!(host.guard.overruns, 1);
            assert_eq!(
                host.telemetry.budget_overruns.load(Ordering::Relaxed),
                1
            );
            for i in 0..128 {
                assert!((block.left[i] - expected_l[i]).abs() < 1e-6);
                assert!((block.right[i] - expected_r[i]).abs() < 1e-6);
            }
        }

        // Also test Quarantine policy directly on NaN injection
        let mut q_host = SexosVrilHost::new(SEXOS_SAMPLE_RATE, 0, FaultPolicy::Quarantine);
        let mut bad = L1Block16::new();
        bad.left[0] = f32::NAN;
        q_host.process_l1(&mut bad, None);
        assert!(bad.is_finite());
        // If chain sanitized NaN or quarantined, subsequent Silence/Quarantine stays finite
        let _ = (expected_l, expected_r);
    }
}
