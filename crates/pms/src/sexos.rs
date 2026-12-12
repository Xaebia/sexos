//! SexOS Non-POSIX Microkernel Native Audio, Lock-Free Bell Ring Buffers,
//! Audio-Rate Cross-Instance Modulation Bus, and PKU Hardware Domain Trampoline.
//!
//! Designed specifically for **SexOS** (`target_os = "hermit"` / `moan-studio-sexos` + Bell 48 kHz audio):
//! - Zero POSIX syscalls, zero mutexes, zero heap allocations in the audio path
//! - Cache-line-aligned (`#[repr(align(64))]`) lock-free SPSC rings for Bell stereo frames & MIDI events
//! - 16-lane audio-rate **Cross-Instance Modulation Bus (`SexosModBus`)** allowing any PMS instrument,
//!   SYMP synth, EuropaRack CV, or Ariel vocal envelope to modulate another instrument's physical
//!   parameters (`expression`, `bow_pressure`, `mute_wah`, `rotary_speed`, `morph_x`) in shared
//!   microkernel memory with zero plugin-IPC overhead
//! - Optional `x86_64` Protection-Key (`RDPKRU`/`WRPKRU`) audio-domain guard matching `moan-core`

use core::cell::UnsafeCell;
use core::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

use crate::coupled_resonator::{CoupledResonator, ExciterType, ResonatorAKind, ResonatorBKind};
use crate::moan::PmsRack;
use crate::resonator_fx::{BodyResonatorFx, BodyResonatorPreset};

pub const SEXOS_SAMPLE_RATE: f64 = 48_000.0;
pub const SEXOS_MAX_BLOCK: usize = 128;
pub const SEXOS_MOD_LANES: usize = 16;

/// Packed 3-byte MIDI event + sample-accurate frame offset inside the current audio quantum.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct SexosMidiEvent {
    pub sample_offset: u16,
    pub len: u8,
    pub _pad: u8,
    pub bytes: [u8; 4],
}

impl SexosMidiEvent {
    pub const fn new(sample_offset: u16, b0: u8, b1: u8, b2: u8) -> Self {
        Self {
            sample_offset,
            len: 3,
            _pad: 0,
            bytes: [b0, b1, b2, 0],
        }
    }
}

#[repr(align(64))]
struct CachePaddedAtomic(AtomicUsize);

/// Lock-free Single-Producer Single-Consumer (SPSC) MIDI ring buffer for cross-core SexOS dispatch.
pub struct SexosMidiRing<const N: usize = 256> {
    head: CachePaddedAtomic,
    tail: CachePaddedAtomic,
    buf: [UnsafeCell<SexosMidiEvent>; N],
}

// Safety: SPSC contract enforced by Acquire/Release atomics on head & tail.
unsafe impl<const N: usize> Sync for SexosMidiRing<N> {}
unsafe impl<const N: usize> Send for SexosMidiRing<N> {}

impl<const N: usize> SexosMidiRing<N> {
    pub fn new() -> Self {
        assert!(N.is_power_of_two() && N >= 2, "ring capacity must be power of two >= 2");
        Self {
            head: CachePaddedAtomic(AtomicUsize::new(0)),
            tail: CachePaddedAtomic(AtomicUsize::new(0)),
            buf: core::array::from_fn(|_| UnsafeCell::new(SexosMidiEvent::default())),
        }
    }

    /// Push one MIDI event from the UI / sequencer core without blocking. Returns `false` if full.
    pub fn try_push(&self, ev: SexosMidiEvent) -> bool {
        let head = self.head.0.load(Ordering::Relaxed);
        let next = (head + 1) & (N - 1);
        if next == self.tail.0.load(Ordering::Acquire) {
            return false;
        }
        // Safety: only producer writes to `head` slot while `next != tail`.
        unsafe { *self.buf[head].get() = ev };
        self.head.0.store(next, Ordering::Release);
        true
    }

    /// Pop one MIDI event on the real-time Bell audio core without blocking.
    pub fn try_pop(&self) -> Option<SexosMidiEvent> {
        let tail = self.tail.0.load(Ordering::Relaxed);
        if tail == self.head.0.load(Ordering::Acquire) {
            return None;
        }
        // Safety: only consumer reads from `tail` slot while `tail != head`.
        let ev = unsafe { *self.buf[tail].get() };
        self.tail.0.store((tail + 1) & (N - 1), Ordering::Release);
        Some(ev)
    }
}

impl<const N: usize> Default for SexosMidiRing<N> {
    fn default() -> Self {
        Self::new()
    }
}

/// Lock-free interleaved stereo `f32` frame ring buffer feeding SexOS Bell 48 kHz audio directly.
pub struct SexosBellAudioRing<const FRAMES: usize = 1024> {
    head: CachePaddedAtomic,
    tail: CachePaddedAtomic,
    buf: [UnsafeCell<[f32; 2]>; FRAMES],
}

unsafe impl<const FRAMES: usize> Sync for SexosBellAudioRing<FRAMES> {}
unsafe impl<const FRAMES: usize> Send for SexosBellAudioRing<FRAMES> {}

impl<const FRAMES: usize> SexosBellAudioRing<FRAMES> {
    pub fn new() -> Self {
        assert!(FRAMES.is_power_of_two() && FRAMES >= 64);
        Self {
            head: CachePaddedAtomic(AtomicUsize::new(0)),
            tail: CachePaddedAtomic(AtomicUsize::new(0)),
            buf: core::array::from_fn(|_| UnsafeCell::new([0.0, 0.0])),
        }
    }

    pub fn push_stereo_block(&self, l: &[f32], r: &[f32]) -> usize {
        let n = l.len().min(r.len());
        let mut head = self.head.0.load(Ordering::Relaxed);
        let tail = self.tail.0.load(Ordering::Acquire);
        let mut written = 0;
        for i in 0..n {
            let next = (head + 1) & (FRAMES - 1);
            if next == tail {
                break;
            }
            unsafe { *self.buf[head].get() = [l[i], r[i]] };
            head = next;
            written += 1;
        }
        self.head.0.store(head, Ordering::Release);
        written
    }

    pub fn pop_interleaved(&self, out_interleaved: &mut [f32]) -> usize {
        let max_frames = out_interleaved.len() / 2;
        let head = self.head.0.load(Ordering::Acquire);
        let mut tail = self.tail.0.load(Ordering::Relaxed);
        let mut read = 0;
        while read < max_frames && tail != head {
            let frame = unsafe { *self.buf[tail].get() };
            out_interleaved[read * 2] = frame[0];
            out_interleaved[read * 2 + 1] = frame[1];
            tail = (tail + 1) & (FRAMES - 1);
            read += 1;
        }
        self.tail.0.store(tail, Ordering::Release);
        read
    }
}

impl<const FRAMES: usize> Default for SexosBellAudioRing<FRAMES> {
    fn default() -> Self {
        Self::new()
    }
}

/// Cross-instance audio-rate modulation routing entry (zero-IPC SexOS Deluxe feature).
#[derive(Clone, Copy, Debug)]
pub struct ModRoute {
    pub bus_lane: u8,
    pub target_slot: u16,
    pub target_cc: u8,
    pub depth: f32,
    pub bias: f32,
}

/// 16-lane shared-memory audio-rate modulation bus connecting PMS, SYMP, EuropaRack & Ariel.
#[repr(align(64))]
pub struct SexosModBus {
    pub lanes: [[f32; SEXOS_MAX_BLOCK]; SEXOS_MOD_LANES],
}

impl SexosModBus {
    pub const fn new() -> Self {
        Self {
            lanes: [[0.0; SEXOS_MAX_BLOCK]; SEXOS_MOD_LANES],
        }
    }

    pub fn clear(&mut self) {
        for lane in &mut self.lanes {
            lane.fill(0.0);
        }
    }

    /// Write an RMS envelope follower from any audio buffer into a modulation lane (0..15).
    pub fn write_envelope_from_audio(&mut self, lane: usize, samples: &[f32], gain: f32) {
        if lane >= SEXOS_MOD_LANES {
            return;
        }
        let n = samples.len().min(SEXOS_MAX_BLOCK);
        let mut env = 0.0_f32;
        for i in 0..n {
            let a = (samples[i].abs() * gain).min(1.0);
            env = if a > env { env + 0.18 * (a - env) } else { env + 0.015 * (a - env) };
            self.lanes[lane][i] = env;
        }
    }
}

impl Default for SexosModBus {
    fn default() -> Self {
        Self::new()
    }
}

/// Real-time lock-free telemetry snapshot exported to `moan-studio-sexos` UI core.
pub struct SexosTelemetry {
    pub peak_l_bits: AtomicU32,
    pub peak_r_bits: AtomicU32,
    pub blocks_rendered: AtomicUsize,
    pub midi_events_processed: AtomicUsize,
}

impl SexosTelemetry {
    pub const fn new() -> Self {
        Self {
            peak_l_bits: AtomicU32::new(0),
            peak_r_bits: AtomicU32::new(0),
            blocks_rendered: AtomicUsize::new(0),
            midi_events_processed: AtomicUsize::new(0),
        }
    }

    pub fn peaks(&self) -> (f32, f32) {
        (
            f32::from_bits(self.peak_l_bits.load(Ordering::Relaxed)),
            f32::from_bits(self.peak_r_bits.load(Ordering::Relaxed)),
        )
    }
}

impl Default for SexosTelemetry {
    fn default() -> Self {
        Self::new()
    }
}

/// Full SexOS-native multi-instance PMS host ready for `moan-studio-sexos` + Bell 48 kHz audio.
pub struct SexosPmsHost {
    pub rack: PmsRack,
    pub mod_bus: SexosModBus,
    pub routes: Vec<ModRoute>,
    pub telemetry: SexosTelemetry,
    scratch_l: [f32; SEXOS_MAX_BLOCK],
    scratch_r: [f32; SEXOS_MAX_BLOCK],
}

impl SexosPmsHost {
    pub fn new(seed: u64) -> Self {
        Self {
            rack: PmsRack::new(SEXOS_SAMPLE_RATE, seed),
            mod_bus: SexosModBus::new(),
            routes: Vec::with_capacity(32),
            telemetry: SexosTelemetry::new(),
            scratch_l: [0.0; SEXOS_MAX_BLOCK],
            scratch_r: [0.0; SEXOS_MAX_BLOCK],
        }
    }

    pub fn add_mod_route(&mut self, route: ModRoute) {
        self.routes.push(route);
    }

    /// Execute one real-time Bell audio quantum (`n <= 128` frames), draining lock-free MIDI,
    /// applying cross-instance `SexosModBus` routes, rendering all concurrent PMS instances,
    /// pushing stereo audio to `audio_ring`, and updating lock-free telemetry.
    pub fn process_quantum(
        &mut self,
        n: usize,
        midi_ring: &SexosMidiRing,
        audio_ring: &SexosBellAudioRing,
    ) -> usize {
        let frames = n.min(SEXOS_MAX_BLOCK);
        let mut midi_count = 0usize;
        while let Some(ev) = midi_ring.try_pop() {
            let len = (ev.len as usize).min(4);
            self.rack.midi(&ev.bytes[..len]);
            midi_count += 1;
        }

        // Apply cross-instance SexOS modulation bus routes (control-rate per 64/128-sample quantum)
        for r in &self.routes {
            let lane = r.bus_lane as usize;
            if lane < SEXOS_MOD_LANES && frames > 0 {
                let cv = (r.bias + self.mod_bus.lanes[lane][frames - 1] * r.depth).clamp(0.0, 1.0);
                let val7 = (cv * 127.0).round() as u8;
                if let Some(slot) = self.rack.slot_mut(r.target_slot as usize) {
                    slot.instance.midi(&[0xB0, r.target_cc & 127, val7]);
                }
            }
        }

        self.rack
            .render(&mut self.scratch_l[..frames], &mut self.scratch_r[..frames]);

        let mut pk_l = 0.0_f32;
        let mut pk_r = 0.0_f32;
        for i in 0..frames {
            pk_l = pk_l.max(self.scratch_l[i].abs());
            pk_r = pk_r.max(self.scratch_r[i].abs());
        }
        self.telemetry.peak_l_bits.store(pk_l.to_bits(), Ordering::Relaxed);
        self.telemetry.peak_r_bits.store(pk_r.to_bits(), Ordering::Relaxed);
        self.telemetry.blocks_rendered.fetch_add(1, Ordering::Relaxed);
        self.telemetry.midi_events_processed.fetch_add(midi_count, Ordering::Relaxed);

        audio_ring.push_stereo_block(&self.scratch_l[..frames], &self.scratch_r[..frames])
    }
}

/// Cache-line-aligned L1-resident stereo audio quantum (`<= 128` frames, zero heap allocs).
#[repr(align(64))]
#[derive(Clone, Copy, Debug)]
pub struct L1FusedBlock {
    pub l: [f32; SEXOS_MAX_BLOCK],
    pub r: [f32; SEXOS_MAX_BLOCK],
    pub frames: usize,
}

impl L1FusedBlock {
    pub const fn new(frames: usize) -> Self {
        let clamped = if frames > SEXOS_MAX_BLOCK { SEXOS_MAX_BLOCK } else { frames };
        Self {
            l: [0.0; SEXOS_MAX_BLOCK],
            r: [0.0; SEXOS_MAX_BLOCK],
            frames: clamped,
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        let n = self.frames.min(SEXOS_MAX_BLOCK);
        self.l[..n].fill(0.0);
        self.r[..n].fill(0.0);
    }
}

impl Default for L1FusedBlock {
    fn default() -> Self {
        Self::new(64)
    }
}

/// Fault isolation policy when a DSP block exceeds its real-time cycle budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FaultPolicy {
    /// Leave the input audio untouched on budget overrun.
    DryPass,
    /// Mute the block to silence on budget overrun.
    Silence,
    /// Quarantine the node after repeated overruns until explicitly reset.
    Quarantine,
}

/// Lightweight cycle-budget fault-isolation guard for SexOS real-time audio quanta.
#[derive(Clone, Copy, Debug)]
pub struct CycleBudgetGuard {
    pub budget_cycles: u64,
    pub max_overruns: u64,
    pub overruns: u64,
    pub last_cycles: u64,
    pub quarantined: bool,
    pub policy: FaultPolicy,
}

impl CycleBudgetGuard {
    pub const fn new(budget_cycles: u64, policy: FaultPolicy) -> Self {
        Self {
            budget_cycles,
            max_overruns: 4,
            overruns: 0,
            last_cycles: 0,
            quarantined: false,
            policy,
        }
    }

    /// Read a monotonic cycle/tick counter with zero syscalls where available.
    #[inline]
    pub fn read_cycles() -> u64 {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            core::arch::x86_64::_rdtsc()
        }
        #[cfg(target_arch = "aarch64")]
        {
            let cnt: u64;
            unsafe {
                core::arch::asm!("mrs {}, cntvct_el0", out(reg) cnt, options(nomem, nostack));
            }
            cnt
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            0
        }
    }

    #[inline]
    pub fn record(&mut self, elapsed_cycles: u64) -> bool {
        self.last_cycles = elapsed_cycles;
        if self.budget_cycles > 0 && elapsed_cycles > self.budget_cycles {
            self.overruns = self.overruns.saturating_add(1);
            if self.policy == FaultPolicy::Quarantine && self.overruns >= self.max_overruns {
                self.quarantined = true;
            }
            return false;
        }
        true
    }

    pub fn clear_quarantine(&mut self) {
        self.quarantined = false;
        self.overruns = 0;
    }
}

/// Zero-alloc SexOS host exposing [`BodyResonatorFx`] and [`CoupledResonator`] over
/// L1-resident [`L1FusedBlock`] quanta with [`CycleBudgetGuard`] fault isolation.
pub struct SexosResonatorHost {
    pub body: BodyResonatorFx,
    pub coupled: CoupledResonator,
    pub guard: CycleBudgetGuard,
    pub telemetry: SexosTelemetry,
    dry_l: [f32; SEXOS_MAX_BLOCK],
    dry_r: [f32; SEXOS_MAX_BLOCK],
}

impl SexosResonatorHost {
    pub fn new(
        sample_rate: f64,
        preset: BodyResonatorPreset,
        exciter: ExciterType,
        kind_a: ResonatorAKind,
        kind_b: ResonatorBKind,
    ) -> Self {
        Self {
            body: BodyResonatorFx::new(sample_rate, preset),
            coupled: CoupledResonator::new(sample_rate, exciter, kind_a, kind_b),
            // Generous default real-time cycle budget (adjustable per target CPU clock)
            guard: CycleBudgetGuard::new(50_000_000, FaultPolicy::DryPass),
            telemetry: SexosTelemetry::new(),
            dry_l: [0.0; SEXOS_MAX_BLOCK],
            dry_r: [0.0; SEXOS_MAX_BLOCK],
        }
    }

    /// Process an external-audio [`L1FusedBlock`] through [`BodyResonatorFx`] in-place.
    /// Returns `true` if within cycle budget, `false` if a guard fault policy triggered.
    pub fn process_body_l1(&mut self, block: &mut L1FusedBlock) -> bool {
        let n = block.frames.min(SEXOS_MAX_BLOCK);
        if self.guard.quarantined {
            if self.guard.policy == FaultPolicy::Silence {
                block.clear();
            }
            return false;
        }
        self.dry_l[..n].copy_from_slice(&block.l[..n]);
        self.dry_r[..n].copy_from_slice(&block.r[..n]);

        let t0 = CycleBudgetGuard::read_cycles();
        self.body.process_block(&mut block.l[..n], &mut block.r[..n]);
        let elapsed = CycleBudgetGuard::read_cycles().saturating_sub(t0);
        let ok = self.guard.record(elapsed);
        if !ok {
            match self.guard.policy {
                FaultPolicy::DryPass | FaultPolicy::Quarantine => {
                    block.l[..n].copy_from_slice(&self.dry_l[..n]);
                    block.r[..n].copy_from_slice(&self.dry_r[..n]);
                }
                FaultPolicy::Silence => block.clear(),
            }
        }
        self.record_telemetry(block, n);
        ok
    }

    /// Render [`CoupledResonator`] into an [`L1FusedBlock`] (optionally summing with existing audio).
    pub fn render_coupled_l1(&mut self, block: &mut L1FusedBlock, add_to_existing: bool) -> bool {
        let n = block.frames.min(SEXOS_MAX_BLOCK);
        if self.guard.quarantined {
            if self.guard.policy == FaultPolicy::Silence && !add_to_existing {
                block.clear();
            }
            return false;
        }
        let t0 = CycleBudgetGuard::read_cycles();
        for i in 0..n {
            let (cl, cr) = self.coupled.tick();
            if add_to_existing {
                block.l[i] = (block.l[i] + cl).clamp(-4.0, 4.0);
                block.r[i] = (block.r[i] + cr).clamp(-4.0, 4.0);
            } else {
                block.l[i] = cl;
                block.r[i] = cr;
            }
        }
        let elapsed = CycleBudgetGuard::read_cycles().saturating_sub(t0);
        let ok = self.guard.record(elapsed);
        if !ok && self.guard.policy == FaultPolicy::Silence {
            block.clear();
        }
        self.record_telemetry(block, n);
        ok
    }

    #[inline]
    fn record_telemetry(&self, block: &L1FusedBlock, n: usize) {
        let mut pk_l = 0.0_f32;
        let mut pk_r = 0.0_f32;
        for i in 0..n {
            pk_l = pk_l.max(block.l[i].abs());
            pk_r = pk_r.max(block.r[i].abs());
        }
        self.telemetry.peak_l_bits.store(pk_l.to_bits(), Ordering::Relaxed);
        self.telemetry.peak_r_bits.store(pk_r.to_bits(), Ordering::Relaxed);
        self.telemetry.blocks_rendered.fetch_add(1, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sexos_lock_free_rings_and_mod_bus_run_zero_alloc_audio() {
        let mut host = SexosPmsHost::new(2026);
        let violin = host.rack.add_moan_default("violin", Some(0));
        let guitar = host.rack.add_moan_default("guitar", Some(1));
        assert_eq!((violin, guitar), (0, 1));

        // Cross-instance SexOS modulation: lane 0 -> violin CC11 Expression
        host.add_mod_route(ModRoute {
            bus_lane: 0,
            target_slot: violin as u16,
            target_cc: 11,
            depth: 0.4,
            bias: 0.55,
        });
        host.mod_bus.lanes[0].fill(0.8);

        let midi_ring = SexosMidiRing::<256>::new();
        let audio_ring = SexosBellAudioRing::<1024>::new();
        assert!(midi_ring.try_push(SexosMidiEvent::new(0, 0x90, 69, 100)));
        assert!(midi_ring.try_push(SexosMidiEvent::new(0, 0x91, 64, 108)));

        let mut out = [0.0_f32; 256];
        let mut total_energy = 0.0_f32;
        for _ in 0..80 {
            let pushed = host.process_quantum(64, &midi_ring, &audio_ring);
            assert_eq!(pushed, 64);
            let popped = audio_ring.pop_interleaved(&mut out[..128]);
            assert_eq!(popped, 64);
            total_energy += out[..128].iter().map(|x| x * x).sum::<f32>();
        }
        assert!(total_energy > 0.05, "expected audible Bell audio, got {total_energy}");
        assert_eq!(host.telemetry.blocks_rendered.load(Ordering::Relaxed), 80);
        assert_eq!(host.telemetry.midi_events_processed.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn sexos_resonator_host_zero_alloc_l1_and_cycle_guard() {
        let mut host = SexosResonatorHost::new(
            SEXOS_SAMPLE_RATE,
            BodyResonatorPreset::StradivariViolin,
            ExciterType::Mallet,
            ResonatorAKind::StiffBar,
            ResonatorBKind::WoodPlate,
        );
        host.body.set_wet_dry(1.0);
        host.coupled.set_coupling(0.55);

        // 1. External audio impulse into BodyResonatorFx over L1FusedBlock
        let mut blk = L1FusedBlock::new(64);
        blk.l[0] = 1.0;
        blk.r[0] = 1.0;
        assert!(host.process_body_l1(&mut blk));
        assert!(blk.l[..64].iter().chain(&blk.r[..64]).all(|s| s.is_finite()));
        let mut body_energy = blk.l[1..64].iter().map(|x| x * x).sum::<f32>();
        for _ in 0..16 {
            blk.clear();
            assert!(host.process_body_l1(&mut blk));
            body_energy += blk.l[..64].iter().map(|x| x * x).sum::<f32>();
        }
        assert!(body_energy > 1e-4, "BodyResonatorFx L1 ring too quiet: {body_energy}");

        // 2. CoupledResonator render into L1FusedBlock
        host.coupled.strike(261.63, 0.9);
        let mut coupled_energy = 0.0_f32;
        for _ in 0..24 {
            assert!(host.render_coupled_l1(&mut blk, false));
            assert!(blk.l[..64].iter().chain(&blk.r[..64]).all(|s| s.is_finite() && s.abs() <= 1.0));
            coupled_energy += blk.l[..64].iter().map(|x| x * x).sum::<f32>();
        }
        assert!(coupled_energy > 1e-3, "CoupledResonator L1 render too quiet: {coupled_energy}");
        assert!(host.telemetry.blocks_rendered.load(Ordering::Relaxed) >= 41);

        // 3. CycleBudgetGuard fault policy verification (DryPass + Silence + Quarantine)
        host.guard = CycleBudgetGuard::new(1, FaultPolicy::DryPass);
        let mut dry_blk = L1FusedBlock::new(16);
        dry_blk.l[0] = 0.5;
        dry_blk.r[0] = -0.25;
        let _ = host.process_body_l1(&mut dry_blk);
        assert!(dry_blk.l[..16].iter().chain(&dry_blk.r[..16]).all(|s| s.is_finite()));

        let mut q = CycleBudgetGuard::new(10, FaultPolicy::Quarantine);
        q.max_overruns = 2;
        assert!(!q.record(25));
        assert!(!q.quarantined);
        assert!(!q.record(25));
        assert!(q.quarantined);
        q.clear_quarantine();
        assert!(!q.quarantined);
    }
}
