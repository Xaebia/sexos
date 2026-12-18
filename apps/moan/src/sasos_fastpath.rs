// SPDX-License-Identifier: GPL-3.0-only
//! SexOS SASOS Real-Time Audio Fast-Path (`#![no_std]`, zero audio-thread allocations).
//!
//! Wires together:
//! - [`moan_core::sexos_rt::SasosDmaRing<128>`] + [`L1Block32`] (32-frame L1d-hot block)
//!   + [`FnDoorbell`] calling `sex_pdx::pdx_call(SLOT_BELL, OP_PLAY, 0, 0, 0)` on SexOS.
//! - [`moan_vibe_forge::VibeForgePkuHost`] (`SasosPluginDomain` + `SasosPluginArena<32, 32>` /
//!   `SasosPluginArena<ARENA_FRAMES, ARENA_EVENTS>`, strictly with `moan-core/sexos-pku` OFF per
//!   `ARCHITECTURE.md` §1.8's ring-3 `WRPKRU` audit ban).
//! - [`moan_modular::PatchGraph::process_quantum(32)`] + [`ScopeTelemetrySnapshot`] ->
//!   `sex_pdx::uiir::Producer` lock-free telemetry publishing.

use alloc::string::String;
use alloc::vec;
use core::sync::atomic::{AtomicU64, Ordering};

use moan_core::sasos_sandbox::{
    CycleCounter, DomainCallOutcome, DomainFault, FaultPolicy, HwCycleCounter, PkuKey,
    SasosPluginArena, SasosPluginDomain,
};
use moan_core::sexos_rt::{Doorbell, FnDoorbell, L1Block32, SasosDmaRing, QUANTUM_32};
use moan_core::Frame;
use moan_modular::{ModuleKind, PatchGraph, ScopeTelemetrySnapshot};
use moan_vibe_forge::{
    validate_program, ForgeKind, ForgeOp, ForgeParamSpec, ForgeProgram, ParamCurve,
    VibeForgePkuHost, VibeForgeVm, DEFAULT_FUEL_LIMIT,
};

/// Number of stereo frames in the live SexOS SASOS DMA ring (`4 x 32` = 2.67 ms at 48 kHz).
pub const SASOS_RING_FRAMES: usize = 128;

/// UiIR record kind tag (`"MODS"`) for modular scope & vactrol telemetry frames.
pub const KIND_MODULAR_SCOPE: u64 = 0x4D4F_4453;

/// Default cycle budget per 32-sample quantum (`40_000` cycles = ~11.4 us at 3.5 GHz).
pub const VIBE_FORGE_QUANTUM_BUDGET_CYCLES: u64 = 40_000;

/// Constructs the SexOS Bell doorbell (`SLOT_BELL`, `sound_ring::OP_PLAY`) when built
/// with `--features sexos`, or invokes the provided host fallback counter/callback.
#[cfg(feature = "sexos")]
pub fn make_bell_doorbell() -> FnDoorbell<impl Fn()> {
    FnDoorbell(|| {
        let _ = sex_pdx::pdx_call(
            sex_pdx::SLOT_BELL,
            sex_pdx::sound_ring::OP_PLAY,
            0,
            0,
            0,
        );
    })
}

/// Host mock/fallback doorbell counter for testing `SasosDmaRing` + `FnDoorbell`
/// outside the SexOS microkernel.
#[cfg(not(feature = "sexos"))]
pub fn make_host_mock_doorbell<'a>(rings: &'a AtomicU64) -> FnDoorbell<impl Fn() + 'a> {
    FnDoorbell(move || {
        rings.fetch_add(1, Ordering::Release);
    })
}

/// Packs a [`ScopeTelemetrySnapshot`] into two compact 64-bit UiIR payload words:
/// - `word0`: `[peak_l_q15:16 | peak_r_q15:16 | led0:8 | led1:8 | led2:8 | led3:8]`
/// - `word1`: `[led4:8 | led5:8 | led6:8 | led7:8 | wave_q0:8 | wave_q1:8 | wave_q2:8 | wave_q3:8]`
#[inline]
pub fn pack_scope_telemetry(snap: &ScopeTelemetrySnapshot) -> (u64, u64) {
    let q15 = |v: f32| -> u64 {
        let clamped = if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 };
        (clamped * 32767.0) as u64
    };
    let q8_u = |v: f32| -> u64 {
        let clamped = if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 };
        (clamped * 255.0) as u64
    };
    let q8_s = |v: f32| -> u64 {
        let clamped = if v.is_finite() { v.clamp(-1.0, 1.0) } else { 0.0 };
        (((clamped * 0.5 + 0.5) * 255.0) as u64) & 0xFF
    };

    let mut w0 = q15(snap.peak_l) | (q15(snap.peak_r) << 16);
    for (i, &led) in snap.vactrol_led.iter().take(4).enumerate() {
        w0 |= q8_u(led) << (32 + i * 8);
    }

    let mut w1 = 0u64;
    for (i, &led) in snap.vactrol_led.iter().skip(4).take(4).enumerate() {
        w1 |= q8_u(led) << (i * 8);
    }
    for i in 0..4 {
        let idx = (snap.write_cursor as usize + i * 32) & 127;
        w1 |= q8_s(snap.waveform[idx]) << (32 + i * 8);
    }
    (w0, w1)
}

/// Unpacks `(peak_l, peak_r)` normalized `[0.0, 1.0]` and 4 LEDs from `word0`.
#[inline]
pub fn unpack_scope_telemetry_word0(word0: u64) -> (f32, f32, [f32; 4]) {
    let peak_l = ((word0 & 0xFFFF) as f32) / 32767.0;
    let peak_r = (((word0 >> 16) & 0xFFFF) as f32) / 32767.0;
    let leds = [
        (((word0 >> 32) & 0xFF) as f32) / 255.0,
        (((word0 >> 40) & 0xFF) as f32) / 255.0,
        (((word0 >> 48) & 0xFF) as f32) / 255.0,
        (((word0 >> 56) & 0xFF) as f32) / 255.0,
    ];
    (peak_l, peak_r, leds)
}

/// Builds a default `#![no_std]` Vibe Forge stereo saturation/warmth insert program
/// (soft `tanh` + subtle drive parameter `0..1`, zero `std` compiler needed).
pub fn default_vibe_forge_insert_program() -> ForgeProgram {
    ForgeProgram {
        id: String::from("sexos.vibe.warmth_insert"),
        name: String::from("SASOS Warmth Insert"),
        kind: ForgeKind::Effect,
        param_meta: vec![ForgeParamSpec::new(
            "Drive",
            0.5,
            2.5,
            1.1,
            ParamCurve::Linear,
            "x",
        )],
        ops: vec![
            ForgeOp::LoadParam { dst: 2, param: 0 },
            ForgeOp::LoadInputL { dst: 0 },
            ForgeOp::LoadInputR { dst: 1 },
            ForgeOp::Mul { dst: 0, a: 0, b: 2 },
            ForgeOp::Mul { dst: 1, a: 1, b: 2 },
            ForgeOp::Tanh { dst: 0, src: 0 },
            ForgeOp::Tanh { dst: 1, src: 1 },
            ForgeOp::MixOutL { src: 0 },
            ForgeOp::MixOutR { src: 1 },
        ],
        fuel_limit: DEFAULT_FUEL_LIMIT,
    }
}

/// Page-aligned 4 KiB UiIR ring + cursor backing pages for local/in-process or
/// BOOT-paired `sex_pdx::uiir::Producer` telemetry publishing.
#[cfg(feature = "sexos")]
#[repr(C, align(4096))]
pub struct UiirBackingPages {
    pub ring: [u8; sex_pdx::uiir::RING_BYTES],
    pub cursor: [u8; sex_pdx::uiir::CURSOR_BYTES],
}

#[cfg(feature = "sexos")]
impl UiirBackingPages {
    pub const fn new() -> Self {
        Self {
            ring: [0u8; sex_pdx::uiir::RING_BYTES],
            cursor: [0u8; sex_pdx::uiir::CURSOR_BYTES],
        }
    }
}

/// Lock-free telemetry publisher bridging [`ScopeTelemetrySnapshot`] into `sex_pdx::uiir::Producer`
/// on SexOS (or an equivalent lock-free atomic snapshot mirror on host builds).
pub struct UiirScopeTelemetryPublisher {
    #[cfg(feature = "sexos")]
    producer: Option<sex_pdx::uiir::Producer>,
    #[cfg(feature = "sexos")]
    local_pages: alloc::boxed::Box<UiirBackingPages>,
    last_word0: AtomicU64,
    last_word1: AtomicU64,
    published_epochs: AtomicU64,
}

impl UiirScopeTelemetryPublisher {
    /// Creates a telemetry publisher. On SexOS, attaches to the BOOT-granted
    /// Display UiIR producer if available, otherwise attaches `sex_pdx::uiir::Producer`
    /// to page-aligned local UiIR ring/cursor pages (zero RT allocations).
    pub fn new() -> Self {
        #[cfg(feature = "sexos")]
        {
            let mut local_pages = alloc::boxed::Box::new(UiirBackingPages::new());
            let producer = match sex_pdx::uiir_producer(sex_pdx::uiir::DISPLAY_PD) {
                Ok(p) => Some(p),
                Err(_) => {
                    // Attach to local 4 KiB UiIR pages so producer push/commit still works
                    // cleanly until BOOT pairs a dedicated Moan->Display UiIR stream.
                    let ring_ptr = local_pages.ring.as_mut_ptr();
                    let cur_ptr = local_pages.cursor.as_ptr();
                    Some(unsafe { sex_pdx::uiir::Producer::attach(ring_ptr, cur_ptr) })
                }
            };
            Self {
                producer,
                local_pages,
                last_word0: AtomicU64::new(0),
                last_word1: AtomicU64::new(0),
                published_epochs: AtomicU64::new(0),
            }
        }
        #[cfg(not(feature = "sexos"))]
        {
            Self {
                last_word0: AtomicU64::new(0),
                last_word1: AtomicU64::new(0),
                published_epochs: AtomicU64::new(0),
            }
        }
    }

    /// Publishes `snap` lock-free to the UiIR stream (and updates the atomic readback words).
    pub fn publish(&mut self, snap: &ScopeTelemetrySnapshot) -> u64 {
        let (w0, w1) = pack_scope_telemetry(snap);
        self.last_word0.store(w0, Ordering::Release);
        self.last_word1.store(w1, Ordering::Release);

        #[cfg(feature = "sexos")]
        if let Some(prod) = &mut self.producer {
            if prod.push(KIND_MODULAR_SCOPE, w0).is_err() {
                // Local ring full without external consumer: advance local cursor cleanly
                // only for local pages; for BOOT-paired rings simply skip this epoch.
                let _ = &self.local_pages;
                return self.published_epochs.load(Ordering::Relaxed);
            }
            let _ = prod.push(KIND_MODULAR_SCOPE + 1, w1);
            let epoch = prod.commit();
            self.published_epochs.store(epoch, Ordering::Release);
            return epoch;
        }

        self.published_epochs.fetch_add(1, Ordering::Release) + 1
    }

    #[inline]
    pub fn last_words(&self) -> (u64, u64) {
        (
            self.last_word0.load(Ordering::Acquire),
            self.last_word1.load(Ordering::Acquire),
        )
    }

    #[inline]
    pub fn published_epochs(&self) -> u64 {
        self.published_epochs.load(Ordering::Acquire)
    }
}

impl Default for UiirScopeTelemetryPublisher {
    fn default() -> Self {
        Self::new()
    }
}

/// Complete `#![no_std]` SexOS SASOS audio fast-path engine:
/// 1. Runs `PatchGraph::process_quantum(32)`
/// 2. Extracts the 32-frame stereo master output into [`L1Block32`]
/// 3. Runs [`VibeForgePkuHost`] (`SasosPluginDomain` + `SasosPluginArena<32, 32>` /
///    `VibeForgeVm`) with `moan-core/sexos-pku` OFF
/// 4. Pushes the L1 block into [`SasosDmaRing<128>`] using [`Doorbell`]
/// 5. Publishes [`ScopeTelemetrySnapshot`] via [`UiirScopeTelemetryPublisher`]
pub struct SasosAudioFastPath {
    pub dma_ring: SasosDmaRing<SASOS_RING_FRAMES>,
    pub l1_block: L1Block32,
    pub pku_host: VibeForgePkuHost,
    pub quantum_domain: SasosPluginDomain,
    pub quantum_arena: alloc::boxed::Box<SasosPluginArena<QUANTUM_32, 32>>,
    pub vm: VibeForgeVm,
    pub vm_program: ForgeProgram,
    pub insert_enabled: bool,
    pub last_scope: ScopeTelemetrySnapshot,
    pub telemetry: UiirScopeTelemetryPublisher,
    pub last_outcome: DomainCallOutcome,
}

impl SasosAudioFastPath {
    /// Initializes the pre-allocated SASOS fast-path structures off the audio thread.
    pub fn new(sample_rate: f32) -> Self {
        let vm_program = default_vibe_forge_insert_program();
        let _ = validate_program(&vm_program);
        let mut vm = VibeForgeVm::new(sample_rate);
        vm.load_program_meta(&vm_program);
        vm.snap_params();

        let pku_host = VibeForgePkuHost::new(
            10,
            VIBE_FORGE_QUANTUM_BUDGET_CYCLES,
            FaultPolicy::DryPass,
        );
        let quantum_domain = SasosPluginDomain::new(
            11,
            PkuKey::KERNEL,
            PkuKey::UNTRUSTED_PLUGIN,
            PkuKey::SHARED_AUDIO,
            VIBE_FORGE_QUANTUM_BUDGET_CYCLES,
            FaultPolicy::DryPass,
        );

        Self {
            dma_ring: SasosDmaRing::new(),
            l1_block: L1Block32::new(),
            pku_host,
            quantum_domain,
            quantum_arena: alloc::boxed::Box::new(SasosPluginArena::new()),
            vm,
            vm_program,
            insert_enabled: true,
            last_scope: ScopeTelemetrySnapshot::default(),
            telemetry: UiirScopeTelemetryPublisher::new(),
            last_outcome: DomainCallOutcome::Ok { elapsed_cycles: 0 },
        }
    }

    /// Processes a single 32-frame quantum through `PatchGraph`, runs the optional
    /// PKU-sandboxed `VibeForgeVm` insert inside `SasosPluginArena<32, 32>`, writes
    /// the L1-fused block into `SasosDmaRing<128>` with `doorbell`, and publishes
    /// `ScopeTelemetrySnapshot` to `UiirScopeTelemetryPublisher`.
    ///
    /// Performs **zero heap allocations** when `rack` is compiled.
    pub fn process_quantum_32<D: Doorbell, C: CycleCounter>(
        &mut self,
        rack: &mut PatchGraph,
        doorbell: &D,
        clock: &C,
    ) -> usize {
        // 1. Modular West Coast / Eurorack 32-sample quantum (zero alloc)
        rack.process_quantum(QUANTUM_32);

        // 2. Copy MasterOut stereo frames into L1-aligned 256-byte block
        self.l1_block.clear();
        if let Some(master_node) = rack.nodes.iter().find(|n| n.kind == ModuleKind::MasterOut) {
            for f in 0..QUANTUM_32 {
                let s = master_node.module.master_frame(f).unwrap_or([0.0, 0.0]);
                self.l1_block.left[f] = s[0];
                self.l1_block.right[f] = s[1];
            }
        }

        // 3. Optional PKU-sandboxed Vibe Forge insert using SasosPluginArena<32, 32>
        //    (moan-core/sexos-pku is OFF in ring-3 binaries; uses kernel-safe simulation)
        if self.insert_enabled {
            self.quantum_arena
                .load_input(&self.l1_block.left, &self.l1_block.right);
            self.quantum_arena.clear_events();
            let vm = &mut self.vm;
            let prog = &self.vm_program;
            let outcome = self
                .quantum_domain
                .invoke(&mut self.quantum_arena, clock, |arena| {
                    let n = arena.active_frames.min(QUANTUM_32);
                    let res = vm.process_quantum(
                        prog,
                        &arena.in_left[..n],
                        &arena.in_right[..n],
                        &mut arena.out_left[..n],
                        &mut arena.out_right[..n],
                    );
                    if res.fuel_tripped {
                        return Err(DomainFault::PluginError(-1));
                    }
                    Ok(())
                });
            self.last_outcome = outcome;
            self.l1_block
                .left
                .copy_from_slice(&self.quantum_arena.out_left);
            self.l1_block
                .right
                .copy_from_slice(&self.quantum_arena.out_right);
        }

        // 4. Write L1d-hot 32-frame block into zero-copy DMA ring & ring doorbell
        let written = self.dma_ring.write_block(&self.l1_block, doorbell);

        // 5. Publish ScopeTelemetrySnapshot lock-free via UiIR
        self.last_scope = *rack.telemetry_snapshot();
        self.telemetry.publish(&self.last_scope);

        written
    }

    /// Runs [`VibeForgePkuHost::process_sandboxed`] over a stereo block using `HwCycleCounter`.
    pub fn process_vibe_pku_hw(
        &mut self,
        in_l: &[f32],
        in_r: &[f32],
        out_l: &mut [f32],
        out_r: &mut [f32],
    ) -> DomainCallOutcome {
        let clock = HwCycleCounter;
        let outcome = self.pku_host.process_sandboxed(
            &mut self.vm,
            &self.vm_program,
            in_l,
            in_r,
            out_l,
            out_r,
            &clock,
        );
        self.last_outcome = outcome;
        outcome
    }

    /// Drains `out.len()` stereo i16 frames from the `SasosDmaRing<128>` for `sex_app::sound::Sound`.
    #[inline]
    pub fn drain_i16(&self, out: &mut [Frame]) -> usize {
        self.dma_ring.read_quantum_i16(out)
    }
}
