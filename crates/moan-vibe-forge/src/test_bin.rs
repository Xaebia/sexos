// SPDX-License-Identifier: GPL-3.0-only
//! Live 8-slot A/B Test Bin with lock-free atomic slot switching and 10 ms
//! equal-power crossfade (`zero heap allocations` on the audio thread).

use std::array;
use std::f32::consts::FRAC_PI_2;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use crate::engine_traits::{BlockEffect, BlockInstrument};

use crate::host::{VibeForgeEffect, VibeForgeInstrument};
use crate::opcodes::{ForgeKind, ForgeProgram, ValidationError, MAX_SAMPLE_RATE, MIN_SAMPLE_RATE};

/// Number of live A/B comparison slots in [`TestBin`].
pub const TEST_BIN_SLOTS: usize = 8;
const SCRATCH_LEN: usize = 128;

/// Pre-allocated slot holding either an instrument or stereo effect instance.
#[derive(Clone, Debug)]
pub enum VibeForgeSlot {
    Instrument(VibeForgeInstrument),
    Effect(VibeForgeEffect),
}

impl VibeForgeSlot {
    pub fn from_program(program: ForgeProgram, sample_rate: f32) -> Result<Self, ValidationError> {
        match program.kind {
            ForgeKind::Instrument => Ok(Self::Instrument(VibeForgeInstrument::new(
                program,
                sample_rate,
            )?)),
            ForgeKind::Effect => Ok(Self::Effect(VibeForgeEffect::new(program, sample_rate)?)),
        }
    }

    pub fn program(&self) -> &ForgeProgram {
        match self {
            Self::Instrument(inst) => inst.program(),
            Self::Effect(fx) => fx.program(),
        }
    }

    pub fn set_param(&mut self, index: usize, norm: f32) {
        match self {
            Self::Instrument(inst) => inst.set_param(index, norm),
            Self::Effect(fx) => fx.set_param(index, norm),
        }
    }

    pub fn set_bpm(&mut self, bpm: f32) {
        match self {
            Self::Instrument(inst) => inst.set_bpm(bpm),
            Self::Effect(fx) => fx.set_bpm(bpm),
        }
    }

    pub fn note_on(&mut self, pitch: u8, vel: u8) {
        if let Self::Instrument(inst) = self {
            inst.note_on(pitch, vel);
        }
    }

    pub fn note_off(&mut self, pitch: u8) {
        if let Self::Instrument(inst) = self {
            inst.note_off(pitch);
        }
    }

    pub fn control(&mut self, number: u8, value: u16) {
        if let Self::Instrument(inst) = self {
            inst.control(number, value);
        }
    }

    pub fn all_notes_off(&mut self) {
        if let Self::Instrument(inst) = self {
            inst.all_notes_off();
        }
    }

    pub fn reset(&mut self) {
        match self {
            Self::Instrument(inst) => inst.reset(),
            Self::Effect(fx) => fx.reset(),
        }
    }

    #[inline]
    pub fn process_block(
        &mut self,
        in_l: &[f32],
        in_r: &[f32],
        out_l: &mut [f32],
        out_r: &mut [f32],
    ) {
        let n = in_l.len().min(in_r.len()).min(out_l.len()).min(out_r.len());
        match self {
            Self::Instrument(inst) => inst.render_block(&mut out_l[..n], &mut out_r[..n]),
            Self::Effect(fx) => fx.process(&in_l[..n], &in_r[..n], &mut out_l[..n], &mut out_r[..n]),
        }
    }
}

/// Live 8-slot A/B Test Bin with click-free 10 ms equal-power crossfades.
#[derive(Debug)]
pub struct TestBin {
    slots: [Option<VibeForgeSlot>; TEST_BIN_SLOTS],
    active_slot: Arc<AtomicUsize>,
    current_slot: usize,
    prev_slot: Option<usize>,
    crossfade_pos: usize,
    crossfade_len: usize,
    sample_rate: f32,
}

impl TestBin {
    /// Creates an empty 8-slot A/B Test Bin configured for `sample_rate`.
    pub fn new(sample_rate: f32) -> Self {
        let sr = if sample_rate.is_finite() {
            sample_rate.clamp(MIN_SAMPLE_RATE, MAX_SAMPLE_RATE)
        } else {
            48_000.0
        };
        let xfade_len = ((0.010 * sr).round() as usize).max(16);
        Self {
            slots: array::from_fn(|_| None),
            active_slot: Arc::new(AtomicUsize::new(0)),
            current_slot: 0,
            prev_slot: None,
            crossfade_pos: xfade_len,
            crossfade_len: xfade_len,
            sample_rate: sr,
        }
    }

    /// Returns a lock-free handle allowing UI/MCP threads to switch slots atomically.
    pub fn active_slot_handle(&self) -> Arc<AtomicUsize> {
        Arc::clone(&self.active_slot)
    }

    /// Atomically requests switching to `slot` (`0..8`), clamped if out of range.
    pub fn select_slot(&self, slot: usize) {
        self.active_slot
            .store(slot.min(TEST_BIN_SLOTS - 1), Ordering::Release);
    }

    /// Returns the currently selected target slot index (`0..8`).
    pub fn selected_slot(&self) -> usize {
        self.active_slot.load(Ordering::Acquire).min(TEST_BIN_SLOTS - 1)
    }

    /// Returns true if a crossfade transition is currently in progress.
    pub fn is_crossfading(&self) -> bool {
        self.prev_slot.is_some() && self.crossfade_pos < self.crossfade_len
    }

    pub fn crossfade_len(&self) -> usize {
        self.crossfade_len
    }

    /// Compiles and loads a validated [`ForgeProgram`] into `slot` (`0..8`) off the audio thread.
    pub fn load_slot(
        &mut self,
        slot: usize,
        program: ForgeProgram,
    ) -> Result<(), ValidationError> {
        let idx = slot.min(TEST_BIN_SLOTS - 1);
        let built = VibeForgeSlot::from_program(program, self.sample_rate)?;
        self.slots[idx] = Some(built);
        Ok(())
    }

    /// Inserts a pre-built [`VibeForgeSlot`] into `slot` (`0..8`) off the audio thread.
    pub fn set_slot(&mut self, slot: usize, instance: Option<VibeForgeSlot>) {
        let idx = slot.min(TEST_BIN_SLOTS - 1);
        self.slots[idx] = instance;
    }

    pub fn slot(&self, slot: usize) -> Option<&VibeForgeSlot> {
        self.slots.get(slot).and_then(|s| s.as_ref())
    }

    pub fn slot_mut(&mut self, slot: usize) -> Option<&mut VibeForgeSlot> {
        self.slots.get_mut(slot).and_then(|s| s.as_mut())
    }

    pub fn note_on(&mut self, pitch: u8, vel: u8) {
        for s in self.slots.iter_mut().flatten() {
            s.note_on(pitch, vel);
        }
    }

    pub fn note_off(&mut self, pitch: u8) {
        for s in self.slots.iter_mut().flatten() {
            s.note_off(pitch);
        }
    }

    pub fn control(&mut self, number: u8, value: u16) {
        for s in self.slots.iter_mut().flatten() {
            s.control(number, value);
        }
    }

    pub fn set_param(&mut self, index: usize, norm: f32) {
        let target = self.selected_slot();
        if let Some(Some(s)) = self.slots.get_mut(target) {
            s.set_param(index, norm);
        }
    }

    pub fn set_bpm(&mut self, bpm: f32) {
        for s in self.slots.iter_mut().flatten() {
            s.set_bpm(bpm);
        }
    }

    pub fn reset(&mut self) {
        for s in self.slots.iter_mut().flatten() {
            s.reset();
        }
        self.prev_slot = None;
        self.crossfade_pos = self.crossfade_len;
    }

    #[inline]
    fn render_slot_slice(
        slot: Option<&mut VibeForgeSlot>,
        in_l: &[f32],
        in_r: &[f32],
        out_l: &mut [f32],
        out_r: &mut [f32],
    ) {
        let n = in_l.len().min(in_r.len()).min(out_l.len()).min(out_r.len());
        match slot {
            Some(s) => s.process_block(&in_l[..n], &in_r[..n], &mut out_l[..n], &mut out_r[..n]),
            None => {
                out_l[..n].copy_from_slice(&in_l[..n]);
                out_r[..n].copy_from_slice(&in_r[..n]);
            }
        }
    }

    /// Processes stereo audio through the active slot with click-free 10 ms
    /// equal-power crossfading on slot changes (`0` heap allocations).
    pub fn process(&mut self, in_l: &[f32], in_r: &[f32], out_l: &mut [f32], out_r: &mut [f32]) {
        let total = in_l.len().min(in_r.len()).min(out_l.len()).min(out_r.len());
        if total == 0 {
            return;
        }

        let target = self.active_slot.load(Ordering::Acquire).min(TEST_BIN_SLOTS - 1);
        if target != self.current_slot {
            self.prev_slot = Some(self.current_slot);
            self.current_slot = target;
            self.crossfade_pos = 0;
        }

        let mut old_l = [0.0_f32; SCRATCH_LEN];
        let mut old_r = [0.0_f32; SCRATCH_LEN];
        let mut new_l = [0.0_f32; SCRATCH_LEN];
        let mut new_r = [0.0_f32; SCRATCH_LEN];

        let mut offset = 0usize;
        while offset < total {
            let n = (total - offset).min(SCRATCH_LEN);
            let il = &in_l[offset..offset + n];
            let ir = &in_r[offset..offset + n];

            if let Some(prev_idx) = self.prev_slot {
                if prev_idx != self.current_slot && self.crossfade_pos < self.crossfade_len {
                    // Render both slots independently using disjoint slice access
                    Self::render_slot_slice(
                        self.slots[prev_idx].as_mut(),
                        il,
                        ir,
                        &mut old_l[..n],
                        &mut old_r[..n],
                    );
                    Self::render_slot_slice(
                        self.slots[self.current_slot].as_mut(),
                        il,
                        ir,
                        &mut new_l[..n],
                        &mut new_r[..n],
                    );

                    for i in 0..n {
                        if self.crossfade_pos < self.crossfade_len {
                            let t = self.crossfade_pos as f32 / self.crossfade_len as f32;
                            let theta = t * FRAC_PI_2;
                            let g_old = theta.cos();
                            let g_new = theta.sin();
                            out_l[offset + i] = old_l[i] * g_old + new_l[i] * g_new;
                            out_r[offset + i] = old_r[i] * g_old + new_r[i] * g_new;
                            self.crossfade_pos += 1;
                        } else {
                            out_l[offset + i] = new_l[i];
                            out_r[offset + i] = new_r[i];
                        }
                    }

                    if self.crossfade_pos >= self.crossfade_len {
                        self.prev_slot = None;
                    }
                    offset += n;
                    continue;
                } else {
                    self.prev_slot = None;
                }
            }

            Self::render_slot_slice(
                self.slots[self.current_slot].as_mut(),
                il,
                ir,
                &mut out_l[offset..offset + n],
                &mut out_r[offset..offset + n],
            );
            offset += n;
        }
    }
}
