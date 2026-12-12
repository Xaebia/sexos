//! Zero-dependency C-ABI WebAssembly real-time bridge for `AudioWorklet`.
//!
//! Compiled only on `wasm32` targets. Runs single-threaded on the browser's
//! `AudioWorkletGlobalScope` audio thread, rendering up to 128-sample stereo
//! blocks directly from [`crate::suite::Suite`].

use core::cell::UnsafeCell;

use crate::suite::{Suite, CATALOG};

const MAX_BLOCK: usize = 128;

struct WasmCell<T>(UnsafeCell<T>);

// SAFETY: `wasm32-unknown-unknown` without atomics is strictly single-threaded
// inside each `AudioWorkletGlobalScope`.
unsafe impl<T> Sync for WasmCell<T> {}

impl<T> WasmCell<T> {
    const fn new(val: T) -> Self {
        Self(UnsafeCell::new(val))
    }

    #[inline]
    #[allow(clippy::mut_from_ref)]
    unsafe fn get_mut(&self) -> &mut T {
        &mut *self.0.get()
    }

    #[inline]
    fn as_ptr(&self) -> *const T {
        self.0.get()
    }
}

static SUITE: WasmCell<Option<Suite>> = WasmCell::new(None);
static OUT_L: WasmCell<[f32; MAX_BLOCK]> = WasmCell::new([0.0; MAX_BLOCK]);
static OUT_R: WasmCell<[f32; MAX_BLOCK]> = WasmCell::new([0.0; MAX_BLOCK]);

#[inline]
fn with_suite(f: impl FnOnce(&mut Suite)) {
    // SAFETY: Single-threaded wasm32 audio thread; no re-entrant calls.
    if let Some(suite) = unsafe { SUITE.get_mut().as_mut() } {
        f(suite);
    }
}

/// Initialize the global [`Suite`] at `sample_rate` Hz (default: `classical_guitar`).
#[no_mangle]
pub extern "C" fn pms_init(sample_rate: f64) {
    let fs = if sample_rate.is_finite() && sample_rate >= 8_000.0 && sample_rate <= 384_000.0 {
        sample_rate
    } else {
        48_000.0
    };
    let suite = Suite::new("classical_guitar", fs, 2026)
        .or_else(|| CATALOG.first().and_then(|d| Suite::new(d.id, fs, 2026)));
    // SAFETY: Single-threaded wasm32 audio thread.
    unsafe {
        *SUITE.get_mut() = suite;
        OUT_L.get_mut().fill(0.0);
        OUT_R.get_mut().fill(0.0);
    }
}

/// Switch the loaded instrument to `CATALOG[program_idx]`.
#[no_mangle]
pub extern "C" fn pms_load_program(program_idx: u32) {
    if let Some(def) = CATALOG.get(program_idx as usize) {
        with_suite(|s| s.load(def));
    }
}

/// Trigger a MIDI Note On (`note` 0..127, `vel` 0..127).
#[no_mangle]
pub extern "C" fn pms_note_on(note: u8, vel: u8) {
    with_suite(|s| s.note_on(note & 127, vel & 127));
}

/// Trigger a MIDI Note Off with release velocity (`note` 0..127, `rel_vel` 0..127).
#[no_mangle]
pub extern "C" fn pms_note_off(note: u8, rel_vel: u8) {
    with_suite(|s| s.midi(&[0x80, note & 127, rel_vel & 127]));
}

/// Send a MIDI Control Change (`cc` 0..127, `val` 0..127).
#[no_mangle]
pub extern "C" fn pms_cc(cc: u8, val: u8) {
    with_suite(|s| s.cc(cc & 127, val & 127));
}

/// Send a 14-bit MIDI Pitch Bend (`val14` 0..16383, center = 8192).
#[no_mangle]
pub extern "C" fn pms_pitch_bend(val14: u16) {
    with_suite(|s| s.pitch_bend(val14.min(16383)));
}

/// Immediately silence all sounding voices.
#[no_mangle]
pub extern "C" fn pms_panic() {
    with_suite(|s| s.panic());
}

/// Render `n` stereo samples (clamped to 128) into the static `OUT_L` / `OUT_R` buffers.
#[no_mangle]
pub extern "C" fn pms_render(n: usize) {
    let len = n.min(MAX_BLOCK);
    if len == 0 {
        return;
    }
    // SAFETY: Single-threaded wasm32 audio thread; disjoint static buffers.
    let (out_l, out_r) = unsafe { (&mut OUT_L.get_mut()[..len], &mut OUT_R.get_mut()[..len]) };
    if let Some(suite) = unsafe { SUITE.get_mut().as_mut() } {
        suite.render(out_l, out_r);
    } else {
        out_l.fill(0.0);
        out_r.fill(0.0);
    }
}

/// Pointer to the left-channel output buffer (`[f32; 128]`) in WASM linear memory.
#[no_mangle]
pub extern "C" fn pms_out_l_ptr() -> *const f32 {
    OUT_L.as_ptr() as *const f32
}

/// Pointer to the right-channel output buffer (`[f32; 128]`) in WASM linear memory.
#[no_mangle]
pub extern "C" fn pms_out_r_ptr() -> *const f32 {
    OUT_R.as_ptr() as *const f32
}
