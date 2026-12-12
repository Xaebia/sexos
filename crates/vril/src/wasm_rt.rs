//! Zero-dependency WASM AudioWorklet C-ABI runtime for VOLKER Studio.
//!
//! Exports both `volt_*` and `volker_*` symbols so the Studio Web UI can talk directly
//! to the compiled pure-Rust DSP engine with zero JS glue or wasm-bindgen overhead.

use core::cell::UnsafeCell;
use crate::acoustic_stage::{AcousticStage, MicArrayKind, RoomGeometry, RoomMaterial, StagePose};
use crate::chain::VolkerChain;
use crate::restore::{VoiceRack, TELEM_LEN as RACK_TELEM_LEN};
use crate::telemetry::{EQ_CURVE_LEN, GR_HISTORY_LEN, SC_CURVE_LEN, SCOPE_LEN};

const BLOCK_MAX: usize = 128;
const TELEMETRY_FLOATS: usize = 10 + GR_HISTORY_LEN + SCOPE_LEN + SCOPE_LEN + EQ_CURVE_LEN + SC_CURVE_LEN;

struct WasmCell<T>(UnsafeCell<T>);
unsafe impl<T> Sync for WasmCell<T> {}

impl<T> WasmCell<T> {
    const fn new(v: T) -> Self {
        Self(UnsafeCell::new(v))
    }
    #[allow(clippy::mut_from_ref)]
    fn get_mut(&self) -> &mut T {
        unsafe { &mut *self.0.get() }
    }
    fn get(&self) -> &T {
        unsafe { &*self.0.get() }
    }
}

static CHAIN: WasmCell<Option<VolkerChain>> = WasmCell::new(None);
static RACK: WasmCell<Option<VoiceRack>> = WasmCell::new(None);
static STAGE: WasmCell<Option<AcousticStage>> = WasmCell::new(None);
static STAGE_ENABLED: WasmCell<bool> = WasmCell::new(false);
static STAGE_PRESSURE: WasmCell<f32> = WasmCell::new(0.0);
static RACK_TELEM: WasmCell<[f32; RACK_TELEM_LEN]> = WasmCell::new([0.0; RACK_TELEM_LEN]);
static IN_L: WasmCell<[f32; BLOCK_MAX]> = WasmCell::new([0.0; BLOCK_MAX]);
static IN_R: WasmCell<[f32; BLOCK_MAX]> = WasmCell::new([0.0; BLOCK_MAX]);
static OUT_L: WasmCell<[f32; BLOCK_MAX]> = WasmCell::new([0.0; BLOCK_MAX]);
static OUT_R: WasmCell<[f32; BLOCK_MAX]> = WasmCell::new([0.0; BLOCK_MAX]);
static TELEM_BUF: WasmCell<[f32; TELEMETRY_FLOATS]> = WasmCell::new([0.0; TELEMETRY_FLOATS]);

fn pack_telemetry(chain: &VolkerChain) {
    let t = &chain.telemetry;
    let dst = TELEM_BUF.get_mut();
    dst[0] = t.in_peak_l;
    dst[1] = t.in_peak_r;
    dst[2] = t.out_peak_l;
    dst[3] = t.out_peak_r;
    dst[4] = t.in_rms_l;
    dst[5] = t.in_rms_r;
    dst[6] = t.out_rms_l;
    dst[7] = t.out_rms_r;
    dst[8] = t.gr_db_l;
    dst[9] = t.gr_db_r;

    let mut off = 10;
    // Unroll circular gr_history oldest -> newest
    for i in 0..GR_HISTORY_LEN {
        dst[off + i] = t.gr_history[(t.gr_write_idx + i) % GR_HISTORY_LEN];
    }
    off += GR_HISTORY_LEN;
    for i in 0..SCOPE_LEN {
        dst[off + i] = t.scope_pre[(t.scope_write_idx + i) % SCOPE_LEN];
    }
    off += SCOPE_LEN;
    for i in 0..SCOPE_LEN {
        dst[off + i] = t.scope_post[(t.scope_write_idx + i) % SCOPE_LEN];
    }
    off += SCOPE_LEN;
    dst[off..off + EQ_CURVE_LEN].copy_from_slice(&t.eq_curve_db);
    off += EQ_CURVE_LEN;
    dst[off..off + SC_CURVE_LEN].copy_from_slice(&t.sc_curve_db);
}

#[no_mangle]
pub extern "C" fn volt_init(sample_rate: f32) {
    let chain = VolkerChain::new(sample_rate);
    pack_telemetry(&chain);
    *CHAIN.get_mut() = Some(chain);
    *RACK.get_mut() = Some(VoiceRack::new(sample_rate));
    *STAGE.get_mut() = Some(AcousticStage::new(sample_rate));
    *STAGE_ENABLED.get_mut() = false;
    *STAGE_PRESSURE.get_mut() = 0.0;
}

#[no_mangle]
pub extern "C" fn volt_in_l_ptr() -> *mut f32 {
    IN_L.get_mut().as_mut_ptr()
}

#[no_mangle]
pub extern "C" fn volt_in_r_ptr() -> *mut f32 {
    IN_R.get_mut().as_mut_ptr()
}

#[no_mangle]
pub extern "C" fn volt_out_l_ptr() -> *const f32 {
    OUT_L.get().as_ptr()
}

#[no_mangle]
pub extern "C" fn volt_out_r_ptr() -> *const f32 {
    OUT_R.get().as_ptr()
}

#[no_mangle]
pub extern "C" fn volt_telemetry_ptr() -> *const f32 {
    TELEM_BUF.get().as_ptr()
}

#[no_mangle]
pub extern "C" fn volt_process(n: u32) {
    let n = (n as usize).min(BLOCK_MAX);
    let in_l = IN_L.get();
    let in_r = IN_R.get();
    let out_l = OUT_L.get_mut();
    let out_r = OUT_R.get_mut();
    out_l[..n].copy_from_slice(&in_l[..n]);
    out_r[..n].copy_from_slice(&in_r[..n]);

    let rack = RACK.get_mut().as_mut();
    let mut rack = rack;
    if let Some(r) = rack.as_mut() {
        r.process_pre(&mut out_l[..n], &mut out_r[..n]);
    }
    if let Some(chain) = CHAIN.get_mut().as_mut() {
        chain.process(&mut out_l[..n], &mut out_r[..n]);
        pack_telemetry(chain);
    }
    if *STAGE_ENABLED.get() {
        if let Some(stage) = STAGE.get_mut().as_mut() {
            stage.process_stereo_inplace(&mut out_l[..n], &mut out_r[..n]);
            *STAGE_PRESSURE.get_mut() = stage.last_room_pressure();
        }
    }
    if let Some(r) = rack {
        r.process_post(&mut out_l[..n], &mut out_r[..n]);
        RACK_TELEM.get_mut().copy_from_slice(&r.telemetry);
    }
}

/// Voice & Restoration rack: set a normalised parameter (see `restore::P_*`).
#[no_mangle]
pub extern "C" fn volt_rack_set_param(idx: u32, norm: f32) {
    if let Some(r) = RACK.get_mut().as_mut() {
        r.set_param(idx as usize, norm);
    }
}

/// Voice & Restoration rack command: 1 = learn noise, 2 = adaptive noise, 3 = reset loudness.
#[no_mangle]
pub extern "C" fn volt_rack_command(cmd: u32) {
    if let Some(r) = RACK.get_mut().as_mut() {
        r.command(cmd);
    }
}

#[no_mangle]
pub extern "C" fn volt_rack_telemetry_ptr() -> *const f32 {
    RACK_TELEM.get().as_ptr()
}

#[no_mangle]
pub extern "C" fn volt_rack_telemetry_len() -> u32 {
    RACK_TELEM_LEN as u32
}

#[no_mangle]
pub extern "C" fn volt_set_param(slot: u32, param_idx: u32, norm: f32) {
    if let Some(chain) = CHAIN.get_mut().as_mut() {
        chain.set_slot_param(slot as usize, param_idx as usize, norm);
        pack_telemetry(chain);
    }
}

#[no_mangle]
pub extern "C" fn volt_set_bypass(slot: u32, bypassed: u32) {
    if let Some(chain) = CHAIN.get_mut().as_mut() {
        chain.set_slot_bypass(slot as usize, bypassed != 0);
    }
}

#[no_mangle]
pub extern "C" fn volt_load_preset(preset_idx: u32) {
    if let Some(chain) = CHAIN.get_mut().as_mut() {
        chain.load_preset(preset_idx as usize);
        pack_telemetry(chain);
    }
}

#[no_mangle]
pub extern "C" fn volt_move_slot(from_pos: u32, to_pos: u32) {
    if let Some(chain) = CHAIN.get_mut().as_mut() {
        chain.move_slot(from_pos as usize, to_pos as usize);
    }
}

#[no_mangle]
pub extern "C" fn volt_alloc(len: u32) -> *mut u8 {
    let mut buf = Vec::<u8>::with_capacity(len as usize);
    let ptr = buf.as_mut_ptr();
    core::mem::forget(buf);
    ptr
}

#[no_mangle]
pub extern "C" fn volt_free(ptr: *mut u8, len: u32) {
    if !ptr.is_null() {
        unsafe {
            let _ = Vec::from_raw_parts(ptr, 0, len as usize);
        }
    }
}

#[no_mangle]
pub extern "C" fn volt_load_neural_model(ptr: *const u8, len: u32) -> i32 {
    if ptr.is_null() || len == 0 {
        return -1;
    }
    let slice = unsafe { core::slice::from_raw_parts(ptr, len as usize) };
    let Ok(json_str) = core::str::from_utf8(slice) else {
        return -2;
    };
    if let Some(chain) = CHAIN.get_mut().as_mut() {
        match chain.load_neural_model_json(json_str) {
            Ok(_) => 1,
            Err(_) => -3,
        }
    } else {
        -4
    }
}

#[no_mangle]
pub extern "C" fn volt_load_cab_ir(ptr: *const u8, len: u32) -> i32 {
    if ptr.is_null() || len == 0 {
        return -1;
    }
    let slice = unsafe { core::slice::from_raw_parts(ptr, len as usize) };
    if let Some(chain) = CHAIN.get_mut().as_mut() {
        match chain.load_cab_ir_wav(slice) {
            Ok(_) => 1,
            Err(_) => -2,
        }
    } else {
        -3
    }
}

#[no_mangle]
pub extern "C" fn volt_stage_set_enabled(enabled: u32) {
    *STAGE_ENABLED.get_mut() = enabled != 0;
}

#[no_mangle]
pub extern "C" fn volt_stage_set_room(width: f32, depth: f32, height: f32, material_idx: u32) {
    if let Some(stage) = STAGE.get_mut().as_mut() {
        stage.set_room(RoomGeometry {
            width: width.clamp(3.0, 60.0),
            depth: depth.clamp(4.0, 80.0),
            height: height.clamp(2.4, 40.0),
            material: RoomMaterial::from_index(material_idx as usize),
        });
    }
}

#[no_mangle]
pub extern "C" fn volt_stage_set_pose(x: f32, y: f32, z: f32, yaw: f32, endpin: f32) {
    if let Some(stage) = STAGE.get_mut().as_mut() {
        stage.set_source_pose(StagePose {
            x,
            y,
            z,
            yaw,
            endpin_coupling: endpin.clamp(0.0, 1.0),
        });
    }
}

#[no_mangle]
pub extern "C" fn volt_stage_set_mic(kind_idx: u32, x: f32, y: f32, z: f32) {
    if let Some(stage) = STAGE.get_mut().as_mut() {
        stage.set_mic_array(MicArrayKind::from_index(kind_idx as usize), x, y, z);
    }
}

#[no_mangle]
pub extern "C" fn volt_stage_set_mix(direct: f32, early: f32, late: f32, feedback: f32) {
    if let Some(stage) = STAGE.get_mut().as_mut() {
        stage.direct_gain = direct.clamp(0.0, 2.0);
        stage.early_gain = early.clamp(0.0, 2.0);
        stage.late_gain = late.clamp(0.0, 2.0);
        stage.room_feedback_gain = feedback.clamp(0.0, 1.0);
    }
}

#[no_mangle]
pub extern "C" fn volt_stage_set_room_size(width: f32, depth: f32, height: f32) {
    if let Some(stage) = STAGE.get_mut().as_mut() {
        stage.set_room_size(width.clamp(3.0, 60.0), depth.clamp(4.0, 80.0), height.clamp(2.4, 40.0));
    }
}

/// Per-boundary material: 0 floor, 1 ceiling, 2 left, 3 right, 4 rear, 5 front.
#[no_mangle]
pub extern "C" fn volt_stage_set_surface(idx: u32, lo: f32, mid: f32, hi: f32) {
    if let Some(stage) = STAGE.get_mut().as_mut() {
        stage.set_surface_absorption(idx as usize, lo, mid, hi);
    }
}

#[no_mangle]
pub extern "C" fn volt_stage_set_bounce(k: f32) {
    if let Some(stage) = STAGE.get_mut().as_mut() {
        stage.set_bounce(k);
    }
}

#[no_mangle]
pub extern "C" fn volt_stage_rt60() -> f32 {
    STAGE.get().as_ref().map(|s| s.rt60()).unwrap_or(0.0)
}

#[no_mangle]
pub extern "C" fn volt_stage_room_pressure() -> f32 {
    *STAGE_PRESSURE.get()
}
