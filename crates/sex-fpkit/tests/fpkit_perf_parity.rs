// SPDX-License-Identifier: GPL-3.0-only
//! Parity, adversarial edge-case hardening, and BEFORE->AFTER `black_box` performance
//! verification for `sex-fpkit` (compiles cleanly with and without `--cfg 'feature="std"'`).

use std::hint::black_box;
use std::time::Instant;

use sex_fpkit::audio::{f32_to_i16, AudioConfig, AudioRingPump, AudioSink, MemoryAudioSink};
use sex_fpkit::display::{DirtyRect, LaunchArgs, SexOsScanoutSurface};
use sex_fpkit::input::{
    sin_f32, sqrt_f32, ControllerBinding, GamepadAxisId, GamepadButtonId, InputEvent, InputMap,
    InputServer, InputTrigger, KeyCode, MouseButtonId, RumbleQueue, SdlGamepadPacket,
    StickCalibration, UsermodeHidRing,
};
use sex_fpkit::launcher::{sanitize_extra_args, validate_arg_token, validate_project_path};
use sex_fpkit::manifest::{
    validate_confined_path, BundleError, FpProject, IslandConfig, PluginManifest, SexshopManifest,
};
use sex_fpkit::runtime::{
    DirectStorageError, DirectStorageLendTransport, DirectStorageOp, DirectStorageTransferRequest,
    FernbankVerifyScene, HostDirectStorageLend, PdxPartnerChannel, PlatformInputEvent,
    GPUDIRECT_PAGE_BYTES,
};
use sex_fpkit::sdl_bridge::{
    decode_sdl_event, ps2_scancode_to_keycode, sdl_mouse_button, SdlRawEvent,
    SEX_SDL_POINTER, SEX_SDL_PTR_MOVE, SEX_SDL_RESIZE,
};
use sex_fpkit::display::HostTarget;

// ---------------------------------------------------------------------------
// Reference baseline helpers (exact pre-optimization algorithms)
// ---------------------------------------------------------------------------

fn ref_f32_to_i16(sample: f32) -> (i16, bool) {
    if !sample.is_finite() {
        return (0, false);
    }
    let clipped = sample < -1.0 || sample > 1.0;
    let clamped = sample.clamp(-1.0, 1.0);
    let scaled = (clamped * 32767.0).clamp(i16::MIN as f32, i16::MAX as f32);
    (scaled as i16, clipped)
}

fn ref_blit_xrgb8888(pixels: &[u8], width: u32, height: u32, dst: &mut [u32], dst_stride_px: usize) -> usize {
    if dst_stride_px == 0 {
        return 0;
    }
    let pitch = (width as usize) * 4;
    let copy_w = (width as usize).min(dst_stride_px);
    let max_rows = dst.len() / dst_stride_px;
    let copy_h = (height as usize).min(max_rows);
    for y in 0..copy_h {
        let src_row = &pixels[y * pitch..y * pitch + copy_w * 4];
        let dst_row = &mut dst[y * dst_stride_px..y * dst_stride_px + copy_w];
        for (x, px) in src_row.chunks_exact(4).enumerate() {
            dst_row[x] = ((px[0] as u32) << 16) | ((px[1] as u32) << 8) | (px[2] as u32);
        }
    }
    copy_h
}

fn ref_ps2_scancode_to_keycode(code: i32) -> Option<KeyCode> {
    Some(match code {
        0x01 => KeyCode::Escape,
        0x02 => KeyCode::Num1,
        0x03 => KeyCode::Num2,
        0x04 => KeyCode::Num3,
        0x05 => KeyCode::Num4,
        0x06 => KeyCode::Num5,
        0x07 => KeyCode::Num6,
        0x08 => KeyCode::Num7,
        0x09 => KeyCode::Num8,
        0x0A => KeyCode::Num9,
        0x0B => KeyCode::Num0,
        0x0E => KeyCode::Backspace,
        0x0F => KeyCode::Tab,
        0x10 => KeyCode::KeyQ,
        0x11 => KeyCode::KeyW,
        0x12 => KeyCode::KeyE,
        0x13 => KeyCode::KeyR,
        0x14 => KeyCode::KeyT,
        0x15 => KeyCode::KeyY,
        0x16 => KeyCode::KeyU,
        0x17 => KeyCode::KeyI,
        0x18 => KeyCode::KeyO,
        0x19 => KeyCode::KeyP,
        0x1C => KeyCode::Enter,
        0x1D => KeyCode::ControlLeft,
        0x1E => KeyCode::KeyA,
        0x1F => KeyCode::KeyS,
        0x20 => KeyCode::KeyD,
        0x21 => KeyCode::KeyF,
        0x22 => KeyCode::KeyG,
        0x23 => KeyCode::KeyH,
        0x24 => KeyCode::KeyJ,
        0x25 => KeyCode::KeyK,
        0x26 => KeyCode::KeyL,
        0x2A => KeyCode::ShiftLeft,
        0x2C => KeyCode::KeyZ,
        0x2D => KeyCode::KeyX,
        0x2E => KeyCode::KeyC,
        0x2F => KeyCode::KeyV,
        0x30 => KeyCode::KeyB,
        0x31 => KeyCode::KeyN,
        0x32 => KeyCode::KeyM,
        0x36 => KeyCode::ShiftRight,
        0x38 => KeyCode::AltLeft,
        0x39 => KeyCode::Space,
        0x48 => KeyCode::ArrowUp,
        0x4B => KeyCode::ArrowLeft,
        0x4D => KeyCode::ArrowRight,
        0x50 => KeyCode::ArrowDown,
        0x57 => KeyCode::F11,
        0x58 => KeyCode::F12,
        _ => return None,
    })
}

struct MisbehavingSink {
    room: usize,
    reported_written: usize,
}

impl AudioSink for MisbehavingSink {
    fn open(&mut self, _rate_hz: u32) -> bool { true }
    fn room(&self) -> usize { self.room }
    fn pending(&self) -> u64 { 0 }
    fn write_frames(&mut self, _frames: &[[i16; 2]]) -> usize { self.reported_written }
    fn set_volume(&mut self, _percent: u8) {}
    fn set_paused(&mut self, _paused: bool) {}
    fn close(&mut self) {}
}

// ---------------------------------------------------------------------------
// 1. Audio parity & adversarial hardening
// ---------------------------------------------------------------------------

#[test]
fn audio_f32_to_i16_and_div100_exhaustive_parity() {
    let special_f32s = [
        0.0f32,
        -0.0,
        f32::NAN,
        -f32::NAN,
        f32::from_bits(0x7fc0_0001),
        f32::from_bits(0x7f80_0001),
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        f32::from_bits(1),
        f32::from_bits(0x8000_0001),
        1.0,
        -1.0,
        f32::from_bits(1.0f32.to_bits() - 1),
        f32::from_bits(1.0f32.to_bits() + 1),
        -f32::from_bits(1.0f32.to_bits() - 1),
        -f32::from_bits(1.0f32.to_bits() + 1),
        1.5,
        -1.5,
        1e30,
        -1e30,
        0.5,
        -0.5,
        0.0001,
        -0.0001,
    ];
    for &s in &special_f32s {
        assert_eq!(f32_to_i16(s), ref_f32_to_i16(s), "f32_to_i16 mismatch for {s:?}");
    }
    for i in -2000..=2000 {
        let s = i as f32 * 0.00075;
        assert_eq!(f32_to_i16(s), ref_f32_to_i16(s));
    }

    // Exhaustive division-free / 100 parity across all 0..=100 volumes and swept i16 samples,
    // including ring wrap-around boundaries.
    let mut samples = Vec::new();
    samples.push([i16::MIN, i16::MAX]);
    samples.push([-32767, 32767]);
    samples.push([-100, 100]);
    samples.push([-99, 99]);
    samples.push([-1, 1]);
    samples.push([0, 0]);
    let mut v = i16::MIN as i32;
    while v <= i16::MAX as i32 {
        samples.push([v as i16, (-(v.clamp(-32767, 32767))) as i16]);
        v += 173;
    }

    let mut sink = MemoryAudioSink::new(128);
    sink.open(48_000);
    // Offset head/tail so every write & drain exercises ring wrap-around!
    assert_eq!(sink.write_frames(&[[1, 2]; 77]), 77);
    assert_eq!(sink.drain_frames(77).len(), 77);

    let mut reusable = Vec::new();
    for vol in 0u8..=105 {
        sink.set_volume(vol);
        let eff_vol = vol.min(100) as i32;
        for chunk in samples.chunks(96) {
            assert_eq!(sink.write_frames(chunk), chunk.len());
            let drained = sink.drain_frames_into(chunk.len(), &mut reusable);
            assert_eq!(drained, chunk.len());
            for (&orig, &got) in chunk.iter().zip(&reusable) {
                let exp = [
                    ((orig[0] as i32 * eff_vol) / 100) as i16,
                    ((orig[1] as i32 * eff_vol) / 100) as i16,
                ];
                assert_eq!(got, exp, "vol={vol} orig={orig:?}");
            }
        }
    }

    // Underrun tracking when requesting more than available.
    let before_underruns = sink.underruns;
    assert_eq!(sink.write_frames(&[[10, 20]; 5]), 5);
    assert_eq!(sink.drain_frames(10).len(), 5);
    assert_eq!(sink.underruns, before_underruns + 1);

    // Hardening: misbehaving AudioSink reporting written > to_write must not panic OOB.
    let mut bad_sink = MisbehavingSink { room: 4, reported_written: 9999 };
    let mut pump = AudioRingPump::new(AudioConfig::new(48_000));
    assert!(pump.open(&mut bad_sink));
    let w_i16 = pump.pump_i16(&mut bad_sink, &[[100, -100]; 10]);
    assert_eq!(w_i16, 4);
    let w_f32 = pump.pump_f32(&mut bad_sink, &[[1.5, f32::NAN]; 10]);
    assert_eq!(w_f32, 4);
    assert_eq!(pump.stats().clipped_samples, 10, "overflow tail clipping must still be counted");
}

// ---------------------------------------------------------------------------
// 2. Display surface, blit, fill_rect, and FernbankVerifyScene parity
// ---------------------------------------------------------------------------

#[test]
fn display_surface_blit_clear_fill_rect_parity_and_edges() {
    // Zero-dimension clamping.
    let z = SexOsScanoutSurface::new(0, 0);
    assert_eq!((z.width(), z.height()), (1, 1));

    // Blit parity on odd widths, full-width 1D fast path, wider stride, narrower stride, and 0 stride.
    for &(w, h) in &[(1u32, 1u32), (3, 5), (7, 4), (17, 9), (64, 16), (129, 33)] {
        let mut surf = SexOsScanoutSurface::new(w, h);
        for (i, px) in surf.buffer_mut().chunks_exact_mut(4).enumerate() {
            px[0] = (i.wrapping_mul(37) & 0xFF) as u8;
            px[1] = (i.wrapping_mul(73).wrapping_add(11) & 0xFF) as u8;
            px[2] = (i.wrapping_mul(19).wrapping_add(200) & 0xFF) as u8;
            px[3] = 0xAA;
        }
        assert_eq!(surf.blit_xrgb8888(&mut [], 0), 0);

        for stride in [w as usize, w as usize + 5, (w as usize).saturating_sub(2).max(1)] {
            let mut got = vec![0xDEAD_BEEFu32; stride * (h as usize) + 3];
            let mut exp = got.clone();
            let r_got = surf.blit_xrgb8888(&mut got, stride);
            let r_exp = ref_blit_xrgb8888(surf.buffer(), w, h, &mut exp, stride);
            assert_eq!(r_got, r_exp);
            assert_eq!(got, exp, "blit mismatch for {w}x{h} stride={stride}");
        }
    }

    // clear() uniform and non-uniform + fill_rect() OOB/zero/partial clip.
    let mut surf = SexOsScanoutSurface::new(37, 19);
    surf.clear([0, 0, 0, 0]);
    assert!(surf.buffer().iter().all(|&b| b == 0));
    surf.clear([12, 34, 56, 255]);
    assert_eq!(surf.get_pixel(0, 0), Some([12, 34, 56, 255]));
    assert_eq!(surf.get_pixel(36, 18), Some([12, 34, 56, 255]));

    surf.clear_dirty();
    surf.fill_rect(100, 100, 5, 5, [1, 2, 3, 4]);
    surf.fill_rect(0, 0, 0, 10, [1, 2, 3, 4]);
    surf.fill_rect(0, 0, 10, 0, [1, 2, 3, 4]);
    assert!(!surf.is_dirty(), "empty/OOB fill_rect must not mark surface dirty");

    surf.fill_rect(35, 17, 10, 10, [255, 1, 2, 255]);
    assert_eq!(surf.dirty_rect(), Some(DirtyRect::new(35, 17, 2, 2)));
    assert_eq!(surf.get_pixel(35, 17), Some([255, 1, 2, 255]));
    assert_eq!(surf.get_pixel(36, 18), Some([255, 1, 2, 255]));
    assert_eq!(surf.get_pixel(34, 17), Some([12, 34, 56, 255]));

    // FernbankVerifyScene pixel parity + NaN dt/radius hardening + ambient audio accuracy.
    let mut scene = FernbankVerifyScene::from_island(None);
    let inp = InputServer::new(ControllerBinding::fernbank_default().to_input_map());
    let mut s_fast = SexOsScanoutSurface::new(64, 36);
    scene.step_and_render(&mut s_fast, &inp, f32::NAN);
    assert!(scene.avatar_xz[0].is_finite() && scene.avatar_xz[1].is_finite());
    assert!(scene.wave_phase.is_finite());
    assert_eq!(s_fast.get_pixel(0, 0), Some([68, 148, 214, 255]));
    assert_eq!(s_fast.get_pixel(0, 18), Some([22, 98, 134, 255]));

    scene.wave_phase = 1.234;
    let mut audio = Vec::new();
    scene.synthesize_ambient_audio(48_000, 4096.0 / 48_000.0, &mut audio);
    assert_eq!(audio.len(), 4096);
    let mut max_err = 0.0f64;
    for (i, &[l, r]) in audio.iter().enumerate() {
        let t = 1.234f64 + (i as f64) / 48_000.0;
        let swell = (t * core::f64::consts::TAU * 110.0).sin() * 0.14;
        let foam = (t * core::f64::consts::TAU * 220.0 + 0.7).sin() * 0.06;
        max_err = max_err
            .max((l as f64 - (swell + foam)).abs())
            .max((r as f64 - (swell - foam)).abs());
    }
    assert!(max_err < 1e-4, "quadrature oscillator drift too high: {max_err}");

    // NaN/Inf/0-rate ambient audio hardening.
    scene.wave_phase = f32::NAN;
    scene.synthesize_ambient_audio(0, f32::NAN, &mut audio);
    assert_eq!(audio.len(), 64);
    assert!(audio.iter().all(|f| f[0].is_finite() && f[1].is_finite()));

    // LaunchArgs::to_cmdline parity.
    let la = LaunchArgs::parse([
        "--still",
        "--windowed",
        "--spawn",
        "harbor",
        "--width",
        "1280",
        "--height",
        "720",
        "--no-audio",
        "--bench",
        "60",
    ])
    .expect("parse launch args");
    assert_eq!(
        la.to_cmdline(),
        "--still --windowed --spawn harbor --width 1280 --height 720 --no-audio --bench 60"
    );
}

// ---------------------------------------------------------------------------
// 3. Input math, InputServer, SdlGamepadPacket, and ring hardening
// ---------------------------------------------------------------------------

#[test]
fn input_math_and_server_parity_and_adversarial_edges() {
    // sqrt_f32 edge + full-range accuracy.
    assert_eq!(sqrt_f32(0.0), 0.0);
    assert_eq!(sqrt_f32(-0.0), 0.0);
    assert_eq!(sqrt_f32(-4.0), 0.0);
    assert_eq!(sqrt_f32(f32::NAN), 0.0);
    assert_eq!(sqrt_f32(f32::INFINITY), 0.0);
    assert_eq!(sqrt_f32(f32::NEG_INFINITY), 0.0);
    for &x in &[
        1e-40f32,
        f32::MIN_POSITIVE * 0.25,
        f32::MIN_POSITIVE,
        1e-20,
        1e-10,
        0.01,
        0.25,
        1.0,
        2.0,
        4.0,
        9.0,
        100.0,
        1e10,
        1e30,
        1e38,
    ] {
        let got = sqrt_f32(x);
        let exp = (x as f64).sqrt() as f32;
        let rel = ((got - exp) / exp).abs();
        assert!(rel < 5e-6, "sqrt_f32({x:e}) got={got:e} exp={exp:e} rel={rel:e}");
    }

    // sin_f32 edge + large-input safety + precision.
    assert_eq!(sin_f32(f32::NAN), 0.0);
    assert_eq!(sin_f32(f32::INFINITY), 0.0);
    assert_eq!(sin_f32(f32::NEG_INFINITY), 0.0);
    for i in -5000..=5000 {
        let x = i as f32 * 0.013;
        let got = sin_f32(x);
        let exp = (x as f64).sin() as f32;
        assert!(got.is_finite() && (-1.0..=1.0).contains(&got));
        assert!((got - exp).abs() < 2e-5, "sin_f32({x}) got={got} exp={exp}");
    }
    for &huge in &[1e5f32, -1e5, 1e7, 1e12, 1e20, -1e30, f32::MAX, f32::MIN] {
        let got = sin_f32(huge);
        assert!(got.is_finite() && (-1.0..=1.0).contains(&got), "sin_f32({huge:e}) = {got}");
    }

    // StickCalibration edge cases.
    let calib = StickCalibration { multiplier: 1.0, deadzone: 0.15, anti_deadzone: 0.1 };
    assert_eq!(calib.apply_radial([0.1, 0.1]), [0.0, 0.0]);
    assert_eq!(calib.apply_radial([1e30, 1e30]), [0.0, 0.0]);
    let out = calib.apply_radial([0.6, 0.8]);
    assert!((out[0] - 0.6).abs() < 1e-4 && (out[1] - 0.8).abs() < 1e-4);

    // InputMap NaN deadzone hardening + InputServer dynamic map mutation + pad overflow (>4).
    let mut map = InputMap::new();
    map.add_action("nan_dz", f32::NAN);
    map.bind("nan_dz", InputTrigger::key(KeyCode::KeyQ));
    map.add_action("extra_pad", 0.2);
    map.bind("extra_pad", InputTrigger::gamepad_button(Some(7), GamepadButtonId::South));
    map.bind("extra_pad", InputTrigger::gamepad_button(None, GamepadButtonId::Unknown(42)));
    map.add_action("extra_axis", 0.2);
    map.bind("extra_axis", InputTrigger::gamepad_axis(None, GamepadAxisId::LeftStickX, 1.0));
    map.add_action("mouse_other", 0.1);
    map.bind("mouse_other", InputTrigger::MouseButton(MouseButtonId::Other(9)));

    let mut srv = InputServer::new(map.clone());
    srv.begin_frame();
    // NaN mouse motion must not poison pointer state.
    srv.feed_event(InputEvent::MouseMotion { x: 10.0, y: 20.0, dx: 2.0, dy: 3.0 });
    srv.feed_event(InputEvent::MouseMotion { x: f32::NAN, y: f32::INFINITY, dx: f32::NAN, dy: f32::NEG_INFINITY });
    srv.feed_event(InputEvent::MouseWheel { dy: f32::NAN });
    assert_eq!(srv.pointer_pos, [10.0, 20.0]);
    assert_eq!(srv.pointer_delta, [2.0, 3.0]);
    assert_eq!(srv.wheel_delta, 0.0);

    // NaN deadzone normalized to 0.0 so KeyQ fires cleanly.
    srv.feed_event(InputEvent::Key { key: KeyCode::KeyQ, pressed: true, ctrl: false, shift: false, alt: false });
    assert!(srv.is_action_just_pressed("nan_dz"));

    // Pad 7 overflow path + Unknown button + MouseButton::Other.
    srv.feed_event(InputEvent::GamepadButton { pad: 7, button: GamepadButtonId::South, pressed: true, strength: 0.8 });
    assert!(srv.is_action_pressed("extra_pad"));
    srv.feed_event(InputEvent::GamepadButton { pad: 7, button: GamepadButtonId::South, pressed: false, strength: 0.0 });
    assert!(srv.is_action_just_released("extra_pad"));
    srv.feed_event(InputEvent::GamepadButton { pad: 0, button: GamepadButtonId::Unknown(42), pressed: true, strength: 0.9 });
    assert!(srv.is_action_pressed("extra_pad"));
    srv.feed_event(InputEvent::GamepadAxis { pad: 6, axis: GamepadAxisId::LeftStickX, value: 0.9 });
    assert!(srv.is_action_pressed("extra_axis"));
    srv.feed_event(InputEvent::MouseButton { button: MouseButtonId::Other(9), pressed: true });
    assert!(srv.is_action_pressed("mouse_other"));

    // Replacing server.map with a cloned+modified map must resync slots cleanly.
    let mut map2 = map.clone();
    map2.add_action("late_bound", 0.1);
    map2.bind("late_bound", InputTrigger::key(KeyCode::F12));
    srv.map = map2;
    srv.feed_event(InputEvent::Key { key: KeyCode::F12, pressed: true, ctrl: false, shift: false, alt: false });
    assert!(srv.is_action_just_pressed("late_bound"));

    // SdlGamepadPacket::apply_to_server multi-frame transition parity.
    let mut srv_pkt = InputServer::new(ControllerBinding::fernbank_default().to_input_map());
    srv_pkt.begin_frame();
    let pkt_a = SdlGamepadPacket {
        pad_id: 0,
        buttons_mask: SdlGamepadPacket::BTN_SOUTH | SdlGamepadPacket::BTN_NORTH,
        left_x: i16::MAX,
        left_y: i16::MIN,
        right_x: 0,
        right_y: 0,
        left_trigger: 0,
        right_trigger: u16::MAX,
    };
    pkt_a.apply_to_server(&mut srv_pkt, 0);
    assert!(srv_pkt.is_action_just_pressed("jump"));
    assert!(srv_pkt.is_action_just_pressed("jetpack"));
    assert!(srv_pkt.is_action_just_pressed("wingsuit"));
    assert!(srv_pkt.is_action_pressed("move_right"));
    assert!(srv_pkt.is_action_pressed("move_back"));

    srv_pkt.begin_frame();
    let pkt_b = SdlGamepadPacket {
        pad_id: 0,
        buttons_mask: SdlGamepadPacket::BTN_NORTH,
        left_x: 0,
        left_y: 0,
        right_x: 0,
        right_y: 0,
        left_trigger: 0,
        right_trigger: 0,
    };
    pkt_b.apply_to_server(&mut srv_pkt, pkt_a.buttons_mask);
    assert!(srv_pkt.is_action_just_released("jump"));
    assert!(!srv_pkt.is_action_just_pressed("jetpack"));
    assert!(srv_pkt.is_action_pressed("jetpack"));
    assert!(srv_pkt.is_action_just_released("wingsuit"));

    // Extreme ring capacities must never panic on next_power_of_two overflow.
    let hid = UsermodeHidRing::new(true, usize::MAX);
    assert!(hid.capacity().is_power_of_two() && hid.capacity() >= 8);
    let pdx = PdxPartnerChannel::new(HostTarget::SexOsSilkUserspace, usize::MAX);
    assert_eq!(pdx.pending(), 0);
    let rq = RumbleQueue::new(usize::MAX);
    assert!(rq.is_empty());
}

// ---------------------------------------------------------------------------
// 4. SDL bridge LUT parity & hardening
// ---------------------------------------------------------------------------

#[test]
fn sdl_bridge_lut_parity_and_edges() {
    for code in -16..=300 {
        assert_eq!(
            ps2_scancode_to_keycode(code),
            ref_ps2_scancode_to_keycode(code),
            "ps2 scancode mismatch at {code:#x}"
        );
    }
    assert_eq!(sdl_mouse_button(-5), MouseButtonId::Other(0));
    assert_eq!(sdl_mouse_button(0), MouseButtonId::Left);
    assert_eq!(sdl_mouse_button(1), MouseButtonId::Middle);
    assert_eq!(sdl_mouse_button(2), MouseButtonId::Right);
    assert_eq!(sdl_mouse_button(65535), MouseButtonId::Other(u16::MAX));
    assert_eq!(sdl_mouse_button(65536), MouseButtonId::Other(u16::MAX));
    assert_eq!(sdl_mouse_button(i32::MAX), MouseButtonId::Other(u16::MAX));

    // Non-finite last_pointer recovery.
    let mut ptr = [f32::NAN, f32::INFINITY];
    let mv = SdlRawEvent { kind: SEX_SDL_POINTER, pointer: SEX_SDL_PTR_MOVE, x: 42, y: 84, ..Default::default() };
    assert_eq!(
        decode_sdl_event(&mv, &mut ptr),
        Some(PlatformInputEvent::MouseMotion { x: 42.0, y: 84.0, dx: 0.0, dy: 0.0 })
    );
    assert_eq!(ptr, [42.0, 84.0]);

    // Zero/negative resize rejected.
    let bad_resize = SdlRawEvent { kind: SEX_SDL_RESIZE, x: 0, y: 1080, ..Default::default() };
    assert_eq!(decode_sdl_event(&bad_resize, &mut ptr), None);
    let neg_resize = SdlRawEvent { kind: SEX_SDL_RESIZE, x: -1, y: 1080, ..Default::default() };
    assert_eq!(decode_sdl_event(&neg_resize, &mut ptr), None);
}

// ---------------------------------------------------------------------------
// 5. Manifest, launcher, C1 (b >= 0x7F), UTF-8, and DirectStorage hardening
// ---------------------------------------------------------------------------

#[test]
fn manifest_launcher_c1_utf8_and_direct_storage_hardening() {
    // C0, DEL (0x7F), C1 (0x80..=0x9F), and non-ASCII rejection in tokens & paths.
    for bad in [
        "ok\x00bad",
        "ok\x1bbad",
        "ok\x7fbad",
        "ok\u{0085}bad",
        "ok\u{009b}31mbad",
        "café",
    ] {
        assert!(validate_arg_token(bad, 64).is_err(), "arg token must reject {bad:?}");
        assert!(validate_project_path(bad).is_err(), "project path must reject {bad:?}");
        assert!(sanitize_extra_args(bad).is_err(), "extra args must reject {bad:?}");
        assert!(validate_confined_path(bad).is_err(), "confined path must reject {bad:?}");
    }

    // C1/control rejection in SexshopManifest::engine & FpProject::name.
    assert!(SexshopManifest::parse("name=ok\nversion=0.1.0\nengine=fp\x7f\n").is_err());
    assert!(SexshopManifest::parse("name=ok\nversion=0.1.0\nengine=fp\u{009b}0m\n").is_err());
    assert!(FpProject::parse("{\"name\":\"Bad\\u007fTitle\"}").is_err());
    assert!(FpProject::parse("{\"name\":\"Bad\\u009bTitle\"}").is_err());

    // Size cap enforcement on direct parsers.
    let huge = "a".repeat(sex_fpkit::MAX_MANIFEST_BYTES + 1);
    assert!(matches!(SexshopManifest::parse(&huge), Err(BundleError::TooLarge)));
    assert!(ControllerBinding::parse_config_text(&huge).is_err());
    assert!(sanitize_extra_args(&huge).is_err());

    // JSON parser: escapes, surrogate pair, long multi-byte UTF-8, duplicate keys (last wins), nesting cap.
    let utf8_summary = "日本語テスト🌊".repeat(200);
    let plugin_json = format!(
        r#"{{"id":"utf8_test","name":"First","name":"A\nB\u0041\uD83D\uDE00","summary":"{utf8_summary}","status":"shipping"}}"#
    );
    let plugin = PluginManifest::parse(&plugin_json).expect("parse escaped + utf8 plugin");
    assert_eq!(plugin.name, "A\nBA😀");
    assert_eq!(plugin.summary, utf8_summary);

    // Unpaired surrogate & nesting overflow rejected.
    assert!(PluginManifest::parse(r#"{"id":"bad","name":"\uD800"}"#).is_err());
    let deep = format!("{}{}", "[".repeat(40), "]".repeat(40));
    assert!(FpProject::parse(&deep).is_err());

    // DirectStorage quarantine near u64::MAX must cover u64::MAX without wrapping.
    let mut lend = HostDirectStorageLend::new(HostTarget::SexOsSilkUserspace);
    let near_max = u64::MAX - (GPUDIRECT_PAGE_BYTES - 1);
    lend.quarantine_uncertain_range(near_max, GPUDIRECT_PAGE_BYTES);
    assert!(lend.is_va_quarantined(u64::MAX));
    assert_eq!(
        lend.submit_transfer(DirectStorageTransferRequest {
            op: DirectStorageOp::OpLend,
            nvme_lba: 0,
            bar1_va: near_max,
            byte_len: 1,
        }),
        Err(DirectStorageError::QuarantinedVa { bar1_va: near_max })
    );
}

// ---------------------------------------------------------------------------
// 6. BEFORE -> AFTER `black_box` benchmark suite
// ---------------------------------------------------------------------------

#[test]
fn perf_before_after_benchmarks() {
    let scale: u32 = if cfg!(debug_assertions) { 1 } else { 20 };

    fn measure<F: FnMut()>(iters: u32, mut f: F) -> f64 {
        for _ in 0..(iters / 10).max(1) {
            f();
        }
        let mut best = u128::MAX;
        for _ in 0..3 {
            let t0 = Instant::now();
            for _ in 0..iters {
                f();
            }
            best = best.min(t0.elapsed().as_nanos());
        }
        best as f64 / iters as f64
    }

    // 1. blit_xrgb8888 (640x360)
    let mut surf = SexOsScanoutSurface::new(640, 360);
    surf.clear([68, 148, 214, 255]);
    let mut dst = vec![0u32; 640 * 360];
    let blit_before = measure(10 * scale, || {
        let r = ref_blit_xrgb8888(black_box(surf.buffer()), 640, 360, black_box(&mut dst), 640);
        black_box(r);
    });
    let blit_after = measure(10 * scale, || {
        let r = surf.blit_xrgb8888(black_box(&mut dst), 640);
        black_box(r);
    });

    // 2. FernbankVerifyScene::step_and_render (320x180) vs per-pixel put_pixel baseline
    let mut small = SexOsScanoutSurface::new(320, 180);
    let inp = InputServer::new(ControllerBinding::fernbank_default().to_input_map());
    let mut scene = FernbankVerifyScene::from_island(None);
    let render_before = measure(10 * scale, || {
        let (w, h) = (small.width(), small.height());
        let horizon = h / 2;
        for y in 0..h {
            let c = if y < horizon { [68, 148, 214, 255] } else { [22, 98, 134, 255] };
            for x in 0..w {
                small.put_pixel(x, y, c);
            }
        }
        black_box(small.buffer()[0]);
    });
    let render_after = measure(10 * scale, || {
        scene.step_and_render(&mut small, &inp, black_box(0.016));
        black_box(small.buffer()[0]);
    });

    // 3. Audio sink write + drain (vol=75, 1024 frames)
    let mut pump = AudioRingPump::new(AudioConfig::new(48_000));
    let mut sink = MemoryAudioSink::new(2048);
    pump.open(&mut sink);
    pump.set_volume(&mut sink, 75);
    let src_audio: Vec<[f32; 2]> = (0..1024)
        .map(|i| [(i as f32 * 0.013).sin() * 0.8, (i as f32 * 0.029).cos() * 1.1])
        .collect();
    let audio_after = measure(50 * scale, || {
        let w = pump.pump_f32(&mut sink, black_box(&src_audio));
        let d = sink.drain_frames(w);
        black_box(d.len());
    });

    // 4. SdlGamepadPacket::apply_to_server
    let mut srv = InputServer::new(ControllerBinding::fernbank_default().to_input_map());
    let pkt1 = SdlGamepadPacket {
        pad_id: 0,
        buttons_mask: SdlGamepadPacket::BTN_SOUTH | SdlGamepadPacket::BTN_NORTH,
        left_x: 24_000, left_y: -12_000, right_x: 8_000, right_y: -4_000,
        left_trigger: 10_000, right_trigger: 40_000,
    };
    let pkt2 = SdlGamepadPacket {
        pad_id: 0,
        buttons_mask: SdlGamepadPacket::BTN_EAST,
        left_x: -18_000, left_y: 20_000, right_x: -5_000, right_y: 9_000,
        left_trigger: 45_000, right_trigger: 5_000,
    };
    let mut toggle = false;
    let pad_after = measure(100 * scale, || {
        srv.begin_frame();
        if toggle {
            pkt1.apply_to_server(&mut srv, pkt2.buttons_mask);
        } else {
            pkt2.apply_to_server(&mut srv, pkt1.buttons_mask);
        }
        toggle = !toggle;
        black_box(srv.is_action_pressed("jump"));
    });

    // 5. ps2_scancode_to_keycode (256 codes apples-to-apples)
    let sdl_before = measure(100 * scale, || {
        let mut hits = 0u32;
        for c in 0..256i32 {
            if ref_ps2_scancode_to_keycode(black_box(c)).is_some() {
                hits += 1;
            }
        }
        black_box(hits);
    });
    let sdl_after = measure(100 * scale, || {
        let mut hits = 0u32;
        for c in 0..256i32 {
            if ps2_scancode_to_keycode(black_box(c)).is_some() {
                hits += 1;
            }
        }
        black_box(hits);
    });

    // 6. IslandConfig::parse
    let island_json = include_str!("../bundles/fernbank-island/island_config.json");
    let json_after = measure(50 * scale, || {
        let cfg = IslandConfig::parse(black_box(island_json)).unwrap();
        black_box(cfg.seed);
    });

    println!(
        "fpkit_perf: blit={blit_before:.0}->{blit_after:.0}ns ({:.2}x) | render={render_before:.0}->{render_after:.0}ns ({:.2}x) | audio_pump_drain={audio_after:.0}ns | gamepad_pkt={pad_after:.0}ns | sdl_lut={sdl_before:.0}->{sdl_after:.0}ns ({:.2}x) | island_json={json_after:.0}ns",
        blit_before / blit_after.max(1.0),
        render_before / render_after.max(1.0),
        sdl_before / sdl_after.max(1.0),
    );
    if !cfg!(debug_assertions) {
        assert!(render_after * 10.0 < render_before, "render must be >10x faster than per-pixel baseline");
        assert!(blit_after < blit_before, "SWAR blit must beat scalar baseline");
    }
}
