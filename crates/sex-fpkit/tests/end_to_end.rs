// SPDX-License-Identifier: GPL-3.0-only
use std::collections::{BTreeMap, VecDeque};
use std::path::PathBuf;

use sex_fpkit::audio::{f32_to_i16, AudioConfig, AudioRingPump, MemoryAudioSink};
use sex_fpkit::display::{
    DisplaySettings, FramePacer, FrameRateCap, HostTarget, LaunchArgs, SoftwareScanoutSurface,
};
use sex_fpkit::input::{
    ControllerBinding, GamepadAxisId, GamepadButtonId, HidSample, InputEvent, InputServer,
    KeyCode, MouseButtonId, RumbleEffect, SdlGamepadPacket, StickCalibration, UsermodeHidRing,
};
use sex_fpkit::launcher::{
    build_launch_args, discover_foreplay_bundles, map_gamepad_to_sexport_pad,
    should_route_pad_to_launcher, LauncherDirEntry, LauncherDisk, SexportPadButton,
};
use sex_fpkit::manifest::{
    validate_confined_path, BundleError, BundleMount, FpProject, IslandConfig, MemoryBundleMount,
    PluginManifest, PluginStatus, SexshopManifest,
};
use sex_fpkit::runtime::{
    DirectStorageError, DirectStorageLendTransport, DirectStorageOp, DirectStorageTransferRequest,
    CorePinningPlan, CoreRole, FernbankVerifyScene, FpkitSession, HostDirectStorageLend,
    PdxDomain, PdxMessage, PdxPartnerChannel, PlatformBackend, PlatformInputEvent,
    GPUDIRECT_PAGE_BYTES, SEXOS_SYSCALL_GPUDIRECT_LEND,
};
use sex_fpkit::sdl_bridge::{
    decode_sdl_event, ps2_scancode_to_keycode, SdlRawEvent, SEX_SDL_CLOSE, SEX_SDL_FULLSCREEN,
    SEX_SDL_KEY, SEX_SDL_KEY_UP, SEX_SDL_MOD_ALT, SEX_SDL_POINTER, SEX_SDL_PTR_DOWN,
    SEX_SDL_PTR_MOVE, SEX_SDL_PTR_UP, SEX_SDL_PTR_WHEEL, SEX_SDL_RESIZE,
};

struct TestBackend {
    host: HostTarget,
    cores: usize,
    surface: SoftwareScanoutSurface,
    audio: MemoryAudioSink,
    mount: MemoryBundleMount,
    events: VecDeque<PlatformInputEvent>,
    rumbles: Vec<RumbleEffect>,
    logs: Vec<String>,
    clock_us: u64,
}

impl TestBackend {
    fn from_fernbank_bundle(host: HostTarget, refresh_hz: u32) -> Self {
        let mut mount = MemoryBundleMount::new("/data/sexport/games/fernbank");
        let bundle_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("bundles/fernbank-island");
        for name in ["Game.fpproject", "island_config.json", "controls.cfg", "sexshop.manifest"] {
            let bytes = std::fs::read(bundle_dir.join(name))
                .unwrap_or_else(|e| panic!("missing bundle file {name}: {e}"));
            mount.insert(name, bytes).expect("insert bundle file");
        }
        Self {
            host,
            cores: 8,
            surface: SoftwareScanoutSurface::new(320, 180, refresh_hz),
            audio: MemoryAudioSink::new(24_000),
            mount,
            events: VecDeque::new(),
            rumbles: Vec::new(),
            logs: Vec::new(),
            clock_us: 1_000_000,
        }
    }
}

impl PlatformBackend for TestBackend {
    type Surface = SoftwareScanoutSurface;
    type Audio = MemoryAudioSink;
    type Mount = MemoryBundleMount;

    fn host_target(&self) -> HostTarget { self.host }
    fn cpu_cores(&self) -> usize { self.cores }
    fn surface(&mut self) -> &mut Self::Surface { &mut self.surface }
    fn audio(&mut self) -> &mut Self::Audio { &mut self.audio }
    fn mount(&mut self) -> &mut Self::Mount { &mut self.mount }
    fn poll_event(&mut self) -> Option<PlatformInputEvent> { self.events.pop_front() }
    fn submit_rumble(&mut self, effect: RumbleEffect) { self.rumbles.push(effect); }
    fn now_us(&self) -> u64 { self.clock_us }
    fn log(&mut self, line: &str) { self.logs.push(line.to_string()); }
}

#[derive(Default)]
struct FakeLauncherDisk {
    dirs: BTreeMap<String, Vec<LauncherDirEntry>>,
    files: BTreeMap<String, Vec<u8>>,
}

impl LauncherDisk for FakeLauncherDisk {
    fn list_dir(&mut self, dir: &str) -> Result<Vec<LauncherDirEntry>, String> {
        self.dirs.get(dir).cloned().ok_or_else(|| format!("missing dir {dir}"))
    }

    fn read_file(&mut self, path: &str, max_bytes: usize) -> Result<Vec<u8>, String> {
        let data = self.files.get(path).ok_or_else(|| format!("missing file {path}"))?;
        if data.len() > max_bytes {
            return Err("file too large".into());
        }
        Ok(data.clone())
    }
}

#[test]
fn fernbank_bundle_full_session_input_audio_fullscreen_shutdown() {
    let backend = TestBackend::from_fernbank_bundle(HostTarget::SexOsSilkUserspace, 120);
    let args = LaunchArgs::parse(["--play", "--fullscreen", "--width", "320", "--height", "180"])
        .expect("parse launch args");
    let mut session = FpkitSession::boot(backend, "fernbank", &args, 48_000)
        .expect("boot fernbank session");

    assert_eq!(session.descriptor.project.level(), "fernbank-island");
    assert_eq!(session.descriptor.project.name, "Fernbank Island");
    assert!(session.descriptor.island.is_some());
    assert!(session.descriptor.sexshop.is_some());
    assert!(session.backend.surface.fullscreen_requested);
    assert!(session.backend.audio.open);
    assert_eq!(session.backend.audio.rate_hz, 48_000);
    assert!(session.core_plan.is_fully_isolated());

    // Confirm Shell fullscreen acknowledgement.
    session.backend.events.push_back(PlatformInputEvent::FullscreenChanged(true));
    session.backend.surface.ack_fullscreen(true);

    let mut scene = FernbankVerifyScene::from_island(session.descriptor.island.as_ref());
    let start_xz = scene.avatar_xz;

    // Frame 1: held keyboard forward + sprint + mouse motion + SDL gamepad packet + jetpack.
    session.backend.clock_us += 16_667;
    session.backend.events.push_back(PlatformInputEvent::Key {
        key: KeyCode::KeyW, pressed: true, ctrl: false, shift: true, alt: false,
    });
    session.backend.events.push_back(PlatformInputEvent::Key {
        key: KeyCode::ShiftLeft, pressed: true, ctrl: false, shift: true, alt: false,
    });
    session.backend.events.push_back(PlatformInputEvent::Key {
        key: KeyCode::KeyJ, pressed: true, ctrl: false, shift: true, alt: false,
    });
    session.backend.events.push_back(PlatformInputEvent::MouseMotion {
        x: 160.0, y: 90.0, dx: 4.0, dy: -2.0,
    });
    session.rumble.push(RumbleEffect::new(0, 0.4, 0.9, 120));
    let _ = session.tick(|surf, inp, dt, rate, audio_out| {
        scene.step_and_render(surf, inp, dt);
        if let Some(out) = audio_out { scene.synthesize_ambient_audio(rate, dt, out); }
    });
    assert!(scene.jetpack_active, "KeyJ must toggle jetpack");
    assert!(scene.avatar_xz[1] > start_xz[1], "holding W must advance avatar forward");
    assert_eq!(session.backend.rumbles.len(), 1);
    assert_eq!(session.hid_ring.poll_syscalls(), 0, "SexOS HID ring uses zero poll syscalls");

    // Frame 2: gamepad climb (South) + right stick + resize event + audio drain.
    session.backend.clock_us += 16_667;
    let start_y = scene.avatar_y;
    let pkt = SdlGamepadPacket {
        pad_id: 0,
        buttons_mask: SdlGamepadPacket::BTN_SOUTH,
        left_x: 24_000,
        left_y: 0,
        right_x: -16_000,
        right_y: 8_000,
        left_trigger: 0,
        right_trigger: 30_000,
    };
    let wire = pkt.encode();
    let decoded = SdlGamepadPacket::decode(&wire).expect("decode gamepad wire");
    assert_eq!(decoded, pkt);
    decoded.apply_to_server(&mut session.input, 0);
    session.backend.events.push_back(PlatformInputEvent::GamepadAxis {
        pad: 0, axis: GamepadAxisId::LeftStickX, value: 0.75,
    });
    session.backend.events.push_back(PlatformInputEvent::GamepadButton {
        pad: 0, button: GamepadButtonId::South, pressed: true, strength: 1.0,
    });
    session.backend.events.push_back(PlatformInputEvent::Resize { width: 400, height: 225 });
    let _ = session.tick(|surf, inp, dt, rate, audio_out| {
        scene.step_and_render(surf, inp, dt);
        if let Some(out) = audio_out { scene.synthesize_ambient_audio(rate, dt, out); }
    });
    assert!(scene.avatar_y > start_y, "South button while jetpack active climbs");
    assert_eq!(session.scanout.width(), 400);
    assert_eq!(session.backend.surface.width, 400);
    let drained = session.backend.audio.drain_frames(512);
    assert_eq!(drained.len(), 512);
    assert!(drained.iter().any(|f| f[0] != 0 || f[1] != 0));

    // Frame 3: Alt+Enter decoded via SDL bridge (`SEX_SDL_MOD_ALT`) toggles fullscreen off; Pause pauses audio.
    session.backend.clock_us += 16_667;
    let mut ptr = [0.0, 0.0];
    let alt_enter_raw = SdlRawEvent {
        kind: SEX_SDL_KEY,
        code: 0x1C,
        detail: SEX_SDL_MOD_ALT,
        ..Default::default()
    };
    let alt_enter_ev = decode_sdl_event(&alt_enter_raw, &mut ptr).expect("decode Alt+Enter");
    assert!(matches!(alt_enter_ev, PlatformInputEvent::Key { key: KeyCode::Enter, pressed: true, alt: true, .. }));
    session.backend.events.push_back(alt_enter_ev);
    session.backend.events.push_back(PlatformInputEvent::Key {
        key: KeyCode::Escape, pressed: true, ctrl: false, shift: false, alt: false,
    });
    let _ = session.tick(|surf, inp, dt, rate, audio_out| {
        scene.step_and_render(surf, inp, dt);
        if let Some(out) = audio_out { scene.synthesize_ambient_audio(rate, dt, out); }
    });
    assert!(session.paused);
    assert!(session.backend.audio.paused);
    assert!(!session.backend.surface.fullscreen_requested);

    // Frame 4: unpause and request close via window event.
    session.backend.clock_us += 16_667;
    session.backend.events.push_back(PlatformInputEvent::Key {
        key: KeyCode::Escape, pressed: false, ctrl: false, shift: false, alt: false,
    });
    let _ = session.tick(|surf, inp, dt, rate, audio_out| {
        scene.step_and_render(surf, inp, dt);
        if let Some(out) = audio_out { scene.synthesize_ambient_audio(rate, dt, out); }
    });
    session.backend.clock_us += 16_667;
    session.backend.events.push_back(PlatformInputEvent::Key {
        key: KeyCode::Escape, pressed: true, ctrl: false, shift: false, alt: false,
    });
    session.backend.events.push_back(PlatformInputEvent::Close);
    let _ = session.tick(|surf, inp, dt, rate, audio_out| {
        scene.step_and_render(surf, inp, dt);
        if let Some(out) = audio_out { scene.synthesize_ambient_audio(rate, dt, out); }
    });
    assert!(!session.paused);
    assert!(session.quit_requested);

    // Check rendered framebuffer contains non-black pixels from the Fernbank horizon.
    assert!(session.backend.surface.last_xrgb.iter().any(|&px| px != 0));
    let logs = session.backend.logs.clone();
    let receipt = session.shutdown();
    assert!(receipt.clean_shutdown);
    assert_eq!(receipt.frames, 5);
    assert!(receipt.audio_stats.frames_submitted > 0);
    assert!(receipt.audio_stats.nonsilent_frames > 0);
    assert!(!receipt.audio_stats.open);
    assert_eq!(receipt.fullscreen_toggles, 1);
    assert!(receipt.gamepad_events >= 2);
    assert!(logs.iter().any(|l| l.starts_with("[fpkit.ready]")));
    assert!(logs.iter().any(|l| l.starts_with("[fpkit.frame]")));
    assert!(logs.iter().any(|l| l.starts_with("[fpkit.fullscreen]")));
}

#[test]
fn parses_upstream_fp_engine_fernbank_island_config_and_strips_host_paths() {
    let checked_in = std::fs::read_to_string(
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("bundles/fernbank-island/island_config.json"),
    )
    .expect("read checked-in island_config.json");
    let cfg = IslandConfig::parse(&checked_in).expect("parse checked-in island_config.json");
    assert_eq!(cfg.id, "fernbank-island");
    assert_eq!(cfg.dropped_unsafe_roots, 0);
    assert_eq!(cfg.asset_roots, vec!["assets/props", "assets/materials"]);

    // Verify exact compatibility against the real fp-engine checkout when available.
    let upstream = PathBuf::from("/Users/xmacbookm5/Projects/deluxeSoftware/fp-engine/templates/fernbank-island/island_config.json");
    if let Ok(text) = std::fs::read_to_string(&upstream) {
        let up_cfg = IslandConfig::parse(&text).expect("parse real fp-engine island_config.json");
        assert_eq!(up_cfg.id, "fernbank-island");
        assert_eq!(up_cfg.seed, 44920260717);
        assert!(up_cfg.dropped_unsafe_roots >= 3, "host /Users/... roots must be stripped");
        assert!(up_cfg.asset_roots.iter().all(|r| !r.starts_with('/') && !r.contains("..")));
    }
}

#[test]
fn manifest_validation_rejects_bad_levels_and_path_traversal() {
    assert!(FpProject::parse(r#"{"name":"Bad","launch":{"level":"unknown-world"}}"#)
        .is_err_and(|e| matches!(e, BundleError::UnsupportedLevel(_))));
    assert!(FpProject::parse(r#"{"name":"Bad","launch":{"render_scale":9.0}}"#).is_err());
    assert!(FpProject::parse(r#"{"name":"Bad","plugins":["../escape"]}"#).is_err());
    assert!(validate_confined_path("../secret").is_err());
    assert!(validate_confined_path("/etc/passwd").is_err());
    assert!(validate_confined_path("assets\\win.bin").is_err());
    assert!(validate_confined_path("assets/props/tree.glb").is_ok());

    let plugin = PluginManifest::parse(r#"{
        "id":"jetpack","name":"Jetpack","category":"gameplay","status":"shipping",
        "crate":"foreplay-gameplay","paths":["crates/foreplay-gameplay/src"],
        "entry":["AvatarMode"],"controls":{"J":"Toggle jetpack"},"depends":[],"tags":["sandbox"],
        "license":"MPL-2.0"
    }"#).expect("parse plugin");
    assert_eq!(plugin.status, PluginStatus::Shipping);
    assert_eq!(plugin.controls.get("J").map(String::as_str), Some("Toggle jetpack"));
}

#[test]
fn sexshop_manifest_and_catalog_round_trip() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("bundles/fernbank-island");
    let text = std::fs::read_to_string(dir.join("sexshop.manifest")).expect("read sexshop.manifest");
    let m = SexshopManifest::parse(&text).expect("parse sexshop manifest");
    assert_eq!(m.name, "fernbank");
    assert_eq!(m.level, "fernbank-island");
    assert!(m.fullscreen_default);
    assert!(m.gamepad_supported);

    let re = SexshopManifest::parse(&m.to_manifest_text()).expect("reparse");
    assert_eq!(re, m);

    let line = m.to_catalog_line("fernbank-0.1.0.sexpkg", 123_456, &"ab".repeat(32), true)
        .expect("emit catalog line");
    assert!(line.contains("name=fernbank version=0.1.0 file=fernbank-0.1.0.sexpkg"));
    assert!(line.contains("category=games featured=1 summary="));

    assert!(SexshopManifest::parse("name=BAD\nversion=0.1.0").is_err());
    assert!(SexshopManifest::parse("name=ok\nversion=0.1.0\ngrant=root").is_err());
    assert!(SexshopManifest::parse("name=ok\nversion=0.1.0\nfpkit_project=../escape").is_err());
    assert!(SexshopManifest::parse("name=ok\nversion=0.1.0\nfpkit_fullscreen=maybe").is_err());
    assert!(SexshopManifest::parse("name=ok\nversion=0.1.0\nfpkit_gamepad=2").is_err());

    // Integer JSON hardening: reject float seeds and honor sexshop fpkit_project + fpkit_level match.
    let mut bad_seed = std::fs::read_to_string(dir.join("island_config.json")).unwrap();
    bad_seed = bad_seed.replace("44920260717", "44920260717.5");
    assert!(IslandConfig::parse(&bad_seed).is_err(), "fractional u64 seed must fail");

    let mut custom = MemoryBundleMount::new("/data/sexport/games/custom");
    custom.insert("sexshop.manifest", b"name=custom\nversion=0.1.0\nprogram=custom\nfpkit_level=fernbank-island\nfpkit_project=alt/Custom.fpproject\n".to_vec()).unwrap();
    custom.insert("alt/Custom.fpproject", br#"{"name":"Custom","launch":{"level":"fernbank-island"}}"#.to_vec()).unwrap();
    let desc = custom.load_descriptor("custom").expect("honors fpkit_project from sexshop.manifest");
    assert_eq!(desc.project.name, "Custom");
}

#[test]
fn launcher_discovery_launch_args_and_focused_pad_routing() {
    // Absent roots leave default launcher state untouched.
    let mut empty = FakeLauncherDisk::default();
    assert!(discover_foreplay_bundles(&mut empty).is_empty());

    let bundle_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("bundles/fernbank-island");
    let mut disk = FakeLauncherDisk::default();
    disk.dirs.insert("/data/sexport/games".into(), vec![
        LauncherDirEntry { name: "fernbank".into(), is_dir: true },
        LauncherDirEntry { name: "../evil".into(), is_dir: true },
        LauncherDirEntry { name: "badlevel".into(), is_dir: true },
    ]);
    disk.files.insert(
        "/data/sexport/games/fernbank/Game.fpproject".into(),
        std::fs::read(bundle_dir.join("Game.fpproject")).unwrap(),
    );
    disk.files.insert(
        "/data/sexport/games/fernbank/sexshop.manifest".into(),
        std::fs::read(bundle_dir.join("sexshop.manifest")).unwrap(),
    );
    disk.files.insert(
        "/data/sexport/games/badlevel/Game.fpproject".into(),
        br#"{"name":"Bad","launch":{"level":"not-real"}}"#.to_vec(),
    );

    let found = discover_foreplay_bundles(&mut disk);
    assert_eq!(found.len(), 1);
    assert_eq!(found[0].id, "fernbank");
    assert_eq!(found[0].title, "Fernbank Island");
    assert_eq!(found[0].program, "fernbank");
    assert_eq!(found[0].level, "fernbank-island");
    assert!(!found[0].system_bundle);

    let fp_args = build_launch_args(
        true,
        Some("/data/sexport/games/fernbank/Game.fpproject"),
        true,
        Some("fernbank-default"),
        "--spawn harbor --bench 120",
    )
    .expect("foreplay launch args");
    assert!(fp_args.contains("--play --fullscreen --spawn harbor"));
    assert!(fp_args.contains("--project /data/sexport/games/fernbank/Game.fpproject"));
    assert!(fp_args.contains("--controller-profile fernbank-default"));
    assert!(fp_args.contains("--bench 120"));
    assert!(build_launch_args(true, Some("../bad"), true, None, "").is_err());
    assert!(build_launch_args(true, Some("-flag"), true, None, "").is_err());
    assert!(build_launch_args(true, Some("/data/a b/Game.fpproject"), true, None, "").is_err());
    assert!(build_launch_args(true, Some("/data/a;rm/Game.fpproject"), true, None, "").is_err());
    assert!(build_launch_args(true, None, true, None, "--spawn x;reboot").is_err());
    assert!(build_launch_args(true, None, true, None, "--spawn -evil").is_err());
    assert!(build_launch_args(true, None, true, Some("bad profile"), "").is_err());
    assert!(LaunchArgs::parse(["--spawn", "-evil"]).is_err());
    assert!(LaunchArgs::parse(["--project", "-evil.fpproject"]).is_err());
    assert!(LaunchArgs::parse(["--controller-profile", "a;b"]).is_err());

    // Non-Foreplay game args stay completely untouched when empty.
    assert_eq!(build_launch_args(false, None, true, None, "").unwrap(), "");
    assert_eq!(build_launch_args(false, None, true, None, "--demo 11 900").unwrap(), "--demo 11 900");

    // Focused-app gamepad routing guard.
    assert!(should_route_pad_to_launcher(false, true));
    assert!(!should_route_pad_to_launcher(true, true));
    assert!(!should_route_pad_to_launcher(false, false));
    assert_eq!(map_gamepad_to_sexport_pad(GamepadButtonId::South), Some(SexportPadButton::A));
    assert_eq!(map_gamepad_to_sexport_pad(GamepadButtonId::Start), Some(SexportPadButton::Start));
    assert_eq!(map_gamepad_to_sexport_pad(GamepadButtonId::North), None);
}

#[test]
fn audio_ring_pump_clipping_nan_backpressure_and_pause() {
    assert_eq!(f32_to_i16(f32::NAN), (0, false));
    assert_eq!(f32_to_i16(f32::INFINITY), (0, false));
    assert_eq!(f32_to_i16(1.5), (i16::MAX, true));
    assert_eq!(f32_to_i16(-1.5), (-32767, true));

    let mut sink = MemoryAudioSink::new(128);
    let mut pump = AudioRingPump::new(AudioConfig::new(48_000));
    assert!(pump.open(&mut sink));

    let loud = vec![[1.2f32, -0.5f32]; 200];
    let written = pump.pump_f32(&mut sink, &loud);
    assert_eq!(written, 128);
    assert_eq!(pump.stats().frames_dropped_full, 72);
    assert_eq!(pump.stats().clipped_samples, 200);
    assert_eq!(pump.stats().nonsilent_frames, 128);

    pump.set_paused(&mut sink, true);
    assert_eq!(pump.pump_i16(&mut sink, &[[100, -100]; 16]), 0);
    assert!(sink.drain_frames(32).is_empty());

    pump.set_paused(&mut sink, false);
    pump.set_volume(&mut sink, 50);
    let out = sink.drain_frames(128);
    assert_eq!(out.len(), 128);
    assert!(out[0][0] > 15_000 && out[0][0] < 17_000);
    pump.close(&mut sink);
    assert!(!pump.stats().open);
}

#[test]
fn frame_pacer_respects_real_refresh_rates_including_360hz() {
    for (hz, expected_us) in [(60, 16_666), (120, 8_333), (360, 2_777)] {
        let mut ds = DisplaySettings::default();
        ds.frame_rate_cap = FrameRateCap::MonitorRefresh;
        ds.monitor_refresh_hz = hz;
        assert_eq!(ds.target_frame_us(), Some(expected_us));
        let mut pacer = FramePacer::new(&ds);
        pacer.record_present(0);
        pacer.record_present(expected_us);
        pacer.record_present(expected_us * 2);
        assert_eq!(pacer.dropped_deadlines, 0);
        assert!(pacer.avg_fps_x10() >= hz * 10 - 5);
    }
    let unknown = DisplaySettings::default();
    assert_eq!(unknown.target_frame_us(), None, "do not invent 60 Hz when unknown");
}

#[test]
fn sdl_bridge_decodes_keys_keyup_pointer_resize_fullscreen_close() {
    let mut ptr = [10.0, 20.0];
    assert_eq!(ps2_scancode_to_keycode(0x11), Some(KeyCode::KeyW));
    assert_eq!(ps2_scancode_to_keycode(0x4D), Some(KeyCode::ArrowRight));
    assert_eq!(ps2_scancode_to_keycode(0x57), Some(KeyCode::F11));

    let down = SdlRawEvent { kind: SEX_SDL_KEY, code: 0x11, shift: 1, control: 0, ..Default::default() };
    assert!(matches!(
        decode_sdl_event(&down, &mut ptr),
        Some(PlatformInputEvent::Key { key: KeyCode::KeyW, pressed: true, shift: true, .. })
    ));
    let up = SdlRawEvent { kind: SEX_SDL_KEY_UP, code: 0x11, ..Default::default() };
    assert!(matches!(
        decode_sdl_event(&up, &mut ptr),
        Some(PlatformInputEvent::Key { key: KeyCode::KeyW, pressed: false, .. })
    ));
    let mv = SdlRawEvent { kind: SEX_SDL_POINTER, pointer: SEX_SDL_PTR_MOVE, x: 25, y: 50, ..Default::default() };
    assert_eq!(
        decode_sdl_event(&mv, &mut ptr),
        Some(PlatformInputEvent::MouseMotion { x: 25.0, y: 50.0, dx: 15.0, dy: 30.0 })
    );
    let btn = SdlRawEvent { kind: SEX_SDL_POINTER, pointer: SEX_SDL_PTR_DOWN, detail: 2, x: 25, y: 50, ..Default::default() };
    assert_eq!(
        decode_sdl_event(&btn, &mut ptr),
        Some(PlatformInputEvent::MouseButton { button: MouseButtonId::Right, pressed: true })
    );
    let wheel = SdlRawEvent { kind: SEX_SDL_POINTER, pointer: SEX_SDL_PTR_WHEEL, detail: -3, ..Default::default() };
    assert_eq!(decode_sdl_event(&wheel, &mut ptr), Some(PlatformInputEvent::MouseWheel { dy: -3.0 }));
    let up_btn = SdlRawEvent { kind: SEX_SDL_POINTER, pointer: SEX_SDL_PTR_UP, detail: 0, x: 25, y: 50, ..Default::default() };
    assert_eq!(
        decode_sdl_event(&up_btn, &mut ptr),
        Some(PlatformInputEvent::MouseButton { button: MouseButtonId::Left, pressed: false })
    );
    let resize = SdlRawEvent { kind: SEX_SDL_RESIZE, x: 1920, y: 1080, ..Default::default() };
    assert_eq!(decode_sdl_event(&resize, &mut ptr), Some(PlatformInputEvent::Resize { width: 1920, height: 1080 }));
    let fs = SdlRawEvent { kind: SEX_SDL_FULLSCREEN, detail: 1, ..Default::default() };
    assert_eq!(decode_sdl_event(&fs, &mut ptr), Some(PlatformInputEvent::FullscreenChanged(true)));
    let close = SdlRawEvent { kind: SEX_SDL_CLOSE, ..Default::default() };
    assert_eq!(decode_sdl_event(&close, &mut ptr), Some(PlatformInputEvent::Close));
}

#[test]
fn controller_binding_round_trip_stick_calibration_and_runtime_primitives() {
    let mut binding = ControllerBinding::fernbank_default();
    binding.deadzone = 0.18;
    binding.sensitivity = 1.25;
    binding.remap("jump", "pad:RightTrigger").expect("remap jump");
    let text = binding.to_config_text();
    let parsed = ControllerBinding::parse_config_text(&text).expect("parse binding");
    assert_eq!(parsed.deadzone, 0.18);
    assert_eq!(parsed.sensitivity, 1.25);
    assert_eq!(parsed.bindings.get("jump"), Some(&vec!["pad:RightTrigger".to_string()]));

    let calib = StickCalibration::default();
    assert_eq!(calib.apply_radial([0.05, 0.05]), [0.0, 0.0]);
    assert_eq!(calib.apply_radial([f32::NAN, 0.5]), [0.0, 0.0]);
    assert!((calib.apply_radial([1.0, 0.0])[0] - 1.0).abs() < 1e-4);
    let bad_calib = StickCalibration { multiplier: f32::NAN, deadzone: 0.12, anti_deadzone: 0.0 };
    assert_eq!(bad_calib.apply_radial([0.8, 0.0]), [0.0, 0.0]);
    let bad_dz = StickCalibration { multiplier: 1.0, deadzone: f32::INFINITY, anti_deadzone: 0.0 };
    assert_eq!(bad_dz.apply_radial([0.8, 0.0]), [0.0, 0.0]);
    assert!(ControllerBinding::parse_config_text("invert_y=maybe\n").is_err());

    let mut srv = InputServer::new(parsed.to_input_map());
    srv.stick_calibration = parsed.to_calibration();
    srv.begin_frame();
    srv.feed_event(InputEvent::GamepadButton { pad: 0, button: GamepadButtonId::RightTrigger, pressed: true, strength: 1.0 });
    assert!(srv.is_action_just_pressed("jump"));

    let plan = CorePinningPlan::for_host(HostTarget::SexOsSilkUserspace, 8);
    assert!(plan.is_fully_isolated());
    assert_eq!(plan.core_for(CoreRole::NetRingAndAudioDsp), 3);

    let mut ch = PdxPartnerChannel::new(HostTarget::SexOsSilkUserspace, 8);
    let msg = PdxMessage {
        from: PdxDomain::ForeplayRuntime,
        to: PdxDomain::SilkCompositor,
        opcode: 0x10C,
        cap_handle: 1,
        arg0: 1,
        arg1: 0,
    };
    let receipt = ch.call_wait(msg).expect("call_wait");
    assert_eq!(receipt.handoff_syscalls, 0);
    assert_eq!(ch.recv(), Some(msg));

    let mut lend = HostDirectStorageLend::new(HostTarget::SexOsSilkUserspace);
    assert_eq!(
        lend.submit_transfer(DirectStorageTransferRequest {
            op: DirectStorageOp::OpLend, nvme_lba: 0, bar1_va: 0, byte_len: GPUDIRECT_PAGE_BYTES
        }),
        Err(DirectStorageError::NullBar1Va)
    );
    assert_eq!(
        lend.submit_transfer(DirectStorageTransferRequest {
            op: DirectStorageOp::OpLend, nvme_lba: 0, bar1_va: u64::MAX - 0x100, byte_len: GPUDIRECT_PAGE_BYTES
        }),
        Err(DirectStorageError::Overflow)
    );
    assert_eq!(
        lend.submit_transfer(DirectStorageTransferRequest {
            op: DirectStorageOp::OpLend, nvme_lba: 0, bar1_va: 0x1004, byte_len: GPUDIRECT_PAGE_BYTES
        }),
        Err(DirectStorageError::UnalignedBar1Va { bar1_va: 0x1004 })
    );
    let ok = lend.submit_transfer(DirectStorageTransferRequest {
        op: DirectStorageOp::OpLend, nvme_lba: 64, bar1_va: 0x20_0000, byte_len: GPUDIRECT_PAGE_BYTES
    }).expect("aligned transfer");
    assert_eq!(ok.cpu_bounce_bytes, 0);
    assert_eq!(ok.syscall_number, Some(SEXOS_SYSCALL_GPUDIRECT_LEND));
    lend.quarantine_uncertain_range(0x20_0000, GPUDIRECT_PAGE_BYTES * 2);
    assert!(lend.is_va_quarantined(0x21_0000));
    assert!(matches!(
        lend.submit_transfer(DirectStorageTransferRequest {
            op: DirectStorageOp::OpOffer, nvme_lba: 64, bar1_va: 0x21_0000, byte_len: GPUDIRECT_PAGE_BYTES
        }),
        Err(DirectStorageError::QuarantinedVa { .. })
    ));

    let mut ring = UsermodeHidRing::new(true, 8);
    for i in 0..10u64 {
        ring.push_sample(HidSample { seq: i, ..Default::default() });
    }
    assert_eq!(ring.samples_overwritten(), 2);
    assert_eq!(ring.poll_latest_zero_alloc().unwrap().seq, 9);
    assert_eq!(ring.poll_syscalls(), 0);
}
