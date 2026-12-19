# Foreplay (`fp-engine`) → SexOS Target Integration Patch Specification

> **Status 2026-12-18 (Claude, lane P13):** sections 2A-2C below are now done another way.
> - The engine side landed in Foreplay PR 11 (xirtus/Foreplay `f1087c1`): winit, gilrs and cpal are desktop-only, the island builds for `x86_64-sex-std`, and `foreplay_showcase::play::host::HostSession` runs the game inside a host program (RGBA frames out, keys/mouse in, f32 sound out).
> - The SexOS program is `apps/fernbank` (bin `fernbank`, matching `FERNBANK_PROGRAM` and the bundle manifest). It uses `sex_std::window()` and `sex_app::sound::Sound` directly, not SDL. It has its own workspace, so the engine stays out of the SexOS lock file and CI.
> - Vulkan: `vendor/wgpu-sexos` patches wgpu 30.0.2 to build its Vulkan backend on hermit, taking the entry from a linked Mesa NVK (`vk_icdGetInstanceProcAddr`). There is no loader and no `libvulkan_sexos`. `--features nvk` links `libvulkan_nouveau.a` from `SEXOS_NVK_LIB_DIR`; the Mesa NVK port publishes it on fork xirtus/sexos-surculus (branch `vendor/nvk-lib-2949d6448`, commit fd6d8208), and the program links with it unmodified.
> - The bundle's `Game.fpproject` now lists the real catalog plugin ids (fpkit's sandbox template), so the plugin gate keeps every activity on.

This document specifies the minimal changes needed inside
`/Users/xmacbookm5/Projects/deluxeSoftware/fp-engine` (kept untouched during
SexOS Megawave 6 Lane P13) to compile and launch **Fernbank Island** natively
against SexOS's `crates/sex-fpkit`, `crates/sex-sdl`, and `apps/sexport`.

## 1. Existing SexOS-side infrastructure (landed in this PR)
- **`crates/sex-fpkit`** (`#![no_std]`, zero external deps, `#![forbid(unsafe_code)]`):
  - Parses `Game.fpproject`, `*.fplugin`, `templates/fernbank-island/island_config.json`,
    and `sexshop.manifest` (`sex-pkg` compatible; strips host `/Users/...` asset paths).
  - Implements `StickCalibration`, `InputMap`/`InputServer`, `ControllerBinding`
    (`controls.cfg`), `UsermodeHidRing`, `SdlGamepadPacket`, `RumbleQueue`.
  - Implements `DisplaySettings`, `SexOsScanoutSurface` (RGBA8 → XRGB8888 blit +
    dirty rects + Silk resize handshake), refresh-rate-aware `FramePacer` (no hardcoded
    60 Hz constant), `AudioRingPump` (stereo `i16`, `8_000..=192_000 Hz`).
  - Implements `FpkitSession<B: PlatformBackend>`, `FernbankVerifyScene`, and
    confined Sexport launcher discovery/launch-arg helpers.
- **`crates/sex-sdl`**:
  - Adds `SEX_SDL_KEY_UP` (`5`), `SEX_SDL_FULLSCREEN` (`6`), `SEX_SDL_MOD_ALT`, `SEX_SDL_MOD_KEYPAD`,
    `sex_sdl_window_set_fullscreen`, and `sex_sdl_window_fullscreen` (wired to existing `sex_app::Window`).
  - Wires `SEXOS_SetWindowFullscreen` (syncing `display->fullscreen_window` and `last_fullscreen_flags`),
    individual modifier tracking (`LSHIFT`/`RSHIFT`/`LCTRL`/`RCTRL`/`LALT`), `F11`/`F12`, and
    `SDL_WINDOWEVENT_SIZE_CHANGED` in `c/SDL_sexosvideo.c`.
- **`apps/sexport`**:
  - Wires `Platform::fullscreen` to `self.window.set_fullscreen(on)`.
  - Discovers confined Foreplay bundles under `/data/sexport/games`, `/data/sexport/foreplay`,
    `/games`, and `/store/games` without changing layout when absent.
  - Passes sanitized `--play --fullscreen/--windowed --project ... --controller-profile ...`
    arguments only to Foreplay titles (leaving `driftspark`/`velvet` args untouched).

## 2. Minimal patch needed in `fp-engine` (not applied automatically)

### A. `crates/foreplay-platform/src/sexos_runtime.rs`
Under `#[cfg(all(target_os = "hermit", feature = "sexos-userspace"))]`, delegate
`SexOsScanoutSurface::present`, `InputServer` event draining, audio ring submission,
and fullscreen requests to `sex_sdl` / `sex_fpkit` rather than desktop `winit`/`gilrs`:

```toml
# crates/foreplay-platform/Cargo.toml (add optional target-gated dependency)
[features]
sexos-userspace = ["dep:sex-fpkit"]

[target.'cfg(target_os = "hermit")'.dependencies]
sex-fpkit = { path = "../../Sex/crates/sex-fpkit", optional = true }
```

### B. `crates/foreplay-platform/Cargo.toml`
Gate `gilrs` and `winit` behind `[target.'cfg(not(target_os = "hermit"))'.dependencies]`
so `x86_64-sex-std.json` builds do not pull POSIX/AppKit/Wayland crates.

### C. `crates/foreplay-showcase/src/launch.rs`
When running on SexOS (`cfg!(target_os = "hermit")`):
1. Read `--project`, `--fullscreen`/`--windowed`, `--spawn`, `--width`, `--height`,
   and `--controller-profile` from `std::env::args()` (matching `sex_fpkit::display::LaunchArgs`).
2. Bind `wgpu` to SexOS's static Vulkan ICD (`libvulkan_sexos.a` / Mesa NVK — note:
   there is no `libvulkan_sexos.so` on SexOS; link statically).
3. Emit `[fpkit.ready]`, periodic `[fpkit.frame]`, and `[fpkit.closed]` serial lines
   for x17 verification gates.

### D. `templates/fernbank-island/island_config.json`
Remove developer-specific `/Users/xmacbookm5/...` absolute entries from shipped
bundles (use relative `assets/props` and `assets/materials` paths packed into the
signed `.sexpkg` archive). `sex-fpkit` already drops absolute/traversal roots on load.

## 3. Cross-PR Coordination Seam (PR #1571 — USB/BT Gamepads)
Open PR `#1571` (`gemini/mw5-n11-games`) owns `crates/sex-pdx/src/gamepad.rs`
(`OP_GAMEPAD_*` `0x262..=0x267`) and `crates/sex-sdl/src/controller.rs`.
This PR intentionally defines **zero** competing PDX opcodes and leaves
`SDL_JOYSTICK_DISABLED 1` in `crates/sex-sdl/c/SDL_config.h`. Once `#1571` merges:
1. Forward `sex_app::gamepad` reports into `sex_fpkit::input::SdlGamepadPacket::apply_to_server`.
2. Wire focused-window gamepad events in `apps/sexport/src/main.rs` through
   `fpkit::route_gamepad_button(btn, dr.playing(), focused)` into `dr.pad(...)`.
