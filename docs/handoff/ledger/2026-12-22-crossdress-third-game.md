# Crossdress: a Direct3D 12 game draws in a cell (megawave 6 lane P12)

Date: 2026-12-22. Issue #1557, lane P12.

## What changed

Woof! 15.2.0 (a Doom engine, unmodified Windows build) with the Freedoom levels runs
in a Crossdress cell and draws: SDL2's Direct3D 12 renderer on VKD3D-Proton 2.14.1
(unmodified `d3d12.dll`, `d3d12core.dll` beside the game), on the Vulkan bridge.
`scripts/fetch_woof.sh` fetches the pinned files.

What it needed:

- Vulkan waits let the cell's other threads run. One vCPU serves all threads of a
  cell, so `vkWaitSemaphores` inside the host stopped the thread whose submit ends the
  wait (VKD3D waits for its own later submits). With `Bridge::poll_waits` the bridge
  only looks (timeout 0) for `vkWaitForFences`, `vkWaitSemaphores(KHR)` and
  `vkAcquireNextImageKHR`; when the wait is not over, `Host::callback_again` has the
  run loop pause the thread 1 ms and make the same call again, until the program's
  own timeout. The guest DLL sends these commands without the batch list and without
  its lock (`crossdress_vk_wait`), so other threads can call Vulkan meanwhile.
  Cost: a wait ends up to 1 ms late.
- A surface without a size gets the window's (`Platform::surface_extent`): a headless
  host surface reports "any size", which Windows surfaces never do and VKD3D takes for
  "no window yet". SexOS surfaces report their size, so this is for the test host.
- Waitable timers (`NtCreateTimer`, `NtSetTimer`, `NtCancelTimer`, periodic too),
  `NtQueryTimerResolution`, `NtSetTimerResolution`, `NtAreMappedFilesTheSame`.
- A registry of values the host sets (`NtState::registry`, `NtOpenKey`,
  `NtQueryValueKey`), used for one thing: the Windows version Wine reports
  (`crossdress-vk --winver win7`). SDL 2.30 asks the swap chain to set a rotation on
  Windows 8 and newer, DXVK's DXGI 2.5.3 refuses, and SDL gives up; on "Windows 7" SDL
  does not ask. (DXVK's main branch accepts the call; no release has it yet.)
- The cell's DLLs: stub DLLs DSOUND and AVRT, MIDI and more socket stubs with failing
  values, `PathIsRelativeW`, `PathIsUNCW`, `MsgWaitForMultipleObjectsEx`.
- The game test prints which Vulkan commands a game made and the last forty.

Not done: sound and music (DirectSound, wave and MIDI are stubs). No test of its own
for timers, the registry and the paused callback: the three game runs exercise them.

## Numbers (test host, native test vCPU, lavapipe; not a speed measurement)

840 s: first frame on screen after 452 s (the test vCPU copies the cell's memory at
every exit), then 49 frames, 8,457 Vulkan calls, 0 refused, 8 threads.

## Checks

- `cargo test --locked -p sex-crossdress -p sex-crossdress-vk`: all pass.
- `gen/check.sh`: generated files fresh. `scripts/drag_host_gate.sh`: PASS.
- `D=$(scripts/fetch_woof.sh); CROSSDRESS_GAME_DIR=$D CROSSDRESS_GAME_EXE=woof.exe
  CROSSDRESS_GAME_WINVER=win7 CROSSDRESS_GAME_ENV=SDL_RENDER_DRIVER=direct3d12
  CROSSDRESS_CELL_MIB=512 CROSSDRESS_GAME_SECONDS=840 cargo test -p sex-crossdress-vk
  --test dxvk a_game_from -- --nocapture`

## x17

Not run yet.
