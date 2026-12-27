# Crossdress: named stubs for the Windows calls a game imports (megawave 6 lane P12)

Date: 2026-12-22. Issue #1557, lane P12.

## What changed

A game imports hundreds of Windows calls the cell does not have (vkQuake with its
SDL2: 116 from USER32, 32 from GDI32, and IMM32, OLE32, OLEAUT32, SETUPAPI, SHELL32,
VERSION, WINMM, WS2_32). Wine's loader refuses a program with one missing import.

- `crates/sex-crossdress-vk/guest/win/make_stubs.py`: `scan` adds the imports of a
  game folder to `imports.txt` (those that neither Wine's DLLs, the bridge, DXVK nor
  the game's own folder provide); `gen` writes, per DLL, a stub for each listed call
  that the hand-written DLL lacks. A stub tells the host its name once (window
  callback, operation 4) and returns 0.
- `imports.txt`: the calls of DXVK 2.5.3 and of vkQuake 1.32.2 (264 lines, 11 DLLs).
- `build_win.sh` builds all eleven DLLs; the bundle and the fixed name list of
  `crossdress-vk --wine` carry them.
- `crossdress-vk` logs `[crossdress.vk.stub] dll!Function`; the host test logs
  `[vk.<tag>.stub]`. These lines are the list of what to implement next.
- `tests/dxvk.rs`: `a_game_from_a_folder_runs` runs a game folder from this machine
  when CROSSDRESS_GAME_DIR and CROSSDRESS_GAME_EXE are set. It is a tool, not a
  check, and does nothing without them.

## Named limits

- A stub returning 0 is a guess at "failed" or "nothing": right for most calls, wrong
  for some (a size, a handle that must exist). Each one a game calls shows in the log.
- No game has run with these yet: the first run of vkQuake on the test host was not
  made (it would execute a downloaded program on the build machine's native test
  vCPU, which has no isolation).

## Checks

- `cargo test -p sex-crossdress-vk --test dxvk`: the three Direct3D 11 programs pass
  with the stub DLLs loaded, no stub line (they call none).
- `apps/crossdress-vk/build.sh` builds; `bundle_win.sh` gives 36 files.

## Later the same day: the first game runs (vkQuake 1.32.2, shareware data)

`scripts/fetch_vkquake.sh` fetches the game (pinned). On the test host (native test
vCPU, lavapipe) the unmodified Windows build loads with its SDL2 and codec DLLs, reads
the shareware data, opens its window, creates its Vulkan device and draws: 4 presents
and 12,029 Vulkan calls in 200 s, 0 refused. The test vCPU copies the cell's memory at
every exit, so this says nothing about speed; a Quake frame is about 3,000 Vulkan calls.

What the runs named, and what was done:

- The program's own folder was not in the DLL search path (wine.rs): added, first.
- `KUSER_SHARED_DATA` time never advanced (GetTickCount and timeGetTime read it without
  a system call): `nt::update_clock` at every exit, tick multiplier set.
- `NtOpenSection` (not found), `NtSetThreadExecutionState`.
- SHELL32 `CommandLineToArgvW` (SDL's main needs it); about 60 USER32 calls for SDL2
  (display devices, key maps, window properties, raw input refused, timers without
  WM_TIMER, clipboard refused, hooks, icons); GDI32 screen format and DIB sections;
  WINMM timer calls and zero sound devices; WS2_32 start fails (no network yet); OLE32
  starts and has no classes.
- A stub returning 0 claimed success for `CoCreateInstance` (crash in SDL's DirectInput
  start). `stub_returns.txt` now gives stubs a failing value where 0 means success.
- The bridge showed `VK_KHR_ray_query` while hiding `VK_KHR_acceleration_structure`
  (one of its commands is unsupported): the generator now hides an extension whose
  required extensions are hidden (320 of 358 shown, was 329). `gen/check.sh` no longer
  pipes the generator into `head` (it died on the closed pipe).
- Test vCPU: time slices from a per-thread timer (`Native::time_slices`), the stack and
  registers at a guest fault.

Still stubs that vkQuake calls: `gdi32!GetICMProfileW`, `shell32!DragAcceptFiles`,
`user32!SetClassLongPtrA`, `winmm!waveOutOpen` (no sound yet). Not run on the x17 yet.
