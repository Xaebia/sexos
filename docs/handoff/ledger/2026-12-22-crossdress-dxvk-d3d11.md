# Crossdress: Direct3D 11 through DXVK in a cell (2026-12-22)

Lane P12 (issue 1557), step G4. A Windows program's Direct3D 11 calls now run through
DXVK 2.5.3 (unmodified release DLLs) in a Crossdress cell and reach the host's Vulkan
driver through the bridge. Proven on the test host (lavapipe); not yet on the x17.

## What is new

- `crates/sex-crossdress-vk/guest/win/`: the cell's own `USER32.dll` (windows as
  rectangles with window longs, one display `DISPLAY1` with one mode, exported
  `crossdress_display` for the host to set), `GDI32.dll` (no device contexts) and
  `ADVAPI32.dll` (an empty registry, `AllocateLocallyUniqueId`). Exactly what DXVK's
  `d3d11.dll` and `dxgi.dll` import, plus `CreateWindowEx`/`DestroyWindow` for the test
  programs. Built by `build_win.sh` with clang, lld-link and the mingw-w64 headers.
- `scripts/fetch_dxvk.sh`: DXVK 2.5.3's release archive, SHA-256 pinned
  (`CROSSDRESS_DXVK_DIR`). Listed in `docs/BRIDGE_LEDGER.md` section 5.
- `guest/test/d3d11_clear.c`, `d3d11_triangle.c`, `build_d3d11.sh`: device and swap
  chain on a window, clear, a triangle from a vertex buffer with vertex and pixel
  shader and a constant buffer, read back every frame, present.
  `d3d11_shaders.h` holds the two compiled shaders (from Wine's tests, LGPL, source in
  comments): the build has no HLSL compiler (Ubuntu's vkd3d-compiler 1.2 has none).
- `tests/dxvk.rs`: both programs in a cell on the native test vCPU. Results here:
  clear 953 Vulkan calls, 4 threads; triangle 1,238 Vulkan calls, 5 threads; 0 refused.
- `crates/sex-crossdress`: `NtDuplicateObject`; a relocated image's header now names
  its new base (Windows does this; without it Wine's loader relocated the image a
  second time, which is why no relocated DLL had worked under Wine before: vulkan-1.dll
  was the first, once ucrtbase took its preferred base).
- CI: `mesa-nvk.yml` job `bridge` installs `mingw-w64-common` and fetches DXVK.

## Not covered, named

- The x17: `apps/crossdress-vk` still runs only the built-in Vulkan triangle. It needs
  Wine's DLLs, DXVK and these DLLs staged and the Wine start path.
- USER32 has no window classes, messages, input or cursor: a real game needs them.
- One display mode; `ChangeDisplaySettingsExW` refuses other modes.
- Present goes to a headless surface in the tests; frame pacing is unmeasured.
- Every Vulkan call is one exit from the cell (no batching yet).

## Later the same day: the x17 path

- `apps/crossdress-vk`: `--wine <dir>` starts the program through Wine's loader
  (`sex_crossdress::wine::load` and `run`) with every DLL and NLS table of that folder;
  256 MiB cell by default in that mode; the stop line also gives syscalls, threads and
  thread switches. Line `[crossdress.vk.wine] dir=... dlls=... nls=... apiset=...`.
- `apps/crossdress-vk/bundle_win.sh`: puts the folder together (Wine's DLLs, DXVK,
  vulkan-1.dll, the cell's DLLs, `vk_triangle_dll.exe`, `d3d11_clear.exe`,
  `d3d11_triangle.exe`, SHA256SUMS; 27 files, 36 MiB). The Mesa workflow publishes it as
  `crossdress-win/` on the fork's `vendor/nvk-programs-<commit>` branch.
- x17 command: `run crossdress-vk --wine /data/crossdress-win /data/crossdress-win/d3d11_triangle.exe`,
  pass = `[crossdress.vk.out] [d3d11.triangle] PASS triangle=1 frames=8` and
  `[crossdress.vk.stop] reason=exited code=0x0`. Not run yet.

## Message loop and input

- The cell's `USER32.dll` now has window classes (`RegisterClass*`), `WM_NCCREATE` /
  `WM_CREATE` / `WM_DESTROY`, the first-show messages, one message queue for the
  process (`PeekMessage`, `GetMessage`, `PostMessage`, `PostQuitMessage`,
  `DispatchMessage`, `SendMessage`, `DefWindowProc`), key and cursor state
  (`GetKeyState`, `GetAsyncKeyState`, `GetCursorPos`), `GetSystemMetrics`, cursor and
  icon handles, `MessageBox` (answers the default button, shows nothing).
- Input reaches it through a second host callback, `process::WINDOW_CALLBACK` (30):
  1 = next input message of the host's window, 3 = the display size.
- `apps/crossdress-vk` turns its SexOS window's keys, pointer and close into
  `WM_KEYDOWN`/`WM_KEYUP`/`WM_CHAR`, the mouse messages and `WM_CLOSE` (a program with a
  message loop gets 3 s to close by itself). The key table for keys beyond the main
  block is a guess from one known code (right Control 0x61), named in the source.
- `[crossdress.vk.frames] n= fps= avg_us= max_us= over_17ms= over_33ms=` once a second:
  the time from one shown frame to the next.
- `guest/test/d3d11_spin.c`: window class, window procedure, message loop, a turning
  triangle with `Present(1)`, ends on close or after 600 frames. Host test with
  scripted input: `PASS frames=7 created=1 sized=1 keys_down=1 keys_up=1 clicks=1 closed=1`.
- Not there: timers, `WM_PAINT`, child windows, raw input, XInput, clipboard, IME,
  per-thread queues, window text, cursor shapes, relative mouse mode.
