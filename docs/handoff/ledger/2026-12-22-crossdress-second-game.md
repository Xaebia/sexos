# Crossdress: a Direct3D game draws in a cell (megawave 6 lane P12)

Date: 2026-12-22. Issue #1557, lane P12.

## What changed

DevilutionX 1.5.5 (unmodified Windows build, Diablo's shareware data,
`scripts/fetch_devilutionx.sh`) runs in a Crossdress cell and draws: SDL2's
Direct3D 9 renderer on DXVK's unmodified `d3d9.dll`, on the Vulkan bridge.

What it needed:

- A DLL that is unloaded and loaded again starts from its file's bytes
  (`WinProcess::refresh_image`). The host kept one view per image, so a reloaded
  `ucrtbase` kept its old data and its start code hung on a lock.
- Program arguments and environment variables (`WineSetup.args`, `.env`;
  `crossdress-vk --env NAME=value ... <exe> [arguments]`).
- `NtQuerySystemInformation` class 1 (processor), `NtCreateIoCompletion` refused by
  name, the length of `wine_dbg_write` read as 32 bits (DXVK's log lines were lost).
- The cell's own DLLs: `EnumDisplayDevicesA` (DXVK's Direct3D 9 lists adapters by
  display; without it there were none and `CreateDevice` failed),
  `SetProcessDPIAware`, `SHGetFolderPath` (a `userdata` folder beside the program),
  `PathFileExistsW` (new SHLWAPI), `SystemFunction036` (random bytes), failing
  values for socket, adapter list and crypto stubs, stub DLLs for six more names.
- The bundle carries `d3d9.dll` and a `files.txt` list.

Not done: sound (`waveOutOpen` is a stub, the game runs silent), SDL's Direct3D 11
renderer (it treats DXVK's unimplemented `SetRotation` as fatal, so SDL takes
Direct3D 9, which is first in its order anyway).

## Numbers (test host, native test vCPU, lavapipe; not a speed measurement)

200 s: 161 frames presented, 8,425 Vulkan calls (3,093 in batches), 0 refused,
5 threads.

## Checks

- `cargo test --locked -p sex-crossdress -p sex-crossdress-vk`: all pass.
- `CROSSDRESS_GAME_DIR=$(scripts/fetch_devilutionx.sh) CROSSDRESS_GAME_EXE=devilutionx.exe
  CROSSDRESS_CELL_MIB=1024 cargo test -p sex-crossdress-vk --test dxvk a_game_from -- --nocapture`

## x17

Not run yet. `--game` now gives the cell 1 GiB (this game needs it); `--mib` still overrides.
