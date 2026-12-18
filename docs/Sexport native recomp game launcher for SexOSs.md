# Sexport: native recomp game launcher for SexOS

Dec 4, 2026 · @Andreas Xirtus

Yes, recomp ports can make SexOS a real gaming OS much sooner than writing games ourselves, but not by just running them. The launcher is Rust; the games themselves are mostly C and C++ Linux and Windows programs that need SDL2 and a full Vulkan graphics driver. The working RTX 3070 today means display over HDMI, not 3D rendering yet, so a Vulkan graphics driver is the long pole. A native launcher is about 2 weeks; the first playable N64 game is realistically 2 to 4 months out, depending on which GPU road we pick.

## Long-run strategy: how SexOS beats Linux at gaming

Recomps are the showcase, not the strategy. Linux gaming is mostly thousands of Windows games through Proton on fast Vulkan drivers, so the order of investment is (agreed with Andreas, 2026-12-04):

1. **World-class Vulkan graphics drivers: the foundation.** RTX 3070 first, then Intel Iris Xe and Radeon 8060S. Everything below runs on them. NVIDIA's own driver running in Void Linux on the x17 serves as a differential oracle: Codex's Astra lane captures what small Vulkan apps make the driver do (allocations, command buffers, syncs, GPU output) and compares SexOS against it, using the R535 source and captures for byte-level maps of the current firmware.
2. **Sexton (our Proton) inside Crossdress.** DXVK and vkd3d-proton on our Vulkan opens the Windows game library and Steam.
3. **Where SexOS wins.** Lowest input-to-photon latency, frame pacing on the deadline scheduler, direct scanout with no compositor in the path, a game mode that owns whole cores, zero-copy NVMe to GPU loading.
4. **Sexport and recomps: the early showcase.** Light N64 ports prove the whole stack end to end first.

Hard limit: games with kernel anti-cheat (Valorant, Fortnite and others) won't run, as on Linux.

## What it is built from

The launcher is Rust, but the games are not "Rust ports". They are C and C++ programs produced by static recompilers, and that is what decides the work.

**RecompLauncher** (GPL-3, beta 0.95) is a Tauri 2 app: a Rust core in `src-tauri/` plus a web UI. Its Rust core does real work we can learn from or reuse, because its licence matches ours:

- Reads the recomplauncher.com catalog (200+ projects) and installs each game from the developer's own GitHub release, checked against GitHub's checksum. It never ships game files.
- Unpacks zip, 7z, rar, tar.xz/zst, AppImages (SquashFS and DwarFS) and disc images (GameCube/Wii, CHD, CSO) with Rust crates such as `zip`, `sevenz-rust`, `backhand`, `dwarfs`, `nod`, `chd`.
- "Easy Setup": points a game at your disc image or game folder; per-game options come from a `recomplauncher.json` the developer ships.
- Backs up saves before every update, has cloud saves, a controller-friendly Big Picture mode, CRT effects, and reads gamepads through a statically linked SDL3 (joystick + HIDAPI only).
- Supports Windows and Apple Silicon Mac; Linux installs AppImage or tarball releases unpacked into `{install}`, with saves under `{data}`.

**The ports** are where the C++ is. Zelda64Recomp, the model for most N64 ports:

- N64Recomp turns the game's MIPS code into C; it needs the user's ROM at build time.
- N64ModernRuntime (C++20, CMake, Clang) reimplements the N64 OS: threads, audio, controllers, timers.
- RT64 (C++) renders with Vulkan, D3D12 or Metal and runs its own shaders through DXC-built SPIR-V.
- RmlUi + lunasvg + FreeType draw the menus; SDL2 handles the window, audio and input; GTK3 for file dialogs on Linux.

Unleashed Recompiled (Sonic, Xbox 360) is the model for the bigger ports: XenonRecomp/XenosRecomp (C++), the plume renderer (Vulkan 1.2 or D3D12), SDL2 + SDL\_mixer, ImGui, a CPU with AVX, and 6 to 10 GiB of the user's game files.

No Rust appears in either game stack. Many N64 ports ship Linux builds; some newer ports (Xbox 360, GameCube) are Windows-only with D3D12.

## What each layer needs on SexOS

Most layers are a few weeks of porting on top of things SexOS already has. Vulkan graphics is the exception: nothing renders triangles on any of our GPUs yet.

| Layer | Ports need | SexOS today | Gap | Effort |
| --- | --- | --- | --- | --- |
| Launcher UI and logic | Catalog, GitHub downloads, checksums, unpacking, library, saves | rustls TLS, Weft toolkit, Loom Save/Open box, sexshop/Patchwork graft model | Native Weft front end; reuse RecompLauncher's Rust core where it isn't Tauri-bound | 2 weeks |
| Program format | Linux x86\_64 ELF linked to glibc, or Windows .exe | Own ELF loader (LUBE), Rust std target, musl-based sex-libc for C | Official binaries can't run natively: rebuild from source, or run in Crossdress | see roads |
| C++20 runtime | libc++ or libstdc++, exceptions, threads, std::filesystem, CMake toolchain | C via sex-libc; C++ is confined to the browser domain by rule | libc++/libc++abi/libunwind on sex-libc plus a CMake toolchain file; needs your OK to allow C++ in games | 1 to 2 weeks |
| SDL2 | Window, audio, input, Vulkan surface, gamecontroller | crates/sex-sdl: SDL 2.30.9 with software video, Bell audio at 48 kHz, keyboard (Driftspark proves it) | Joystick and gamecontroller are disabled; no `SDL_Vulkan_*`; base/pref paths; SDL\_mixer for Unleashed | 1 to 2 weeks |
| Gamepads | Xbox, DualSense, Switch Pro over USB and Bluetooth | USB stack, Cufflinks Bluetooth, keyboards/touchpad | HID gamepad drivers, Xbox GIP protocol, rumble; feed SDL's HIDAPI layer | 2 weeks |
| Audio | SDL audio, 32 kHz to 48 kHz streams | Bell + SDL backend already working | Latency tuning only | days |
| Menus | RmlUi, FreeType, lunasvg (C++) | Own font stack (sex-font), no FreeType port | Build FreeType and RmlUi as C/C++ libraries | 3 days |
| Vulkan graphics | Vulkan 1.2: graphics pipelines, render passes, descriptor indexing, swapchain; RT64 uses DXC-made SPIR-V | Satin + Bobbin do compute only and have not run on the GPU yet; RTX 3070 does GSP boot, HDMI scanout and audio (Codex) | A full Vulkan graphics driver plus a swapchain to sexdisplay | 6 to 12 weeks |
| CPU | x86\_64, AVX for Unleashed | XSAVE/AVX for programs landed (PR #408); x17 has AVX2 | None | none |
| Files and saves | Write only under `{install}` and `{data}` (RecompLauncher's rule) | Folder layout proposal (/Home, /Apps) | Pick a Games folder; map `{data}` to a per-game Home folder, backed up to Passport | days |

The Vulkan driver unlocks far more than games: Polyamour, Splicy, Kaleidoscope's WebGPU and Zebra all want it.

## Two roads to playing them

I recommend doing both: native rebuilds for the N64 family first, and Crossdress Linux as the catch-all for the other 180-odd ports. Sexport shows each game as "Native" or "Via Crossdress".

|  | A. Native rebuild | B. Crossdress Linux |
| --- | --- | --- |
| How | Build each port's open source for SexOS against our SDL, C++ runtime and Vulkan driver | Run the developer's official Linux release inside a real Linux guest in a Drag VM |
| Games covered | One stack per recompiler: N64Recomp first (about 20 games share it), then XenonRecomp | Nearly every port with a Linux build, unchanged |
| GPU | Needs our own Vulkan graphics driver | RTX 3070 passed through to the guest (stages G1 to G3), NVIDIA's own Linux driver does Vulkan |
| Feel | Fully native: SexOS windows, Bell audio, our controllers, fast start | Whole GPU belongs to the guest while it plays; fullscreen game, separate world |
| Build note | N64 and Xbox 360 ports need the game file to generate code, so Sexport builds them on the device from the user's own copy | Nothing to build; Sexport fetches the official release |
| Waits on | C++ runtime, SDL work, Vulkan driver | Crossdress Linux L1 to L7 and G1 to G3 (PR #913 is L1, still a draft) |
| First game, rough | 8 to 12 weeks with a native Vulkan driver; 4 to 6 weeks for a slow CPU-rendered proof | Depends on that thread; passthrough is months of work already planned |

Why not run Linux binaries directly on SexOS? A Linux system-call layer in the kernel breaks design guardrail 2 (no Linux-shaped kernel API), and it would still need a Vulkan driver. Windows-only D3D12 ports go through Crossdress's Windows side later.

**Sexton (Proton-style layer, Andreas's idea, 2026-12-04).** Proton is Wine plus DXVK (D3D9 to D3D11 on Vulkan) and vkd3d-proton (D3D12 on Vulkan). A fork named Sexton would be Crossdress's game layer: Crossdress already plays Wine's role, and Sexton adds the D3D-to-Vulkan translators. Their shaders come out as SPIR-V, which Bobbin compiles for the GPU once it handles vertex and fragment shaders, not only compute. Sexton covers the Windows-only D3D12 ports, but it sits on top of the same missing Vulkan graphics driver, so it doesn't shorten S3. It slots in as S8, after S3, and DXVK and vkd3d-proton are C++ (zlib and LGPL-2.1 licences, both fine for us).

## Easiest first games

Start with Zelda64Recomp: it is the reference port that the N64 stack is built around, so once it plays, the other N64Recomp ports mostly come along for free.

| Order | Game (port) | Stack | User supplies | Why here |
| --- | --- | --- | --- | --- |
| 1 | Majora's Mask ([Zelda64Recomp](https://github.com/Zelda64Recomp/Zelda64Recomp)) | N64Recomp + N64ModernRuntime + RT64 + RmlUi + SDL2 | NTSC-U ROM | Most mature, documented Linux build, mods; small CPU load |
| 2 | Star Fox 64 (Starfox64Recomp) | Same as Zelda64Recomp | Own ROM | Same runtime and renderer; has a Linux build |
| 3 | Banjo-Kazooie (Banjo: Recompiled) | Same | Own ROM | Same stack; popular |
| 4 | Smaller N64Recomp ports (Quest 64, Chameleon Twist 2 and others) | Same | Own ROM | Each is mostly a catalog entry once 1 to 3 work |
| 5 | Sonic Unleashed ([Unleashed Recompiled](https://github.com/hedge-dev/UnleashedRecomp)) | XenonRecomp + plume + SDL2 + SDL\_mixer + ImGui | Xbox 360 game files + title update | Bigger: Vulkan 1.2, AVX, 6 to 10 GiB; proves the Xbox 360 family |
| later | Windows-only D3D12 ports | Crossdress Windows + a D3D12-to-Vulkan layer | Varies | Needs both Crossdress and Vulkan |

N64 games are tiny (a ROM is 8 to 64 MB) and light on CPU, so the only heavy part is RT64 itself.

## Staged plan

Stages S0 to S2 can run in parallel now; S3 is the long pole and decides when the first game plays. Estimates are for one Claude thread each, from today's code, and are rough.

1. **S0 Sexport launcher (2 weeks).** Native Weft app: catalog, game pages, download from GitHub releases with checksum, unpack, library, per-game `{data}` folder, save backups, Big Picture mode later. Each game shows its state: Native, Via Crossdress, or Not yet. Useful on day one even before anything plays.
2. **S1 C++ for programs (1 to 2 weeks).** libc++, libc++abi and libunwind on sex-libc; threads, exceptions, std::filesystem; a CMake toolchain file and a pkg-config path. Proof: N64ModernRuntime's own tests and RmlUi's samples on the software renderer.
3. **S2 SDL2 and controllers (2 to 3 weeks).** Turn on SDL's joystick, gamecontroller and HIDAPI layers; USB HID gamepads, Xbox GIP, DualSense over USB and Bluetooth (Cufflinks); `SDL_Vulkan_*` hooks; SDL\_mixer. Proof: Driftspark played with a gamepad.
4. **S3 Vulkan graphics (6 to 12 weeks, after the GPU's first compute dispatch H1).** Swapchain to sexdisplay plus graphics pipelines on the RTX 3070, then Intel Iris Xe and the Radeon 8060S. Which way to build it is the main open decision (below).
5. **S3a CPU-rendered proof (optional, 2 to 3 weeks, parallel to S3).** A software Vulkan driver gets Majora's Mask on screen at low resolution and proves S0 to S2 end to end while the GPU driver matures.
6. **S4 First game (1 to 2 weeks after S1 to S3).** Sexport builds Zelda64Recomp on the device from the user's ROM (N64Recomp, then Clang). Needs Clang on SexOS, which the self-build path B work moves toward; until then the build can run on the user's Mac or Linux PC and copy over.
7. **S5 N64 family (1 to 2 weeks).** Star Fox 64, Banjo and the smaller ports; a shared build recipe per recompiler.
8. **S6 Crossdress Linux road (owned by that thread).** When GPU passthrough lands, Sexport launches official Linux releases in the guest for everything not native.
9. **S7 Xbox 360 family (3 to 4 weeks).** Unleashed Recompiled: XenonRecomp, plume on our Vulkan, SDL\_mixer, a 6 to 10 GiB install flow.

Rough total: launcher in 2 weeks; first native game in about 2 months with a CPU proof, or 3 to 4 months on the RTX 3070, mostly waiting on the Vulkan driver.

## Legal

Sexport never ships ROMs, game files or anything built from them; users bring their own copy, as RecompLauncher and every port require.

- Sexport and our SDL, C++ and driver work are GPL-3 like the rest of SexOS. RecompLauncher, N64ModernRuntime and Zelda64Recomp are GPL-3 too, so reusing their code is fine.
- Ports whose build needs the game (N64Recomp, XenonRecomp) are built on the user's own machine from the user's own file. We publish recipes, not game binaries.
- On the Crossdress road, Sexport downloads the developer's own release from GitHub, as RecompLauncher does.
- Using the recomplauncher.com catalog from our app: ask its author first, or keep our own catalog of SexOS-ready games.

## Name

**Sexport** is free and fits: a pun on port and export, in the same family as sexdrive and sexshop. A code search of xirtus/sexos finds no app, crate or command called Sexport (one unrelated substring in crates/sex-js). APP\_NAMES\_2026\_11\_14.md lists no games launcher and says game names are still open.

"Reporte" is also free, but it is plain Spanish for "report" and fits no theme, so I don't recommend it. Themed alternatives if you want one:

- **Second Skin**: the same game in a new skin (fabric and romance).
- **Rekindle**: old flames, old games (romance).
- **Afterglow**: the warm life after the console (romance, a little psychedelic).

## Decisions for Andreas

- [ ] **Allow C++ in game programs** as userspace libraries (libc++ on sex-libc). Today's rule confines C++ to the browser domain; every port, DXVK and vkd3d-proton are C++.
- [ ] **How to build Vulkan graphics on the RTX 3070.** Two options, both checked against the NVIDIA oracle on Void: (a) port Mesa's NVK (MIT; its NAK compiler is Rust) over Satin's GSP channels, fastest to conformance; (b) grow Satin and Bobbin into a full graphics driver, tuned against the captures toward NVIDIA-driver speed, slower to start but fully ours. A sensible mix: NVK first for coverage, Satin/Bobbin replacing hot paths as the captures show where NVK is slow. Same choice later for Intel (ANV) and Radeon (RADV).
- [ ] **Clean-room rule for the oracle.** Record what the NVIDIA driver does on the bus and in memory, and write our own code from that; never copy code from its binaries. Same rule as the GSP replay work.
- [ ] **Do the CPU-rendered proof (S3a)** to get a game on screen in about 2 months, or wait for the GPU.
- [ ] **Names**: Sexport for the launcher, Sexton for the Proton layer.
- [ ] **Start S0 to S2 now** as three threads, or wait until the RTX 3070 driver settles.

## Sources

- [RecompLauncher](https://github.com/elripalda/RecompLauncher): README, `src-tauri/Cargo.toml`, `package.json`, `docs/DEVELOPERS.md`
- [Zelda64Recomp](https://github.com/Zelda64Recomp/Zelda64Recomp): `BUILDING.md`, `CMakeLists.txt`, `.gitmodules`
- [N64ModernRuntime](https://github.com/N64Recomp/N64ModernRuntime)
- [RT64](https://github.com/rt64/rt64): README
- [Unleashed Recompiled](https://github.com/hedge-dev/UnleashedRecomp): README, `docs/BUILDING.md`, `.gitmodules`
- [TweakTown on the RecompLauncher catalog](https://www.tweaktown.com/news/114334/recomplauncher-catalogs-200-fan-made-console-ports-for-windows-linux-and-macos-with-desktop-app-planned/index.html)
- [Heldgames recompiled games list](https://heldgames.com/guides/recompiled-games-list)
- SexOS: crates/sex-sdl, docs/handoff/ledger/2026-11-14-driftspark.md, docs/SATIN\_VULKAN\_COMPUTE\_PLAN\_2026\_11\_29.md, docs/handoff/APP\_NAMES\_2026\_11\_14.md, docs/DESIGN\_GUARDRAILS.md
