# Fernbank Island as a SexOS program (megawave 6 lane P13)

`apps/fernbank` runs the Foreplay engine's island (xirtus/Foreplay, `foreplay_showcase::play::host::HostSession`) in its own window. Keys and pointer go in, RGBA frames are blitted to the window page, and the game's sound goes to the program's sound ring. The program name matches Sexport's `FERNBANK_PROGRAM` and the `sex-fpkit` bundle, whose `Game.fpproject` now lists the real Foreplay plugin ids.

`vendor/wgpu-sexos` builds wgpu 30.0.2's Vulkan backend for `x86_64-sex-std`. The entry comes from a linked Mesa NVK (`vk_icdGetInstanceProcAddr`); there is no loader. The program has its own workspace; `scripts/build_fernbank.sh` builds it, and the x17 image carries it.

- Without `--features nvk` it links (755 KB) and shows "no Vulkan driver".
- With `--features nvk` it links `libvulkan_nouveau.a` from `SEXOS_NVK_LIB_DIR`: the Mesa NVK port's archive, fork xirtus/sexos-surculus branch `vendor/nvk-lib-2949d6448` (commit fd6d8208, sha256 6a8ceb99...c481). That archive has no `.deplibs`, so no extra linker flags. Result: 35.6 MB static PIE, only R_X86_64_RELATIVE relocations, no undefined dynamic symbols.
- Start from Sexport: the first x17 try (v641) ended after 19 ms, because a plain `/data/sexport/…` names a file inside the game's own folder. Sexport now hands the project file over as a grant (`--project @/data/sexport/games/fernbank/Game.fpproject`), and starts the system's `/bin/fernbank` when the game's folder holds only its settings. No other program name falls back to `/bin`.
