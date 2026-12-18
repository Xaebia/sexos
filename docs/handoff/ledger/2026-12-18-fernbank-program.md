# Fernbank Island as a SexOS program (megawave 6 lane P13)

`apps/fernbank` runs the Foreplay engine's island (xirtus/Foreplay, `foreplay_showcase::play::host::HostSession`) in its own window. Keys and pointer go in, RGBA frames are blitted to the window page, and the game's sound goes to the program's sound ring. The program name matches Sexport's `FERNBANK_PROGRAM` and the `sex-fpkit` bundle, whose `Game.fpproject` now lists the real Foreplay plugin ids.

`vendor/wgpu-sexos` builds wgpu 30.0.2's Vulkan backend for `x86_64-sex-std`. The entry comes from a linked Mesa NVK (`vk_icdGetInstanceProcAddr`); there is no loader. The program has its own workspace and is not in the image yet.

- Without `--features nvk` it links (755 KB) and shows "no Vulkan driver".
- With `--features nvk` the only missing symbol is that NVK entry. The program needs `libvulkan_nouveau.a` (`SEXOS_NVK_LIB_DIR`) from the Mesa NVK port before the x17 run.
