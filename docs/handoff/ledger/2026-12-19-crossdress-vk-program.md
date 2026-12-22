# crossdress-vk: a Windows Vulkan program in a cell on Mesa NVK (P12 step G3)

Megawave 6 lane P12 (#1557). Follows `2026-12-19-crossdress-vulkan-bridge.md`.

## What changed

- New program `apps/crossdress-vk` (its own Cargo workspace, like the other programs
  that link the NVK archive). It loads a 64-bit Windows program into a Drag cell
  (`sex-crossdress`), runs it on the kernel's VM calls, and hands callback
  `process::VULKAN_CALLBACK` to `sex_crossdress_vk::Bridge`. The driver is
  `libvulkan_nouveau.a` linked into the program (`--features nvk`,
  `SEXOS_NVK_LIB_DIR`), entered through `vk_icdGetInstanceProcAddr`.
- Memory the driver maps for the Windows program is lent to the VM after each bridge
  call (`sex_pdx::vm::lend` at the address `Cell::lend` chose).
- `vkCreateWin32SurfaceKHR` becomes `vkCreateSexosSurfaceSEX` on a surface id bound
  with `sexos_nvk_wsi_bind_surface` to this program's window: presented frames are
  copied into the window's pixel page.
- Without a path the program runs the built-in `vk_triangle.exe`
  (`crates/sex-crossdress-vk/guest/test`), the same program the host tests run.
- `apps/crossdress-vk/build.sh` builds it (retrying the link layout until
  `scripts/key_bytes.py` is clean). The Mesa NVK workflow builds it in the `pilot`
  job and publishes it with the check programs (`vendor/nvk-programs-<commit>`).

## Proof so far

- Builds and links for `x86_64-sex-std` with the archive of PR 1600 (14.5 MB, no
  refused bytes). It has NOT run on SexOS or on the x17 yet.
- The bridge and the triangle program pass on the test host (lavapipe).

## x17 check (asked from the RTX / image threads)

`run crossdress-vk` on an image whose GPU service serves NVK programs. Wanted lines:

    [crossdress.vk.nvk] icd interface v5 result=0
    [crossdress.vk.loaded] base=0x140000000 ...
    [crossdress.vk.out] [vk.triangle] PASS triangle=1 swapchain=1
    [crossdress.vk.stop] reason=exited code=0x0 ... refused=0 ... frames=N

## Named guesses and open points

- The kernel lends only the caller's heap pages to a VM. The pages NVK hands out for
  vkMapMemory are this program's heap, pinned for the GPU; whether the kernel lends
  pages that are pinned for a device at the same time is not known until the x17 run.
- The kernel has no call to take a loan back. After vkUnmapMemory the cell's page
  tables drop the mapping, the VM keeps the frames until it is destroyed, and guest
  physical addresses are never used twice. A long-running game needs an unlend call
  (kernel thread) before G5.
- One window: every surface presents into the program's single window, the HWND is
  not looked at. Wine's window stack in the cell comes with G4.
- Presents are CPU copies (as for every NVK window today).

## 2026-12-22: vulkan-1.dll under Wine's loader

- `crates/sex-crossdress-vk/guest/build_dll.sh` builds the guest functions as
  `vulkan-1.dll` (imports nothing) and, for the test, `vk_triangle_dll.exe`, which
  imports it. `tests/wine.rs` puts the DLL in the cell's `C:\windows\system32`; Wine's
  ntdll loader finds it and fixes the program's imports, and the triangle passes on
  lavapipe (224 calls, none refused). This is the way DXVK and VKD3D will reach it.
- Found by that test: lent memory started at the guest address where Wine's NLS tables
  are mapped, so vkMapMemory failed in every Wine process. `LEND_VA` moved to
  0x400_0000_0000 and `Cell::lend` now steps over anything already mapped there.
