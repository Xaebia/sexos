## 2026-12-19 Crossdress Vulkan bridge: a Windows program's Vulkan calls reach the host driver (megawave 6 P12, step G2)

- New crate `crates/sex-crossdress-vk`. A Windows program in a Crossdress cell calls
  Vulkan through our own guest `vulkan-1.dll` functions (`guest/`); each makes one host
  call (callback thunk `process::VULKAN_CALLBACK` = 31, RCX = command, RDX = argument
  slots). `Bridge::call` copies the structures out of the cell, replaces every guest
  pointer by a host pointer to a copy, calls the real driver and copies results back.
- Nothing per command is hand-written: `gen/make_vk_thunks.py` reads `vk.xml` (Mesa
  25.0.3) and writes the tables: 614 commands carried (592 by table, 22 with code of
  their own), 894 structures, 329 of 358 extensions shown to programs. 43 commands and
  81 structures are unsupported and their extensions hidden (callbacks, unions of
  pointers, lengths only given as a formula); `--report` lists each with the reason.
- Proof of the layouts: `gen/check.sh` compiles 1,967 static assertions (structure
  sizes, pointer offsets) against the Vulkan headers for Linux and Windows x64.
- Pointers Vulkan lets a program leave uninitialised (pQueueFamilyIndices with
  exclusive sharing, the three pointers of VkWriteDescriptorSet, pImmutableSamplers,
  ignored pipeline state, pInheritanceInfo): by rule where the deciding member is in
  the same structure, else a pointer that cannot be read, or a structure without its
  sType, becomes NULL instead of failing the call.
- Windows surfaces: `VK_KHR_win32_surface` is shown in place of the host's surface
  extension; `vkCreateWin32SurfaceKHR` goes to `Platform::create_surface`.
- `vkMapMemory`: new `Cell::lend` / `Cell::unlend` (`crates/sex-crossdress/src/cell.rs`)
  give host memory outside the cell's RAM a guest-physical address above the RAM and a
  guest address from `LEND_VA`; the program running the cell lends those pages to the
  VM (`cell.lent()`).
- Tests (run in CI by the new `bridge` job of `mesa-nvk.yml`, on Mesa lavapipe):
  `tests/lavapipe.rs` runs the guest sources in the test process with every pointer
  offset to a wild address; `tests/cell.rs` builds `guest/test/vk_triangle.c` as a real
  Windows program and runs it in a cell on the native test vCPU: triangle pixels
  0xff112233 / 0xff2288ff, a 4-image swapchain on a headless surface, 224 calls, none
  refused. The native test vCPU moved to `crates/sex-crossdress/tests/common/native.rs`
  so both crates use it; it maps lent host memory at its guest address.
- GUESSES, named: handles are passed to the driver unchecked (a Windows program can
  crash the host program that runs it, as on Wine); the driver's functions are looked
  up with the newest instance and assumed not to depend on which instance.
- Not yet: `apps/crossdress` does not route the callback or lend the pages, so nothing
  of this has run on SexOS or the x17; `vulkan-1.dll` as a DLL for Wine's loader; one VM
  exit per call (command buffers will be recorded in the guest); one thread.
