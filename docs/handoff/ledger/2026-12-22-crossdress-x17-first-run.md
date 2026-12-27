# Crossdress Vulkan bridge: first x17 runs, two fixes

x17 image v607 ran `crossdress-vk` from fork commit 278bc0b95 on the RTX 3070.

- The built-in Vulkan triangle passed: 224 calls, swap chain, 250 ms.
- Programs started through Wine's loader stopped with `unexpected_exit code=0x1e`.
  Cause: a Vulkan wait that is not over makes the guest thread pause and call again.
  The pause ends by putting a wait status in RAX, and the thread came back on the
  thunk's `out` with that RAX instead of the call code. The thread now comes back on
  the thunk's `mov eax, code`. lavapipe never makes a wait come back early, so the
  test host never took this path; the Direct3D tests now make every other ask for
  the display size twice, and fail with the same exit 30 without the fix.
- DXVK's spinning triangle ended on Mesa's assert `swapchain->wait_for_present`:
  NVK offers VK_KHR_present_wait and the SexOS swap chain has no such wait. The bridge
  hides the extension from Windows programs. Follow-up for the Mesa port: do not
  offer it there.
- An exit the run loop does not expect now logs `[crossdress.vk.exit]` with its port,
  size, flags, qualification and registers.

Second run, image v611 (523b74e30): the exit and the abort are gone, and waits in
Wine mode never ended. The bridge turned a program's wait into a look (timeout 0), and
the NVIDIA service writes a context's completed point to its status page only on a
kick or inside a held wait call, so a look alone never saw the work finish. Fence and
semaphore waits now keep one millisecond of real timeout, which takes the held wait
when the work is on the GPU. Follow-up for the service: publish on completion, so
`vkGetFenceStatus` alone can see it.

Third run, image v613 (0a1a41949): the Wine-loader Vulkan triangle, DXVK's Direct3D 11
triangle and the spinning triangle (600 frames) pass on the RTX. Both SDL games stopped
on exit 10: CPUID always leaves a VT-x guest and the run loop had no answer. It now
gives Drag's CPUID policy (no AVX or XSAVE: only FXSAVE state is switched between a
cell's threads). The test host's vCPU makes CPUID fault too (ARCH_SET_CPUID), so the
tests see the same masked CPU.

Later runs (v613, v614): VKD3D asked for `vkEnumerateInstanceLayerProperties`, which a
bare driver lacks (the bridge answers: no layers). Both games then stopped in
`vkCreateSwapchainKHR` on Mesa's `reqs.size <= info->linear_size`
(wsi_common.c): at 850x511 the swap chain's copy buffer is 1,737,400 bytes, not a
multiple of NVK's 16-byte buffer alignment, and the CPU-image path passes a size
alignment of 1. On SexOS it is now whole pages (ports/mesa patch). Every earlier
check used 624x358, whose size happens to divide.

VKD3D found no physical device on the x17: SDL's Direct3D 12 renderer holds a DXGI
(DXVK) Vulkan instance while VKD3D makes its own, and the NVK client allowed one GPU
session per program, so the second instance saw no GPU. The session is now shared by
a program's instances (counted opens, ports/mesa/winsys/sexos_nvk_pdx.c). Still a
limit: two Vulkan devices alive at once in one program would both hand out the same
address range.
