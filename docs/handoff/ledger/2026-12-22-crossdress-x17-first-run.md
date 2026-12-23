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
