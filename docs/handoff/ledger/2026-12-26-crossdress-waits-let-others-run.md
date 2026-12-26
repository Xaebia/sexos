# A game thread that waits for the RTX no longer stops the game's other threads

- **Seen (x17, v669, Doom):** with quiet kicks and the present that returns early, the time in
  Vulkan calls fell from 640 to 416 ms a second, but the frame rate did not rise (318 against
  about 340). `vkWaitSemaphores` took 329 ms a second.
- **Why:** one host thread runs all the threads of a cell. The bridge gave every fence or semaphore
  wait up to 1 ms of real waiting, so the game's fence thread stopped its main thread as well. A
  wait that was not over then slept until the next millisecond tick.
- **Change:**
  - `Host::callback_may_wait` tells the host before each call whether another thread of the cell
    could run. If so, the bridge asks the driver with timeout 0 and the other thread goes on.
  - New wait kind `Wait::Host`: the thread asks again after 1 ms, or at once when no other thread
    can run, and then waits in the driver. After 8 ms it sleeps between its questions as before,
    so a long wait does not keep a core busy.
- **Needs:** a driver that sees the end of a batch without a call to the service (status page or
  the program's own done word). The Mesa 26.3.3 driver has both; the 1 ms wait dates from a
  service that told only a waiting caller. `vkGetFenceStatus` alone needs the same.
- **To compare:** `--env CROSSDRESS_PRESENT=wait` turns the early present off.
- **Checked on the host:** the order of turns and the sleeps (unit test), Crossdress's own tests,
  the Vulkan triangle on lavapipe. The Wine and DXVK tests skip here, for want of their files.
- **Result (x17, v669, Doom 854x515, two runs each):** 384 and 384 fps against 341 and 331 with
  the driver before (1c8b2d998), both after the first 14 s. With `CROSSDRESS_PRESENT=wait` 341 and
  384. vkQuake 200 (its own limit), Diablo about 470, each with a resize and a close, no fault.
- **New, off by default:** `--env CROSSDRESS_GPU_TIME=1` prints `[crossdress.vk.gpu]` once a second:
  the time the RTX worked, had nothing to do, and had work it had not begun. The GPU writes its own
  clock before and after each batch (semaphore release with timestamp). `gpu_ms` in the service's
  `phase=time` line only says that work was outstanding.
- **Open:** whether the early present and the quiet kicks add anything to this. The picture's
  order was seen only in a still.
