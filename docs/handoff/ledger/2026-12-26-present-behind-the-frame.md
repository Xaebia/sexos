# A Windows game makes its next frame while the RTX draws this one

- **Seen (x17, v669):** with quiet kicks a submit returns at once, but Doom is not faster. Each
  `vkQueuePresentKHR` waits 1.2 to 1.4 ms for the frame just submitted.
- **Why that costs so much:** one host thread serves all the threads of a game's cell, so this wait
  stops the whole game. CPU and RTX take turns, and the frame time is the sum of both.
- **Change (NVK window code):** `sexos_nvk_wsi_present_drawn` keeps a presented image that the RTX
  still draws, and the call returns. At most one unfinished image stays behind: the next present
  waits for it and shows it.
  - Only for programs that ask with `sexos_nvk_wsi_defer_presents`, have their own bound window and
    make all Vulkan calls from one thread. All others wait as before.
  - Such a program calls `sexos_nvk_wsi_show_pending` often, so a finished frame is shown soon and
    the last one also when the game presents nothing more. Crossdress does it on every call from the
    cell, on every time slice and before it sleeps (then for 1 ms at most).
  - An image waiting to be shown is not given out again. A swapchain waits for its images before it
    goes.
- **Checked on the host:** `test_wsi` with two and three images: order, last frame, no reuse,
  destruction with a frame pending; the driver's SexOS window code compiles.
- **Not checked:** the feel of it. A frame can be shown up to one frame later than it was, which
  should be made up for if the frame rate rises.
- **Open:** Doom, DevilutionX and vkQuake on the x17.
