# A program hands the RTX its work without waiting for an answer

- **Seen (x17, v662 and v666, Doom):** `vkQueueSubmit2` takes 200 to 330 us, four times a frame,
  which is about a third of a 3 ms frame. The service's own part was logged as about 6 us a kick,
  but that counted only the handing over, not the event poll and the register reads before it.
- **Why it waited:** KICK is a call. The program stops until the GPU service has woken up, done
  the work and answered, and it may first wait for another thread's call. Mesa never used the
  answer: a lost context shows in the status page.
- **Change (NVK v3):** method 16, `KICK_QUIET`, is KICK without an answer. The service says that it
  knows it with status flag 4 (`STATUS_QUIET_KICK`), so old and new sides work together.
  - The driver sends it as a plain message, without the lock around calls.
  - After eight quiet kicks that the service has not looked at, or when its inbox is full, the
    next one is an ordinary KICK, so a fast program cannot flood it.
  - Bind contexts keep the ordinary KICK, because their caller waits for the result anyway.
- `kick_us` in the `phase=time` line now covers the whole kick.
- **Checked on the host:** the driver's tests against a model of the service (service in time,
  behind, inbox full, bind context), the contract tests, and builds of the service with and
  without `organza-service`.
- **x17, v669:** correct (scene check 2,390 fps, swapchain check, `gpufault` beside Doom keeps the
  fault to its own lane), but Doom is not faster: 318 to 322 fps, against 330 to 335 without. Submit
  left the list, and the same time came back in `vkQueuePresentKHR` (0.6 ms to 1.2 to 1.4 ms) and
  `vkWaitSemaphores`. See 2026-12-26-present-behind-the-frame.md for the next step.
