# Crossdress Vulkan bridge: drawing commands leave the cell in batches (megawave 6 lane P12)

Date: 2026-12-22. Issue #1557, lane P12.

## What changed

Every Vulkan call of a Windows program was one exit from its cell. A Quake frame is
about 3,000 calls, nearly all `vkCmd*` commands that return nothing.

- The generator (`gen/make_vk_thunks.py`) marks a command as recordable when it is a
  plain `vkCmd*` that returns nothing and whose pointer arguments are inputs of a size
  the other arguments give, naming data without pointers of its own: 175 of the 614
  commands (draws, binds, dynamic state, push constants, copies). Commands with
  structure chains (`vkCmdBeginRenderPass`, `vkCmdPipelineBarrier`) are not.
- The guest DLL (`guest/vulkan_guest.c`) records such a command in a list (64 Ki
  words, one for all threads, under one lock) and copies the data its pointers name.
  The next call that is not recorded brings the list along (R8, R9 of the host call);
  a full list is sent on its own (`FLUSH`).
- The host (`Bridge::call_batched`) runs the recorded commands in their order, then
  the call. Counter `batched`. All hosts use it (crossdress-vk, the tests).

Order is kept: the list is in the order the calls were made, and nothing passes it.

## Numbers (test host, native test vCPU, lavapipe; not a speed measurement)

vkQuake 1.32.2, shareware episode, 200 s: 51,869 Vulkan calls, 47,596 of them in
batches, 5,764 exits in all, 0 refused, 32 frames presented (4 before, at one exit a
call).

## Checks

- `gen/check.sh` (fresh files, 1,967 layout assertions).
- `cargo test -p sex-crossdress -p sex-crossdress-vk`: all pass; the Direct3D 11
  programs through DXVK draw as before.
- Not run on the x17 yet.

## Named guesses

- A program that changes memory a recorded command pointed at is safe (copied), one
  that relies on a `vkCmd*` taking effect before a non-Vulkan event (none known) is not
  considered.
- A thread preempted while it holds the list's lock makes other threads spin for its
  time slice.
